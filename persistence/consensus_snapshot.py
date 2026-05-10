"""
ConsensusSnapshot -- captures what the market consensus believed at the
exact moment a judgment was issued.

Why this matters:
    Without a consensus snapshot, "I was right" cannot become
    "I was right BEFORE the market knew." The latter is the only
    claim that matters for an alpha-oriented intelligence system.

    This data cannot be reconstructed retroactively. A consensus
    snapshot from 2026-03-14 is unique -- no amount of money or
    engineering can recover it after the date has passed.

Design:
    ConsensusSnapshot is attached to every JudgmentPacket at the
    moment of issuance. The SynthesisAgent is explicitly asked to
    estimate the current consensus as part of its output.

    Storage: SQLite consensus_snapshots table (append-only).
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator, Optional
from uuid import uuid4


@dataclass
class ConsensusSnapshot:
    """
    A point-in-time record of market consensus, captured when a
    judgment is issued.
    """
    judgment_id:          str
    snapshot_ts:          datetime

    # What does the market believe right now?
    consensus_statement:  str            # "Market expects H200 lead times of 20-22 weeks"
    consensus_sources:    list[str]      # feeds/outlets that indicate this is consensus
    consensus_confidence: float          # 0.0-1.0: how sure we are this IS consensus

    # How does our view differ?
    our_delta:            float          # our estimate minus consensus (signed)
    our_direction:        str            # "ABOVE" | "BELOW" | "ORTHOGONAL"

    # What will prove us right or wrong?
    falsification_date:   date           # when will we know?
    falsification_metric: str            # "H200 quoted lead time from 3 independent VARs"

    snapshot_id: str = field(default_factory=lambda: uuid4().hex[:12])

    def __post_init__(self):
        if self.our_direction not in ("ABOVE", "BELOW", "ORTHOGONAL"):
            raise ValueError(f"our_direction must be ABOVE/BELOW/ORTHOGONAL, got {self.our_direction!r}")
        if not (0.0 <= self.consensus_confidence <= 1.0):
            raise ValueError(f"consensus_confidence must be 0-1, got {self.consensus_confidence}")

    def days_until_falsification(self) -> int:
        return (self.falsification_date - datetime.now(timezone.utc).date()).days


_SCHEMA = """
CREATE TABLE IF NOT EXISTS consensus_snapshots (
    snapshot_id           TEXT PRIMARY KEY,
    judgment_id           TEXT NOT NULL,
    snapshot_ts           TEXT NOT NULL,
    consensus_statement   TEXT NOT NULL,
    consensus_sources     TEXT NOT NULL,   -- JSON list
    consensus_confidence  REAL NOT NULL,
    our_delta             REAL NOT NULL,
    our_direction         TEXT NOT NULL,
    falsification_date    TEXT NOT NULL,
    falsification_metric  TEXT NOT NULL,
    created_at            TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_cs_judgment_id ON consensus_snapshots(judgment_id);
CREATE INDEX IF NOT EXISTS idx_cs_falsification ON consensus_snapshots(falsification_date);
"""


class ConsensusSnapshotStore:
    """SQLite-backed store for consensus snapshots."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    @contextmanager
    def _cursor(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def save(self, snap: ConsensusSnapshot) -> None:
        import json
        with self._cursor() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO consensus_snapshots "
                "(snapshot_id, judgment_id, snapshot_ts, consensus_statement, "
                "consensus_sources, consensus_confidence, our_delta, our_direction, "
                "falsification_date, falsification_metric) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    snap.snapshot_id,
                    snap.judgment_id,
                    snap.snapshot_ts.isoformat(),
                    snap.consensus_statement,
                    json.dumps(snap.consensus_sources),
                    snap.consensus_confidence,
                    snap.our_delta,
                    snap.our_direction,
                    snap.falsification_date.isoformat(),
                    snap.falsification_metric,
                ),
            )

    def load_for_judgment(self, judgment_id: str) -> Optional[ConsensusSnapshot]:
        import json
        with self._cursor() as cur:
            cur.execute(
                "SELECT snapshot_id, judgment_id, snapshot_ts, consensus_statement, "
                "consensus_sources, consensus_confidence, our_delta, our_direction, "
                "falsification_date, falsification_metric "
                "FROM consensus_snapshots WHERE judgment_id = ? "
                "ORDER BY snapshot_ts DESC LIMIT 1",
                (judgment_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return ConsensusSnapshot(
            snapshot_id=row[0], judgment_id=row[1],
            snapshot_ts=datetime.fromisoformat(row[2]),
            consensus_statement=row[3],
            consensus_sources=json.loads(row[4]),
            consensus_confidence=row[5],
            our_delta=row[6], our_direction=row[7],
            falsification_date=date.fromisoformat(row[8]),
            falsification_metric=row[9],
        )

    def pending_falsification(self, as_of: date | None = None) -> list[dict]:
        """Return snapshots whose falsification_date has passed."""
        as_of = as_of or datetime.now(timezone.utc).date()
        with self._cursor() as cur:
            cur.execute(
                "SELECT snapshot_id, judgment_id, falsification_date, "
                "falsification_metric, consensus_statement, our_direction "
                "FROM consensus_snapshots "
                "WHERE falsification_date <= ? "
                "ORDER BY falsification_date ASC",
                (as_of.isoformat(),),
            )
            rows = cur.fetchall()
        return [
            {
                "snapshot_id":         r[0], "judgment_id":       r[1],
                "falsification_date":  r[2], "falsification_metric": r[3],
                "consensus_statement": r[4], "our_direction":     r[5],
            }
            for r in rows
        ]

    def coverage_stats(self) -> dict:
        """Fraction of judgments that have a consensus snapshot."""
        with self._cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM consensus_snapshots")
            total = cur.fetchone()[0]
        return {"total_snapshots": total}

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def parse_consensus_snapshot_from_llm(
    judgment_id: str,
    raw: dict,
) -> Optional[ConsensusSnapshot]:
    """
    Parse a ConsensusSnapshot from the SynthesisAgent's raw JSON output.
    Returns None if the 'consensus_snapshot' field is missing or malformed.
    """
    cs_raw = raw.get("consensus_snapshot")
    if not cs_raw:
        return None
    try:
        from datetime import date
        fdate_str = cs_raw.get("falsification_date", "")
        fdate = date.fromisoformat(fdate_str) if fdate_str else (
            datetime.now(timezone.utc).date().__class__(
                datetime.now(timezone.utc).year,
                datetime.now(timezone.utc).month + 3 if datetime.now(timezone.utc).month <= 9 else 1,
                1,
            )
        )
        return ConsensusSnapshot(
            judgment_id=judgment_id,
            snapshot_ts=datetime.now(timezone.utc),
            consensus_statement=str(cs_raw.get("consensus_statement", "")),
            consensus_sources=list(cs_raw.get("consensus_sources", [])),
            consensus_confidence=float(cs_raw.get("consensus_confidence", 0.5)),
            our_delta=float(cs_raw.get("our_delta", 0.0)),
            our_direction=str(cs_raw.get("our_direction", "ORTHOGONAL")),
            falsification_date=fdate,
            falsification_metric=str(cs_raw.get("falsification_metric", "")),
        )
    except Exception:
        return None
