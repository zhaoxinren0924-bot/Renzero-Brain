"""
Failure logging for the Agent -> Asserter pipeline.

Every Agent output goes through 4 conversion stages:
    1. PARSE        Raw LLM text -> JSON
    2. SCHEMA       JSON -> Pydantic model (catches malformed structure)
    3. RESOLVE      Entity names -> IRIs (catches unknown references)
    4. ASSERT       Pydantic model -> ontology triples (catches semantic violations)

Each stage can fail. To answer questions like "which Agent has been
producing the most schema violations this week?", we record every
attempt (success and failure) with its stage, agent name, and reason.

This is the substrate the v3.0 PRD's CriticCalibrationLog needs --
it generalizes from "did the Critic agree with humans?" to
"is each Agent producing usable output?".

Storage: SQLite, append-only, indexed by (agent_name, stage, timestamp).
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional


class ConversionStage(str, Enum):
    PARSE    = "PARSE"     # raw text -> JSON
    SCHEMA   = "SCHEMA"    # JSON -> Pydantic model
    RESOLVE  = "RESOLVE"   # names -> IRIs
    ASSERT   = "ASSERT"    # model -> triples


class ConversionOutcome(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversion_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_name   TEXT NOT NULL,
    stage        TEXT NOT NULL,
    outcome      TEXT NOT NULL,
    error_type   TEXT,
    error_msg    TEXT,
    duration_ms  REAL,
    timestamp    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_conv_agent_stage_ts
    ON conversion_log(agent_name, stage, timestamp);

CREATE INDEX IF NOT EXISTS idx_conv_outcome_ts
    ON conversion_log(outcome, timestamp);
"""


class FailureLog:
    """
    Append-only log of Agent output conversion attempts.
    Thread-safe via a single connection + lock.
    """

    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(path)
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

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ----------------------------------------------------------------
    # Recording
    # ----------------------------------------------------------------

    def record_success(
        self, agent_name: str, stage: ConversionStage,
        duration_ms: Optional[float] = None,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO conversion_log "
                "(agent_name, stage, outcome, duration_ms) VALUES (?,?,?,?)",
                (agent_name, stage.value, ConversionOutcome.SUCCESS.value, duration_ms),
            )

    def record_failure(
        self, agent_name: str, stage: ConversionStage,
        error_type: str, error_msg: str,
        duration_ms: Optional[float] = None,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO conversion_log "
                "(agent_name, stage, outcome, error_type, error_msg, duration_ms) "
                "VALUES (?,?,?,?,?,?)",
                (agent_name, stage.value, ConversionOutcome.FAILURE.value,
                 error_type, error_msg[:2000], duration_ms),
            )

    # ----------------------------------------------------------------
    # Queries
    # ----------------------------------------------------------------

    def failure_rate(
        self, agent_name: str, stage: Optional[ConversionStage] = None,
        lookback_hours: int = 24,
    ) -> Optional[float]:
        """
        Compute failure rate over recent attempts.
        Returns None if no attempts in the window.
        """
        clauses = ["agent_name = ?", "timestamp >= datetime('now', ?)"]
        params: list = [agent_name, f"-{lookback_hours} hours"]
        if stage is not None:
            clauses.append("stage = ?")
            params.append(stage.value)

        where = " AND ".join(clauses)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) FROM conversion_log WHERE {where}", params,
            )
            total = cur.fetchone()[0]
            if total == 0:
                return None
            cur.execute(
                f"SELECT COUNT(*) FROM conversion_log "
                f"WHERE {where} AND outcome = ?",
                params + [ConversionOutcome.FAILURE.value],
            )
            failures = cur.fetchone()[0]
        return failures / total

    def agent_health_report(self, lookback_hours: int = 24) -> list[dict]:
        """
        Per-Agent / per-stage attempt and failure counts for the dashboard.
        """
        with self._cursor() as cur:
            cur.execute(
                "SELECT agent_name, stage, outcome, COUNT(*) "
                "FROM conversion_log "
                "WHERE timestamp >= datetime('now', ?) "
                "GROUP BY agent_name, stage, outcome",
                (f"-{lookback_hours} hours",),
            )
            rows = cur.fetchall()

        # collapse to per-(agent,stage) {success, failure, total}
        agg: dict[tuple[str, str], dict] = {}
        for agent, stage, outcome, count in rows:
            key = (agent, stage)
            entry = agg.setdefault(key, {"agent": agent, "stage": stage,
                                         "success": 0, "failure": 0, "total": 0})
            entry[outcome.lower()] = count
            entry["total"] += count
        return sorted(agg.values(), key=lambda r: (r["agent"], r["stage"]))

    def recent_failures(
        self, agent_name: Optional[str] = None,
        stage: Optional[ConversionStage] = None,
        limit: int = 50,
    ) -> list[dict]:
        """Return the most recent failure rows for triage."""
        clauses = ["outcome = ?"]
        params: list = [ConversionOutcome.FAILURE.value]
        if agent_name is not None:
            clauses.append("agent_name = ?"); params.append(agent_name)
        if stage is not None:
            clauses.append("stage = ?"); params.append(stage.value)
        where = " AND ".join(clauses)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT agent_name, stage, error_type, error_msg, timestamp "
                f"FROM conversion_log WHERE {where} "
                f"ORDER BY timestamp DESC LIMIT ?",
                params + [limit],
            )
            return [
                {"agent": r[0], "stage": r[1], "error_type": r[2],
                 "error_msg": r[3], "timestamp": r[4]}
                for r in cur.fetchall()
            ]
