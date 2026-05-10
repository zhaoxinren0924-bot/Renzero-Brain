"""
SQLite-backed persistence for the ontology.

Why SQLite over plain Turtle files?
    - ACID writes for the daily pipeline
    - Indexed lookups by subject/predicate/timestamp
    - Aggregations (e.g., reliability EMA over time)
    - Concurrent reads from multiple Agents during a pipeline run

The schema mirrors a triplestore plus a metrics table for non-ontological
operational data (telemetry, source reliability EMA, critic decisions).

Usage:
    store = SqliteStore("brain/renzero.db")
    store.save_engine(engine)
    store.load_engine(engine)
    store.record_telemetry(...)
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

from rdflib import Literal, URIRef, BNode

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


_SCHEMA = """
CREATE TABLE IF NOT EXISTS triples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    graph       TEXT NOT NULL,             -- 'tbox' | 'abox' | 'inferred'
    subject     TEXT NOT NULL,
    predicate   TEXT NOT NULL,
    object      TEXT NOT NULL,
    object_type TEXT NOT NULL,             -- 'uri' | 'literal' | 'bnode'
    datatype    TEXT,                      -- for literals
    inserted_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_triples_spo  ON triples(subject, predicate, object);
CREATE INDEX IF NOT EXISTS idx_triples_p    ON triples(predicate);
CREATE INDEX IF NOT EXISTS idx_triples_g    ON triples(graph);

CREATE TABLE IF NOT EXISTS source_reliability (
    source_id     TEXT PRIMARY KEY,
    reliability   REAL NOT NULL,
    sample_count  INTEGER NOT NULL DEFAULT 0,
    quarantined   INTEGER NOT NULL DEFAULT 0,
    last_updated  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS telemetry (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_name   TEXT NOT NULL,
    input_hash   TEXT,
    output_hash  TEXT,
    latency_ms   REAL,
    token_count  INTEGER,
    success      INTEGER NOT NULL,
    error_type   TEXT,
    timestamp    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_telemetry_agent_ts ON telemetry(agent_name, timestamp);

CREATE TABLE IF NOT EXISTS critic_decisions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_name      TEXT NOT NULL,
    verdict         TEXT NOT NULL,
    score           REAL,
    input_hash      TEXT,
    human_label     TEXT,         -- nullable; filled by calibration UI
    calibration_run TEXT,         -- groups decisions reviewed in same calibration cycle
    timestamp       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS verification_results (
    prediction_id      TEXT PRIMARY KEY,
    horizon_days       INTEGER NOT NULL,
    outcome            TEXT NOT NULL,    -- CONFIRMED | REFUTED | INCONCLUSIVE
    reality_shift      REAL,
    missed_alpha       INTEGER NOT NULL DEFAULT 0,
    verified_at        TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class SqliteStore:
    """
    SQLite store with thread-safe writes via a connection lock.

    Connection management uses a single shared connection with check_same_thread=False
    plus an explicit lock -- sufficient for the workload (one pipeline at a time)
    while avoiding the overhead of a per-call connection pool.
    """

    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._lock    = threading.RLock()
        self._conn    = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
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

    # ============================================================
    # Ontology save/load
    # ============================================================

    def save_engine(self, engine: "OntologyEngine") -> dict:
        """Persist all three graphs (tbox, abox, inferred) into the triples table."""
        counts = {"tbox": 0, "abox": 0, "inferred": 0}
        with self._cursor() as cur:
            cur.execute("DELETE FROM triples")
            for graph_name, g in (
                ("tbox",     engine.store.tbox),
                ("abox",     engine.store.abox),
                ("inferred", engine.store.inferred),
            ):
                for s, p, o in g:
                    self._insert_triple(cur, graph_name, s, p, o)
                    counts[graph_name] += 1
        return counts

    def load_engine(self, engine: "OntologyEngine") -> dict:
        """Restore an engine from persisted triples."""
        counts = {"tbox": 0, "abox": 0, "inferred": 0}
        with self._cursor() as cur:
            cur.execute("SELECT graph, subject, predicate, object, object_type, datatype FROM triples")
            for graph_name, s, p, o, otype, dt in cur.fetchall():
                triple = (
                    self._parse_uri_or_bnode(s),
                    URIRef(p),
                    self._parse_object(o, otype, dt),
                )
                target = {
                    "tbox":     engine.store.tbox,
                    "abox":     engine.store.abox,
                    "inferred": engine.store.inferred,
                }[graph_name]
                target.add(triple)
                counts[graph_name] += 1
        engine._tbox_dirty = True
        return counts

    def _insert_triple(self, cur, graph: str, s, p, o) -> None:
        if isinstance(o, URIRef):
            otype, val, dt = "uri", str(o), None
        elif isinstance(o, Literal):
            otype, val = "literal", str(o)
            dt = str(o.datatype) if o.datatype else None
        elif isinstance(o, BNode):
            otype, val, dt = "bnode", str(o), None
        else:
            # rdflib sometimes emits plain strings (e.g., from owlrl). Treat as literal.
            otype, val, dt = "literal", str(o), None

        s_str = f"_:{s}" if isinstance(s, BNode) else str(s)
        cur.execute(
            "INSERT INTO triples (graph, subject, predicate, object, object_type, datatype) "
            "VALUES (?,?,?,?,?,?)",
            (graph, s_str, str(p), val, otype, dt),
        )

    @staticmethod
    def _parse_uri_or_bnode(value: str):
        if value.startswith("_:"):
            return BNode(value[2:])
        return URIRef(value)

    @staticmethod
    def _parse_object(value: str, otype: str, datatype: str | None):
        if otype == "uri":
            return URIRef(value)
        if otype == "bnode":
            return BNode(value[2:] if value.startswith("_:") else value)
        if datatype:
            return Literal(value, datatype=URIRef(datatype))
        return Literal(value)

    # ============================================================
    # Operational tables (non-ontological)
    # ============================================================

    def update_source_reliability(
        self,
        source_id: str, hit: bool,
        alpha: float = 0.1,
    ) -> float:
        """EMA update: new_ema = alpha*hit + (1-alpha)*old_ema."""
        with self._cursor() as cur:
            cur.execute(
                "SELECT reliability, sample_count FROM source_reliability WHERE source_id = ?",
                (source_id,),
            )
            row = cur.fetchone()
            if row is None:
                old_ema, count = 0.5, 0
            else:
                old_ema, count = row

            new_ema = alpha * (1.0 if hit else 0.0) + (1 - alpha) * old_ema
            cur.execute(
                "INSERT INTO source_reliability (source_id, reliability, sample_count, last_updated) "
                "VALUES (?,?,?, datetime('now')) "
                "ON CONFLICT(source_id) DO UPDATE SET "
                "  reliability = excluded.reliability, "
                "  sample_count = source_reliability.sample_count + 1, "
                "  last_updated = excluded.last_updated",
                (source_id, new_ema, count + 1),
            )
        return new_ema

    def record_telemetry(
        self,
        agent_name: str, input_hash: str, output_hash: str,
        latency_ms: float, token_count: int, success: bool,
        error_type: str | None = None,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO telemetry (agent_name, input_hash, output_hash, latency_ms, "
                "token_count, success, error_type) VALUES (?,?,?,?,?,?,?)",
                (agent_name, input_hash, output_hash, latency_ms, token_count,
                 int(success), error_type),
            )

    def record_critic_decision(
        self,
        agent_name: str, verdict: str, score: float,
        input_hash: str,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO critic_decisions (agent_name, verdict, score, input_hash) "
                "VALUES (?,?,?,?)",
                (agent_name, verdict, score, input_hash),
            )

    def critic_agreement_rate(
        self, agent_name: str, lookback_days: int = 30,
    ) -> float | None:
        """Compute human_agreement_rate over labeled critic decisions."""
        with self._cursor() as cur:
            cur.execute(
                "SELECT verdict, human_label FROM critic_decisions "
                "WHERE agent_name = ? AND human_label IS NOT NULL "
                "AND timestamp >= datetime('now', ?)",
                (agent_name, f"-{lookback_days} days"),
            )
            rows = cur.fetchall()
        if not rows:
            return None
        agree = sum(1 for v, h in rows if v == h)
        return agree / len(rows)

    def record_verification(
        self,
        prediction_id: str, horizon_days: int,
        outcome: str, reality_shift: float | None = None,
        missed_alpha: bool = False,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO verification_results "
                "(prediction_id, horizon_days, outcome, reality_shift, missed_alpha) "
                "VALUES (?,?,?,?,?)",
                (prediction_id, horizon_days, outcome, reality_shift, int(missed_alpha)),
            )

    def missed_alpha_rate(self, lookback_days: int = 90) -> float:
        with self._cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM verification_results "
                "WHERE missed_alpha = 1 AND verified_at >= datetime('now', ?)",
                (f"-{lookback_days} days",),
            )
            missed = cur.fetchone()[0]
            cur.execute(
                "SELECT COUNT(*) FROM verification_results "
                "WHERE verified_at >= datetime('now', ?)",
                (f"-{lookback_days} days",),
            )
            total = cur.fetchone()[0]
        return missed / total if total > 0 else 0.0
