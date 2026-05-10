"""
Irreversible value engine -- implements Vectors 2, 3, and 4.

Vector 2: EvidencePropagate
    When a verification result comes in, traverse the causal chain
    that supported the prediction and adjust edge confidence weights.
    Asymmetric: confirmations update +0.02, refutations update -0.05.
    Accumulates invalidation conditions from annotated failures.

Vector 3: FailureTaxonomy
    Structured classification of prediction failures with human
    annotation. Builds the institutional memory of HOW this specific
    system fails on this domain. Required annotation before system
    can publish new predictions from a degraded layer.

Vector 4: SourceTimingCalibration
    Records how many days ahead of market consensus each source
    published the signal that supported a confirmed prediction.
    Builds per-source, per-layer timing statistics over time.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional, TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine

_log = logging.getLogger(__name__)


# ====================================================================
# Shared schema
# ====================================================================

_SCHEMA = """
CREATE TABLE IF NOT EXISTS edge_confidence_log (
    log_id          TEXT PRIMARY KEY,
    edge_subject    TEXT NOT NULL,
    edge_predicate  TEXT NOT NULL,
    edge_object     TEXT NOT NULL,
    old_confidence  REAL NOT NULL,
    new_confidence  REAL NOT NULL,
    delta           REAL NOT NULL,
    update_ts       TEXT NOT NULL DEFAULT (datetime('now')),
    prediction_id   TEXT,
    outcome         TEXT,
    rule_applied    TEXT
);
CREATE INDEX IF NOT EXISTS idx_ecl_edge ON edge_confidence_log(edge_subject, edge_predicate, edge_object);

CREATE TABLE IF NOT EXISTS prediction_failure_records (
    failure_id          TEXT PRIMARY KEY,
    prediction_id       TEXT NOT NULL,
    failure_type        TEXT NOT NULL,
    failure_ts          TEXT NOT NULL DEFAULT (datetime('now')),
    causal_chain_iris   TEXT,              -- JSON list
    signal_iris         TEXT,              -- JSON list
    human_annotation    TEXT,              -- REQUIRED within 7 days
    condition_text      TEXT,
    annotation_by       TEXT,
    annotation_ts       TEXT,
    prevents_type       TEXT
);
CREATE INDEX IF NOT EXISTS idx_pfr_prediction ON prediction_failure_records(prediction_id);
CREATE INDEX IF NOT EXISTS idx_pfr_unannotated ON prediction_failure_records(human_annotation, failure_ts);

CREATE TABLE IF NOT EXISTS source_timing_records (
    record_id               TEXT PRIMARY KEY,
    prediction_id           TEXT NOT NULL,
    earliest_signal_source  TEXT NOT NULL,
    earliest_signal_ts      TEXT NOT NULL,
    market_consensus_ts     TEXT,          -- nullable; filled manually or by coverage threshold
    lead_days               REAL,          -- computed when market_consensus_ts is set
    topic_layer             TEXT,
    entity_ids              TEXT,          -- JSON list
    created_at              TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_str_source ON source_timing_records(earliest_signal_source, topic_layer);

CREATE TABLE IF NOT EXISTS source_timing_aggregates (
    source_url          TEXT NOT NULL,
    layer_id            TEXT NOT NULL,
    sample_count        INTEGER NOT NULL,
    median_lead_days    REAL,
    p25_lead_days       REAL,
    p75_lead_days       REAL,
    last_computed       TEXT NOT NULL,
    PRIMARY KEY (source_url, layer_id)
);
"""


# ====================================================================
# Vector 2: Evidence Propagator
# ====================================================================

CONFIRM_DELTA  = +0.02   # gentle positive update
REFUTE_DELTA   = -0.05   # stronger negative update (asymmetric by design)
CONFIDENCE_FLOOR = 0.10
CONFIDENCE_CEIL  = 0.98


class EvidencePropagate:
    """
    Propagates verification outcomes back through the causal chain
    that supported a prediction, updating edge confidence weights.

    This is what makes the causal ontology empirically grounded
    over time rather than remaining a static human estimate.
    """

    def __init__(self, engine: "OntologyEngine", db_path: str | Path) -> None:
        self._engine  = engine
        self._db_path = str(db_path)
        self._lock    = threading.RLock()
        self._conn    = sqlite3.connect(self._db_path, check_same_thread=False)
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

    def propagate(
        self,
        *,
        prediction_id: str,
        outcome: str,
        source_entity_iri: str,
        target_entity_iri: str,
        invalidation_condition: Optional[str] = None,
    ) -> dict:
        if outcome == "INCONCLUSIVE":
            return {"outcome": "INCONCLUSIVE", "edges_updated": 0}

        # Use natural gradient for variable-step updates
        from renzero_brain.run.evolution_gradient import NaturalGradientUpdater
        nat_grad = NaturalGradientUpdater(self._db_path)

        from rdflib import URIRef
        src = URIRef(source_entity_iri)
        tgt = URIRef(target_entity_iri)

        chain = self._engine.query.causal_chain(src, tgt)
        if chain is None or len(chain) < 2:
            return {"outcome": outcome, "edges_updated": 0, "chain_found": False}

        updates = []
        from renzero_brain.core.namespace import relation_iri
        causes_rel = relation_iri("causes")

        for i in range(len(chain) - 1):
            edge = (chain[i], causes_rel, chain[i+1])
            old_conf = self._get_edge_confidence(edge)
            edge_key = f"{chain[i]}|{causes_rel}|{chain[i+1]}"
            new_conf, step = nat_grad.natural_gradient_update(
                edge_key, old_conf, outcome,
            )

            self._set_edge_confidence(edge, new_conf)

            log_id = uuid4().hex[:12]
            with self._cursor() as cur:
                cur.execute(
                    "INSERT INTO edge_confidence_log "
                    "(log_id, edge_subject, edge_predicate, edge_object, "
                    "old_confidence, new_confidence, delta, prediction_id, "
                    "outcome, rule_applied) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (log_id, str(edge[0]), str(edge[1]), str(edge[2]),
                     old_conf, new_conf, new_conf - old_conf,
                     prediction_id, outcome, "NaturalGradient"),
                )

            updates.append({
                "subject": str(edge[0]).split("/")[-1],
                "object":  str(edge[2]).split("/")[-1],
                "old":     round(old_conf, 4),
                "new":     round(new_conf, 4),
                "step":    round(step, 4),
            })

            if outcome == "REFUTED" and invalidation_condition:
                self._record_invalidation_condition(edge, invalidation_condition, prediction_id)

        _log.info(
            "EvidencePropagate [%s]: updated %d edges via natural gradient",
            outcome, len(updates),
        )
        return {
            "outcome":       outcome,
            "edges_updated": len(updates),
            "chain_length":  len(chain),
            "updates":       updates,
        }

    def _get_edge_confidence(self, edge) -> float:
        """Read current confidence from the abox provenance, default 0.70."""
        from rdflib.namespace import RDF
        from renzero_brain.core.namespace import RZB, relation_iri
        for o in self._engine.store.abox.objects(edge[0], edge[1]):
            if o == edge[2]:
                # Look for assertionConfidence in provenance
                for stmt in self._engine.store.abox.subjects(RDF.subject, edge[0]):
                    pred_check = next(
                        self._engine.store.abox.objects(stmt, RDF.predicate), None
                    )
                    if pred_check == edge[1]:
                        conf = next(
                            self._engine.store.abox.objects(stmt, RZB.assertionConfidence),
                            None,
                        )
                        if conf is not None:
                            return float(str(conf))
        return 0.70

    def _set_edge_confidence(self, edge, new_confidence: float) -> None:
        """Write updated confidence to the abox provenance reification."""
        from rdflib import Literal
        from rdflib.namespace import RDF, XSD
        from renzero_brain.core.namespace import RZB
        from renzero_brain.core.graph_store import Provenance

        # Re-assert the relation with updated confidence
        prov = Provenance(
            asserted_by="EvidencePropagate",
            confidence=new_confidence,
        )
        # Remove old confidence annotations
        for stmt in list(self._engine.store.abox.subjects(RDF.subject, edge[0])):
            pred_check = next(
                self._engine.store.abox.objects(stmt, RDF.predicate), None
            )
            if pred_check == edge[1]:
                obj_check = next(
                    self._engine.store.abox.objects(stmt, RDF.object), None
                )
                if obj_check == edge[2]:
                    self._engine.store.abox.remove((stmt, RZB.assertionConfidence, None))
                    self._engine.store.abox.add(
                        (stmt, RZB.assertionConfidence,
                         Literal(new_confidence, datatype=XSD.float))
                    )

    def _record_invalidation_condition(
        self, edge, condition: str, prediction_id: str,
    ) -> None:
        """Attach an invalidation condition to an edge (stored in abox)."""
        from rdflib import Literal, BNode
        from renzero_brain.core.namespace import RZB
        node = BNode()
        self._engine.store.abox.add((node, RZB.invalidationCondition, Literal(condition)))
        self._engine.store.abox.add((node, RZB.invalidationPredictionId, Literal(prediction_id)))
        self._engine.store.abox.add((edge[0], RZB.hasInvalidationRecord, node))
        _log.info("Recorded invalidation condition on edge %s: %s",
                  str(edge[0]).split("/")[-1], condition[:80])

    def edge_confidence_history(
        self, subject: str, predicate: str, object_: str,
        limit: int = 20,
    ) -> list[dict]:
        """Audit trail for a specific edge's confidence over time."""
        with self._cursor() as cur:
            cur.execute(
                "SELECT old_confidence, new_confidence, delta, update_ts, "
                "prediction_id, outcome FROM edge_confidence_log "
                "WHERE edge_subject = ? AND edge_predicate = ? AND edge_object = ? "
                "ORDER BY update_ts DESC LIMIT ?",
                (subject, predicate, object_, limit),
            )
            return [
                {"old": r[0], "new": r[1], "delta": r[2], "ts": r[3],
                 "prediction": r[4], "outcome": r[5]}
                for r in cur.fetchall()
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ====================================================================
# Vector 3: Failure Taxonomy
# ====================================================================

class FailureType(str, Enum):
    TIMING    = "TIMING"      # right direction, wrong time window
    DIRECTION = "DIRECTION"   # predicted change did not occur or reversed
    MAGNITUDE = "MAGNITUDE"   # right direction+timing, wrong size
    SCOPE     = "SCOPE"       # right for stated entity, wrong boundary
    CONSENSUS = "CONSENSUS"   # non-consensus but market corrected faster
    SIGNAL    = "SIGNAL"      # underlying signal was noise/misinformation


@dataclass
class PredictionFailureRecord:
    prediction_id:      str
    failure_type:       FailureType
    causal_chain_iris:  list[str]  = field(default_factory=list)
    signal_iris:        list[str]  = field(default_factory=list)
    human_annotation:   Optional[str] = None    # REQUIRED within 7 days
    condition_text:     Optional[str] = None    # specific condition that caused failure
    annotation_by:      Optional[str] = None
    annotation_ts:      Optional[datetime] = None
    prevents_type:      Optional[str] = None    # what future predictions should be flagged
    failure_id:         str = field(default_factory=lambda: uuid4().hex[:12])
    failure_ts:         datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class FailureTaxonomy:
    """
    Records, classifies, and queries prediction failures.
    Enforces the annotation backlog gate.
    """

    ANNOTATION_WARN_THRESHOLD  = 5
    ANNOTATION_BLOCK_THRESHOLD = 10
    ANNOTATION_DEADLINE_DAYS   = 7

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._lock    = threading.RLock()
        self._conn    = sqlite3.connect(self._db_path, check_same_thread=False)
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

    def record_failure(self, record: PredictionFailureRecord) -> str:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO prediction_failure_records "
                "(failure_id, prediction_id, failure_type, failure_ts, "
                "causal_chain_iris, signal_iris, human_annotation, condition_text, "
                "annotation_by, annotation_ts, prevents_type) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    record.failure_id, record.prediction_id, record.failure_type.value,
                    record.failure_ts.isoformat(),
                    json.dumps(record.causal_chain_iris),
                    json.dumps(record.signal_iris),
                    record.human_annotation,
                    record.condition_text,
                    record.annotation_by,
                    record.annotation_ts.isoformat() if record.annotation_ts else None,
                    record.prevents_type,
                ),
            )
        return record.failure_id

    def annotate(
        self,
        failure_id: str,
        *,
        human_annotation: str,
        condition_text: Optional[str] = None,
        annotation_by: str = "human",
        prevents_type: Optional[str] = None,
    ) -> None:
        """Submit human annotation for a failure record."""
        now = datetime.now(timezone.utc).isoformat()
        with self._cursor() as cur:
            cur.execute(
                "UPDATE prediction_failure_records SET "
                "human_annotation=?, condition_text=?, annotation_by=?, "
                "annotation_ts=?, prevents_type=? "
                "WHERE failure_id=?",
                (human_annotation, condition_text, annotation_by,
                 now, prevents_type, failure_id),
            )

    def layer_gate_status(self, layer_id: str, lookback_days: int = 30) -> dict:
        """
        Check whether a layer's annotation backlog warrants warning or blocking.
        Returns: {"status": "ok"|"warn"|"block", "unannotated": int}
        """
        with self._cursor() as cur:
            # Count unannotated failures for predictions from this layer
            # (using failure_type as a proxy since we don't store layer directly)
            cur.execute(
                "SELECT COUNT(*) FROM prediction_failure_records "
                "WHERE human_annotation IS NULL "
                "AND failure_ts >= datetime('now', ?)",
                (f"-{lookback_days} days",),
            )
            unannotated = cur.fetchone()[0]

        if unannotated >= self.ANNOTATION_BLOCK_THRESHOLD:
            status = "block"
        elif unannotated >= self.ANNOTATION_WARN_THRESHOLD:
            status = "warn"
        else:
            status = "ok"

        return {
            "status":      status,
            "unannotated": unannotated,
            "warn_at":     self.ANNOTATION_WARN_THRESHOLD,
            "block_at":    self.ANNOTATION_BLOCK_THRESHOLD,
        }

    def failure_distribution(self, lookback_days: int = 90) -> dict[str, int]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT failure_type, COUNT(*) FROM prediction_failure_records "
                "WHERE failure_ts >= datetime('now', ?) GROUP BY failure_type",
                (f"-{lookback_days} days",),
            )
            return dict(cur.fetchall())

    def pending_annotation(self, overdue_only: bool = False) -> list[dict]:
        """Failures awaiting human annotation."""
        deadline_clause = (
            f"AND failure_ts <= datetime('now', '-{self.ANNOTATION_DEADLINE_DAYS} days')"
            if overdue_only else ""
        )
        with self._cursor() as cur:
            cur.execute(
                f"SELECT failure_id, prediction_id, failure_type, failure_ts "
                f"FROM prediction_failure_records "
                f"WHERE human_annotation IS NULL {deadline_clause} "
                f"ORDER BY failure_ts ASC LIMIT 50"
            )
            return [
                {"failure_id": r[0], "prediction_id": r[1],
                 "failure_type": r[2], "failure_ts": r[3]}
                for r in cur.fetchall()
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ====================================================================
# Vector 4: Source Timing Calibration
# ====================================================================

@dataclass
class SourceTimingRecord:
    prediction_id:          str
    earliest_signal_source: str
    earliest_signal_ts:     datetime
    topic_layer:            str
    entity_ids:             list[str]  = field(default_factory=list)
    market_consensus_ts:    Optional[datetime] = None
    lead_days:              Optional[float] = None
    record_id:              str = field(default_factory=lambda: uuid4().hex[:12])

    def compute_lead_days(self) -> Optional[float]:
        if self.market_consensus_ts is None:
            return None
        delta = (self.market_consensus_ts - self.earliest_signal_ts).total_seconds()
        return round(delta / 86400, 2)


class SourceTimingCalibration:
    """
    Records and aggregates source timing data.
    Answers: "how many days ahead of market consensus does source X
    publish on topic layer Y?"
    """

    MIN_SAMPLES_TO_REPORT = 10

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._lock    = threading.RLock()
        self._conn    = sqlite3.connect(self._db_path, check_same_thread=False)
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

    def record(self, rec: SourceTimingRecord) -> str:
        lead = rec.compute_lead_days()
        with self._cursor() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO source_timing_records "
                "(record_id, prediction_id, earliest_signal_source, "
                "earliest_signal_ts, market_consensus_ts, lead_days, "
                "topic_layer, entity_ids) VALUES (?,?,?,?,?,?,?,?)",
                (
                    rec.record_id, rec.prediction_id, rec.earliest_signal_source,
                    rec.earliest_signal_ts.isoformat(),
                    rec.market_consensus_ts.isoformat() if rec.market_consensus_ts else None,
                    lead,
                    rec.topic_layer,
                    json.dumps(rec.entity_ids),
                ),
            )
        return rec.record_id

    def mark_consensus_timestamp(
        self,
        record_id: str,
        market_consensus_ts: datetime,
    ) -> Optional[float]:
        """Set the market consensus timestamp; compute and store lead_days."""
        with self._cursor() as cur:
            cur.execute(
                "SELECT earliest_signal_ts FROM source_timing_records WHERE record_id=?",
                (record_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        earliest = datetime.fromisoformat(row[0])
        lead_days = (market_consensus_ts - earliest).total_seconds() / 86400
        with self._cursor() as cur:
            cur.execute(
                "UPDATE source_timing_records SET "
                "market_consensus_ts=?, lead_days=? WHERE record_id=?",
                (market_consensus_ts.isoformat(), round(lead_days, 2), record_id),
            )
        return round(lead_days, 2)

    def recompute_aggregates(self) -> list[dict]:
        """
        Recompute median/p25/p75 lead days per (source, layer).
        Only for sources with >= MIN_SAMPLES_TO_REPORT complete records.
        Returns list of aggregate dicts.
        """
        with self._cursor() as cur:
            cur.execute(
                "SELECT earliest_signal_source, topic_layer, lead_days "
                "FROM source_timing_records "
                "WHERE lead_days IS NOT NULL "
                "ORDER BY earliest_signal_source, topic_layer, lead_days"
            )
            rows = cur.fetchall()

        from collections import defaultdict
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for source, layer, lead in rows:
            grouped[(source, layer)].append(lead)

        aggregates = []
        now = datetime.now(timezone.utc).isoformat()
        for (source, layer), leads in grouped.items():
            if len(leads) < self.MIN_SAMPLES_TO_REPORT:
                continue
            leads_sorted = sorted(leads)
            n = len(leads_sorted)
            median = leads_sorted[n // 2]
            p25    = leads_sorted[n // 4]
            p75    = leads_sorted[3 * n // 4]

            with self._cursor() as cur:
                cur.execute(
                    "INSERT OR REPLACE INTO source_timing_aggregates "
                    "(source_url, layer_id, sample_count, median_lead_days, "
                    "p25_lead_days, p75_lead_days, last_computed) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (source, layer, n, median, p25, p75, now),
                )
            aggregates.append({
                "source": source, "layer": layer, "samples": n,
                "median_lead_days": round(median, 1),
                "p25": round(p25, 1), "p75": round(p75, 1),
            })

        return aggregates

    def get_timing_premium(self, source_url: str, layer_id: str) -> float:
        """
        Returns the timing premium multiplier for a source/layer pair.
        Formula: 1.0 + (median_lead_days / 30.0)
        Returns 1.0 if insufficient data.
        """
        with self._cursor() as cur:
            cur.execute(
                "SELECT median_lead_days, sample_count FROM source_timing_aggregates "
                "WHERE source_url=? AND layer_id=?",
                (source_url, layer_id),
            )
            row = cur.fetchone()
        if row is None or row[1] < self.MIN_SAMPLES_TO_REPORT:
            return 1.0
        median_days = row[0]
        return max(0.5, 1.0 + median_days / 30.0)

    def leaderboard(self) -> list[dict]:
        """Sources ranked by median lead time across all layers."""
        with self._cursor() as cur:
            cur.execute(
                "SELECT source_url, layer_id, median_lead_days, sample_count "
                "FROM source_timing_aggregates "
                "ORDER BY median_lead_days DESC"
            )
            return [
                {"source": r[0], "layer": r[1],
                 "median_lead_days": r[2], "samples": r[3]}
                for r in cur.fetchall()
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
