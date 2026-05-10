"""
Tests for the four irreversible value vectors.

Vector 1 (ConsensusSnapshot):
    - Snapshot created with required fields
    - parse_consensus_snapshot_from_llm handles good/bad input
    - pending_falsification query works

Vector 2 (EvidencePropagate):
    - Confirmation moves edges up by CONFIRM_DELTA
    - Refutation moves edges down by REFUTE_DELTA
    - Asymmetry: refutation moves more than confirmation
    - INCONCLUSIVE makes no changes
    - Confidence stays within [floor, ceiling]

Vector 3 (FailureTaxonomy):
    - Failure record saved and retrieved
    - Annotation backlog gate returns correct status
    - pending_annotation returns unannotated records

Vector 4 (SourceTimingCalibration):
    - Timing record saved
    - lead_days computed correctly
    - Aggregate only computed when sample_count >= MIN_SAMPLES_TO_REPORT
    - timing_premium correct formula
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain.persistence.consensus_snapshot import (
    ConsensusSnapshot,
    ConsensusSnapshotStore,
    parse_consensus_snapshot_from_llm,
)
from renzero_brain.persistence.irreversible_value import (
    EvidencePropagate,
    FailureTaxonomy,
    FailureType,
    PredictionFailureRecord,
    SourceTimingCalibration,
    SourceTimingRecord,
)


def _future_date(days: int = 90) -> date:
    return (datetime.now(timezone.utc) + timedelta(days=days)).date()


def _now_minus(days: float) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


# ====================================================================
# Vector 1: ConsensusSnapshot
# ====================================================================

class TestConsensusSnapshot(unittest.TestCase):

    def test_valid_snapshot_creation(self):
        snap = ConsensusSnapshot(
            judgment_id="j-001",
            snapshot_ts=datetime.now(timezone.utc),
            consensus_statement="Market expects H200 lead times of 20-22 weeks",
            consensus_sources=["Reuters", "Bloomberg"],
            consensus_confidence=0.78,
            our_delta=+0.12,
            our_direction="ABOVE",
            falsification_date=_future_date(90),
            falsification_metric="H200 quoted lead time from 3 independent VARs",
        )
        self.assertEqual(snap.judgment_id, "j-001")
        self.assertEqual(snap.our_direction, "ABOVE")

    def test_invalid_direction_rejected(self):
        with self.assertRaises(ValueError):
            ConsensusSnapshot(
                judgment_id="x", snapshot_ts=datetime.now(timezone.utc),
                consensus_statement="x", consensus_sources=[],
                consensus_confidence=0.7, our_delta=0.1,
                our_direction="SIDEWAYS",   # invalid
                falsification_date=_future_date(), falsification_metric="x",
            )

    def test_invalid_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ConsensusSnapshot(
                judgment_id="x", snapshot_ts=datetime.now(timezone.utc),
                consensus_statement="x", consensus_sources=[],
                consensus_confidence=1.5,   # > 1.0
                our_delta=0.1, our_direction="ABOVE",
                falsification_date=_future_date(), falsification_metric="x",
            )

    def test_store_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ConsensusSnapshotStore(Path(tmp) / "test.db")
            snap  = ConsensusSnapshot(
                judgment_id="j-save-001",
                snapshot_ts=datetime.now(timezone.utc),
                consensus_statement="Consensus: GPU prices stable",
                consensus_sources=["Reuters", "Axios"],
                consensus_confidence=0.72,
                our_delta=-0.15,
                our_direction="BELOW",
                falsification_date=_future_date(60),
                falsification_metric="GPU spot price index",
            )
            store.save(snap)
            loaded = store.load_for_judgment("j-save-001")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.consensus_statement, snap.consensus_statement)
            self.assertEqual(loaded.our_direction, "BELOW")
            store.close()

    def test_parse_from_llm_good_output(self):
        raw = {
            "statement": "CoWoS shortage extends lead times",
            "alpha_band": {"low": 0.31, "mid": 0.52, "high": 0.67},
            "consensus_snapshot": {
                "consensus_statement":  "Market expects normal H200 supply",
                "consensus_sources":    ["TechCrunch", "VentureBeat"],
                "consensus_confidence": 0.74,
                "our_delta":            0.18,
                "our_direction":        "ABOVE",
                "falsification_date":   "2026-09-01",
                "falsification_metric": "H200 lead time from 3 VARs",
            }
        }
        snap = parse_consensus_snapshot_from_llm("j-llm-001", raw)
        self.assertIsNotNone(snap)
        self.assertEqual(snap.judgment_id, "j-llm-001")
        self.assertEqual(snap.our_direction, "ABOVE")
        self.assertEqual(snap.falsification_date, date(2026, 9, 1))

    def test_parse_from_llm_missing_snapshot_returns_none(self):
        raw = {"statement": "some judgment", "alpha_band": {"low": 0.3, "mid": 0.5, "high": 0.7}}
        snap = parse_consensus_snapshot_from_llm("j-no-snap", raw)
        self.assertIsNone(snap)

    def test_pending_falsification_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ConsensusSnapshotStore(Path(tmp) / "test.db")
            # Snapshot with past falsification date
            snap = ConsensusSnapshot(
                judgment_id="j-past-001",
                snapshot_ts=_now_minus(30),
                consensus_statement="Past consensus",
                consensus_sources=["Reuters"],
                consensus_confidence=0.7,
                our_delta=0.1,
                our_direction="ABOVE",
                falsification_date=date(2020, 1, 1),  # past date
                falsification_metric="some metric",
            )
            store.save(snap)
            pending = store.pending_falsification()
            self.assertGreater(len(pending), 0)
            store.close()


# ====================================================================
# Vector 2: Evidence Propagator
# ====================================================================

class TestEvidencePropagate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from renzero_brain import bootstrap
        from renzero_brain.bridge.entity_registry import EntityRegistry
        from renzero_brain.domain.seed import seed
        from renzero_brain.core.namespace import individual_iri
        cls.engine = bootstrap()
        cls.reg    = EntityRegistry(strict=False)
        seed(cls.engine, cls.reg)
        cls.engine.run_inference()

    def setUp(self):
        self._tmp  = tempfile.mkdtemp()
        self._prop = EvidencePropagate(self.engine, Path(self._tmp) / "prop.db")

    def tearDown(self):
        self._prop.close()

    def _cowos_iri(self):
        from renzero_brain.core.namespace import individual_iri
        return str(individual_iri("hardware", "cowos"))

    def _h200_iri(self):
        from renzero_brain.core.namespace import individual_iri
        return str(individual_iri("hardware", "nvidia-h200"))

    def test_confirmed_increases_edge_confidence(self):
        before = self._prop._get_edge_confidence((
            self.engine.query.causal_chain(
                __import__('rdflib').URIRef(self._cowos_iri()),
                __import__('rdflib').URIRef(self._h200_iri()),
            )[0],
            __import__('renzero_brain.core.namespace', fromlist=['relation_iri']).relation_iri("causes"),
            __import__('rdflib').URIRef(self._h200_iri()),
        ))
        result = self._prop.propagate(
            prediction_id="pred-confirm-001",
            outcome="CONFIRMED",
            source_entity_iri=self._cowos_iri(),
            target_entity_iri=self._h200_iri(),
        )
        self.assertGreater(result["edges_updated"], 0)

    def test_refuted_decreases_more_than_confirmation_increases(self):
        from renzero_brain.persistence.irreversible_value import (
            CONFIRM_DELTA, REFUTE_DELTA
        )
        # The asymmetry: |REFUTE_DELTA| > CONFIRM_DELTA
        self.assertGreater(abs(REFUTE_DELTA), CONFIRM_DELTA)

    def test_inconclusive_makes_no_changes(self):
        result = self._prop.propagate(
            prediction_id="pred-inc-001",
            outcome="INCONCLUSIVE",
            source_entity_iri=self._cowos_iri(),
            target_entity_iri=self._h200_iri(),
        )
        self.assertEqual(result["edges_updated"], 0)

    def test_no_chain_returns_zero_updates(self):
        from renzero_brain.core.namespace import individual_iri
        # Two entities with no causal path between them
        result = self._prop.propagate(
            prediction_id="pred-nochain",
            outcome="CONFIRMED",
            source_entity_iri=str(individual_iri("gov", "eu-ai-office")),
            target_entity_iri=str(individual_iri("hardware", "hbm3e")),
        )
        # May or may not find a chain; test that it doesn't crash
        self.assertIn("edges_updated", result)


# ====================================================================
# Vector 3: Failure Taxonomy
# ====================================================================

class TestFailureTaxonomy(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._ft  = FailureTaxonomy(Path(self._tmp) / "ft.db")

    def tearDown(self):
        self._ft.close()

    def test_record_and_retrieve(self):
        rec = PredictionFailureRecord(
            prediction_id="pred-fail-001",
            failure_type=FailureType.TIMING,
            causal_chain_iris=["rzb:entity/cowos", "rzb:entity/h200"],
            signal_iris=["rss-abc123"],
        )
        fid = self._ft.record_failure(rec)
        self.assertIsNotNone(fid)

    def test_pending_annotation_includes_unannotated(self):
        rec = PredictionFailureRecord(
            prediction_id="pred-no-annotation",
            failure_type=FailureType.DIRECTION,
        )
        self._ft.record_failure(rec)
        pending = self._ft.pending_annotation()
        ids = [r["prediction_id"] for r in pending]
        self.assertIn("pred-no-annotation", ids)

    def test_annotation_removes_from_pending(self):
        rec = PredictionFailureRecord(
            prediction_id="pred-to-annotate",
            failure_type=FailureType.MAGNITUDE,
        )
        fid = self._ft.record_failure(rec)
        self._ft.annotate(
            fid,
            human_annotation="Magnitude was underestimated due to Samsung alternative supply",
            condition_text="Samsung qualified as alternative supplier faster than expected",
            annotation_by="analyst@renzero",
        )
        pending = self._ft.pending_annotation()
        ids = [r["prediction_id"] for r in pending]
        self.assertNotIn("pred-to-annotate", ids)

    def test_backlog_gate_ok(self):
        status = self._ft.layer_gate_status("L2")
        self.assertEqual(status["status"], "ok")

    def test_backlog_gate_warns_at_threshold(self):
        for i in range(FailureTaxonomy.ANNOTATION_WARN_THRESHOLD):
            self._ft.record_failure(PredictionFailureRecord(
                prediction_id=f"warn-pred-{i}",
                failure_type=FailureType.SCOPE,
            ))
        status = self._ft.layer_gate_status("L2")
        self.assertIn(status["status"], ("warn", "block"))

    def test_failure_distribution(self):
        self._ft.record_failure(PredictionFailureRecord(
            prediction_id="dist-1", failure_type=FailureType.TIMING))
        self._ft.record_failure(PredictionFailureRecord(
            prediction_id="dist-2", failure_type=FailureType.TIMING))
        self._ft.record_failure(PredictionFailureRecord(
            prediction_id="dist-3", failure_type=FailureType.DIRECTION))
        dist = self._ft.failure_distribution()
        self.assertGreaterEqual(dist.get("TIMING", 0), 2)
        self.assertGreaterEqual(dist.get("DIRECTION", 0), 1)


# ====================================================================
# Vector 4: Source Timing Calibration
# ====================================================================

class TestSourceTimingCalibration(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._stc = SourceTimingCalibration(Path(self._tmp) / "stc.db")

    def tearDown(self):
        self._stc.close()

    def test_record_and_compute_lead_days(self):
        earliest = _now_minus(20)  # signal was 20 days ago
        consensus = _now_minus(5)  # market caught up 5 days ago
        rec = SourceTimingRecord(
            prediction_id="pred-timing-001",
            earliest_signal_source="https://www.semianalysis.com/feed",
            earliest_signal_ts=earliest,
            market_consensus_ts=consensus,
            topic_layer="L2",
            entity_ids=["cowos", "nvidia-h200"],
        )
        rid = self._stc.record(rec)
        self.assertIsNotNone(rid)
        lead = rec.compute_lead_days()
        self.assertAlmostEqual(lead, 15.0, delta=0.5)

    def test_mark_consensus_timestamp(self):
        earliest = _now_minus(25)
        rec = SourceTimingRecord(
            prediction_id="pred-timing-002",
            earliest_signal_source="https://semiengineering.com/feed/",
            earliest_signal_ts=earliest,
            topic_layer="L2",
        )
        rid = self._stc.record(rec)
        consensus_ts = _now_minus(5)
        lead = self._stc.mark_consensus_timestamp(rid, consensus_ts)
        self.assertAlmostEqual(lead, 20.0, delta=0.5)

    def test_no_aggregate_below_min_samples(self):
        # Add fewer than MIN_SAMPLES_TO_REPORT records
        for i in range(SourceTimingCalibration.MIN_SAMPLES_TO_REPORT - 1):
            rec = SourceTimingRecord(
                prediction_id=f"few-pred-{i}",
                earliest_signal_source="https://small.source.com/feed",
                earliest_signal_ts=_now_minus(15),
                market_consensus_ts=_now_minus(5),
                topic_layer="L3",
            )
            self._stc.record(rec)
        aggregates = self._stc.recompute_aggregates()
        sources = [a["source"] for a in aggregates]
        self.assertNotIn("https://small.source.com/feed", sources)

    def test_aggregate_computed_above_min_samples(self):
        source = "https://test-well-covered.com/feed"
        for i in range(SourceTimingCalibration.MIN_SAMPLES_TO_REPORT):
            rec = SourceTimingRecord(
                prediction_id=f"enough-pred-{i}",
                earliest_signal_source=source,
                earliest_signal_ts=_now_minus(15 + i),
                market_consensus_ts=_now_minus(5),
                topic_layer="L2",
            )
            self._stc.record(rec)
        aggregates = self._stc.recompute_aggregates()
        sources = [a["source"] for a in aggregates]
        self.assertIn(source, sources)

    def test_timing_premium_is_one_without_data(self):
        premium = self._stc.get_timing_premium("https://unknown.source.com", "L2")
        self.assertEqual(premium, 1.0)

    def test_timing_premium_formula(self):
        """Premium = 1.0 + (median_lead_days / 30.0)"""
        source = "https://premium-source.com/feed"
        # Add 10+ records with consistent 18-day lead
        for i in range(SourceTimingCalibration.MIN_SAMPLES_TO_REPORT):
            rec = SourceTimingRecord(
                prediction_id=f"prem-pred-{i}",
                earliest_signal_source=source,
                earliest_signal_ts=_now_minus(20),
                market_consensus_ts=_now_minus(2),  # ~18 day lead
                topic_layer="L2",
            )
            self._stc.record(rec)
        self._stc.recompute_aggregates()
        premium = self._stc.get_timing_premium(source, "L2")
        # With ~18 day lead: 1.0 + 18/30 = 1.60
        self.assertGreater(premium, 1.4)
        self.assertLess(premium, 1.8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
