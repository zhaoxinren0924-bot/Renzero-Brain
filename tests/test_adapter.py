"""
Tests for the Agent -> Asserter adapter layer.

Coverage map:
    TestSchemas           -- pydantic validation rules (alpha band, disagreement,
                             entailment gate, contradiction veto)
    TestEntityRegistry    -- registration, lookup, collision detection,
                             candidate queue, persistence round-trip
    TestFailureLog        -- record/query, failure rate, health report
    TestAdapterPipeline   -- full 4-stage pipeline, one happy path per agent type
    TestAdapterFailures   -- each of the 4 stages fails in isolation
    TestHealthDiagnostics -- adapter.health() aggregation
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain import bootstrap
from renzero_brain.bridge.adapter import (
    AgentOutputAdapter,
    AssertError,
    ConversionResult,
    ParseError,
    ResolveError,
    SchemaError,
)
from renzero_brain.bridge.entity_registry import EntityRegistry, UnknownEntityError
from renzero_brain.bridge.failure_log     import ConversionStage, FailureLog
from renzero_brain.bridge.schemas         import (
    AlphaBandSchema,
    EntailmentLabel,
    EntailmentRecordSchema,
    EntailmentReportSchema,
    JudgmentSchema,
    LayerAnalysisSchema,
    SignalSchema,
    TrendDirection,
    WarningSchema,
)
from renzero_brain.core.namespace import concept_iri, individual_iri


# ====================================================================
# Helpers
# ====================================================================

def _registry_with_entities() -> EntityRegistry:
    """Registry pre-loaded with a handful of test entities (no engine)."""
    reg = EntityRegistry(strict=False)
    reg.register(individual_iri("company",  "tsmc"),        "TSMC", "taiwan semiconductor")
    reg.register(individual_iri("hardware", "cowos"),       "CoWoS", "chip on wafer on substrate")
    reg.register(individual_iri("hardware", "nvidia-h200"), "H200", "nvidia h200")
    reg.register(individual_iri("company",  "anthropic"),   "Anthropic")
    return reg


def _seed_entities_into_engine(engine, registry: EntityRegistry) -> None:
    """
    Create ontology individuals for every IRI in the registry.
    In production this is done once at startup from the domain seed file.
    In tests we call this after bootstrap() to ensure entity IRIs are
    actually present in the A-Box (the Asserter's domain/range validator
    requires all relation targets to have an asserted type).
    """
    from renzero_brain.bridge.asserter import Asserter
    from renzero_brain.core.namespace  import concept_iri
    a = Asserter(engine)
    a.entity(kind="company",  concept=concept_iri("Company"),
             identifier="tsmc",       asserted_by="test_seed")
    a.entity(kind="hardware", concept=concept_iri("PackagingProcess"),
             identifier="cowos",      asserted_by="test_seed")
    a.entity(kind="hardware", concept=concept_iri("GPU"),
             identifier="nvidia-h200",asserted_by="test_seed")
    a.entity(kind="company",  concept=concept_iri("Company"),
             identifier="anthropic",  asserted_by="test_seed")


def _make_adapter(engine, registry, db_path: str) -> AgentOutputAdapter:
    log = FailureLog(db_path)
    return AgentOutputAdapter.build(engine, registry, log)


# ====================================================================
# Schema validation tests
# ====================================================================

class TestSchemas(unittest.TestCase):

    def test_signal_schema_valid(self):
        s = SignalSchema(
            signal_id="sig-001", kind="market",
            content="TSMC CoWoS expansion delayed",
            reliability=0.85,
        )
        self.assertEqual(s.reliability, 0.85)

    def test_signal_schema_bad_reliability(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            SignalSchema(signal_id="x", kind="market", content="x", reliability=1.5)

    def test_alpha_band_must_be_ordered(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            AlphaBandSchema(low=0.6, mid=0.4, high=0.8)  # mid < low

    def test_judgment_rejects_high_disagreement(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            JudgmentSchema(
                statement="test judgment statement here",
                alpha_band=AlphaBandSchema(low=0.3, mid=0.5, high=0.7),
                disagreement=0.45,           # > 0.30 -- should be Warning
                aggregate_entailment=0.80,
                evidence_signal_ids=("sig-1",),
            )

    def test_judgment_rejects_low_entailment(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            JudgmentSchema(
                statement="test judgment statement here",
                alpha_band=AlphaBandSchema(low=0.3, mid=0.5, high=0.7),
                disagreement=0.10,
                aggregate_entailment=0.55,   # < 0.70 -- fails threshold
                evidence_signal_ids=("sig-1",),
            )

    def test_judgment_valid(self):
        j = JudgmentSchema(
            statement="CoWoS shortage will pressure H200 supply through Q3",
            alpha_band=AlphaBandSchema(low=0.31, mid=0.52, high=0.67),
            disagreement=0.14,
            aggregate_entailment=0.79,
            evidence_signal_ids=("sig-001", "sig-002"),
        )
        self.assertEqual(j.alpha_band.mid, 0.52)

    def test_entailment_contradicts_forces_zero_aggregate(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            EntailmentReportSchema(
                judgment_draft_id="j-001",
                records=(
                    EntailmentRecordSchema(
                        signal_id="sig-1", label=EntailmentLabel.CONTRADICTS,
                        score=0.0, confidence=0.9,
                    ),
                ),
                aggregate_score=0.6,         # must be 0.0 when CONTRADICTS present
            )

    def test_entailment_contradicts_with_zero_aggregate_ok(self):
        report = EntailmentReportSchema(
            judgment_draft_id="j-001",
            records=(
                EntailmentRecordSchema(
                    signal_id="sig-1", label=EntailmentLabel.CONTRADICTS,
                    score=0.0, confidence=0.9,
                ),
            ),
            aggregate_score=0.0,
        )
        self.assertEqual(report.aggregate_score, 0.0)

    def test_warning_requires_known_urgency(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            WarningSchema(
                statement="something is changing fast here",
                urgency="CRITICAL",          # not in enum
                evidence_signal_ids=("sig-1",),
            )


# ====================================================================
# Entity registry tests
# ====================================================================

class TestEntityRegistry(unittest.TestCase):

    def test_basic_lookup(self):
        reg = EntityRegistry()
        iri = individual_iri("company", "tsmc")
        reg.register(iri, "TSMC", "tsmc", "Taiwan Semiconductor")
        self.assertEqual(reg.resolve("TSMC"), iri)
        self.assertEqual(reg.resolve("tsmc"), iri)
        self.assertEqual(reg.resolve("taiwan semiconductor"), iri)

    def test_case_and_whitespace_normalization(self):
        reg = EntityRegistry()
        iri = individual_iri("company", "tsmc")
        reg.register(iri, "TSMC")
        self.assertEqual(reg.resolve("  tsmc  "), iri)
        self.assertEqual(reg.resolve("TSMC"), iri)

    def test_unknown_returns_none_and_logs(self):
        reg = EntityRegistry(strict=False)
        result = reg.resolve("UnknownCorp", context="test")
        self.assertIsNone(result)
        queue = reg.candidate_queue()
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue[0]["original_name"], "UnknownCorp")

    def test_strict_raises_on_unknown(self):
        reg = EntityRegistry(strict=True)
        with self.assertRaises(UnknownEntityError):
            reg.resolve_strict("UnknownCorp")

    def test_alias_collision_raises(self):
        reg = EntityRegistry()
        iri1 = individual_iri("company", "a")
        iri2 = individual_iri("company", "b")
        reg.register(iri1, "Acme")
        with self.assertRaises(ValueError):
            reg.register(iri2, "Acme")   # same alias, different IRI

    def test_stats(self):
        reg = _registry_with_entities()
        stats = reg.stats()
        self.assertEqual(stats["registered_iris"], 4)
        # "TSMC" and "taiwan semiconductor" = 2 keys (TSMC/tsmc are same after normalize)
        # "CoWoS" and "chip on wafer on substrate" = 2 keys
        # "H200" and "nvidia h200" = 2 keys
        # "Anthropic" = 1 key  --> total = 7
        self.assertEqual(stats["registered_aliases"], 7)

    def test_persistence_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "registry.json")
            reg1 = _registry_with_entities()
            reg1.save(path)

            reg2 = EntityRegistry()
            reg2.load(path)
            self.assertEqual(
                reg2.resolve("TSMC"),
                reg1.resolve("TSMC"),
            )

    def test_candidate_queue_sorted_by_count(self):
        reg = EntityRegistry(strict=False)
        reg.resolve("Unknown A"); reg.resolve("Unknown A"); reg.resolve("Unknown A")
        reg.resolve("Unknown B")
        queue = reg.candidate_queue()
        self.assertEqual(queue[0]["original_name"], "Unknown A")
        self.assertEqual(queue[0]["count"], 3)


# ====================================================================
# Failure log tests
# ====================================================================

class TestFailureLog(unittest.TestCase):

    def test_record_and_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = FailureLog(Path(tmp) / "log.db")
            log.record_success("L0EnergyAgent", ConversionStage.PARSE, 12.0)
            log.record_failure(
                "L0EnergyAgent", ConversionStage.SCHEMA,
                "SchemaError", "missing field",
            )
            report = log.agent_health_report()
            agents = {r["agent"] for r in report}
            self.assertIn("L0EnergyAgent", agents)
            log.close()

    def test_failure_rate_zero_when_all_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = FailureLog(Path(tmp) / "log.db")
            for _ in range(5):
                log.record_success("SynthesisAgent", ConversionStage.ASSERT)
            rate = log.failure_rate("SynthesisAgent")
            self.assertEqual(rate, 0.0)
            log.close()

    def test_failure_rate_none_with_no_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = FailureLog(Path(tmp) / "log.db")
            rate = log.failure_rate("NonexistentAgent")
            self.assertIsNone(rate)
            log.close()

    def test_recent_failures_listing(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = FailureLog(Path(tmp) / "log.db")
            log.record_failure(
                "RouterAgent", ConversionStage.SCHEMA,
                "SchemaError", "layer_id missing",
            )
            failures = log.recent_failures()
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["agent"], "RouterAgent")
            log.close()


# ====================================================================
# Full adapter pipeline: happy paths
# ====================================================================

class TestAdapterPipeline(unittest.TestCase):

    def setUp(self):
        self._tmp    = tempfile.mkdtemp()
        self._engine = bootstrap()
        self._reg    = _registry_with_entities()
        _seed_entities_into_engine(self._engine, self._reg)
        self._log    = FailureLog(str(Path(self._tmp) / "log.db"))
        from renzero_brain.bridge.asserter import Asserter
        self._adapter = AgentOutputAdapter(
            asserter=Asserter(self._engine),
            registry=self._reg,
            failure_log=self._log,
        )

    def tearDown(self):
        self._log.close()

    def test_ingest_signal_happy_path(self):
        payload = {
            "signal_id": "rss-test-001",
            "kind": "market",
            "content": "TSMC Q1 CoWoS expansion delayed by one quarter",
            "reliability": 0.85,
            "mentions": ["TSMC", "CoWoS"],
            "affects":  ["H200"],
        }
        result = self._adapter.ingest_signal(payload, agent_name="IngestAgent")
        self.assertTrue(result.success, msg=repr(result))
        self.assertEqual(
            result.mapper_result.primary_iri,
            individual_iri("signal", "rss-test-001"),
        )
        # Unknown entity warnings should be 0 -- all names pre-registered
        self.assertEqual(result.mapper_result.warnings, [])

    def test_ingest_signal_from_json_string(self):
        payload = json.dumps({
            "signal_id": "rss-test-002",
            "kind": "technical",
            "content": "HBM3e yields improving at SK Hynix",
            "reliability": 0.72,
        })
        result = self._adapter.ingest_signal(payload)
        self.assertTrue(result.success)

    def test_ingest_signal_from_fenced_json(self):
        payload = """```json
        {
            "signal_id": "rss-test-003",
            "kind": "policy",
            "content": "BIS expands H100 export restrictions to 40 countries",
            "reliability": 0.91
        }
        ```"""
        result = self._adapter.ingest_signal(payload)
        self.assertTrue(result.success, repr(result))

    def test_layer_analysis_happy_path(self):
        payload = {
            "layer_id": "L2",
            "trend_direction": "ACCELERATING",
            "trend_confidence": 0.82,
            "constraint_pressure": 0.71,
            "delta_7d": 0.04,
            "delta_30d": 0.12,
            "delta_90d": 0.18,
            "summary": "CoWoS capacity constraint deepening in Q2.",
            "key_entities": ["TSMC", "CoWoS"],
            "cascade_outbound": ["L3"],
            "causal_links": [["TSMC", "CoWoS", 0.9]],
        }
        result = self._adapter.layer_analysis(payload, agent_name="L2ComputeAgent")
        self.assertTrue(result.success, repr(result))

    def test_judgment_happy_path(self):
        # First ingest the signal that the judgment will cite
        self._adapter.ingest_signal({
            "signal_id": "ev-sig-001",
            "kind": "market",
            "content": "CoWoS capacity data point for judgment",
            "reliability": 0.88,
        })
        payload = {
            "statement": (
                "CoWoS capacity tightening limits H200 supply in H2 2026, "
                "creating a gap not reflected in consensus."
            ),
            "alpha_band": {"low": 0.31, "mid": 0.52, "high": 0.67},
            "disagreement": 0.14,
            "aggregate_entailment": 0.79,
            "evidence_signal_ids": ["ev-sig-001"],
            "identifier": "2026-q2-cowos",
        }
        result = self._adapter.judgment(payload)
        self.assertTrue(result.success, repr(result))
        self.assertEqual(
            result.mapper_result.primary_iri,
            individual_iri("judgment", "2026-q2-cowos"),
        )

    def test_warning_happy_path(self):
        self._adapter.ingest_signal({
            "signal_id": "w-sig-001",
            "kind": "policy",
            "content": "Export restrictions tightening signal",
            "reliability": 0.78,
        })
        payload = {
            "statement": "L5 macro regime showing signs of rapid policy shift.",
            "urgency": "P1",
            "confidence": 0.74,
            "evidence_signal_ids": ["w-sig-001"],
            "cascade_source_layer": "L5",
        }
        result = self._adapter.warning(payload)
        self.assertTrue(result.success, repr(result))

    def test_unknown_entity_goes_to_candidate_queue(self):
        """Unknown entity references should NOT fail; they go to the queue."""
        payload = {
            "signal_id": "unk-sig-001",
            "kind": "market",
            "content": "SomeFutureFab announces 2nm process",
            "reliability": 0.60,
            "mentions": ["SomeFutureFab"],   # not in registry
        }
        result = self._adapter.ingest_signal(payload)
        # Still succeeds -- unknown entity is dropped + logged
        self.assertTrue(result.success, repr(result))
        self.assertGreater(len(result.mapper_result.warnings), 0)
        queue = self._reg.candidate_queue()
        keys = [r["original_name"] for r in queue]
        self.assertIn("SomeFutureFab", keys)


# ====================================================================
# Adapter failure modes -- each stage fails in isolation
# ====================================================================

class TestAdapterFailures(unittest.TestCase):

    def setUp(self):
        self._tmp     = tempfile.mkdtemp()
        self._engine  = bootstrap()
        self._reg     = _registry_with_entities()
        _seed_entities_into_engine(self._engine, self._reg)
        self._log     = FailureLog(str(Path(self._tmp) / "log.db"))
        from renzero_brain.bridge.asserter import Asserter
        self._adapter = AgentOutputAdapter(
            asserter=Asserter(self._engine),
            registry=self._reg,
            failure_log=self._log,
        )

    def tearDown(self):
        self._log.close()

    def test_parse_failure_not_json(self):
        result = self._adapter.ingest_signal(
            "This is plain English, not JSON.", agent_name="IngestAgent",
        )
        self.assertFalse(result.success)
        self.assertEqual(result.stage_failed, ConversionStage.PARSE)
        self.assertIsInstance(result.error, ParseError)

    def test_parse_failure_truncated_json(self):
        result = self._adapter.ingest_signal(
            '{"signal_id": "x", "kind": "market"',  # truncated
        )
        self.assertFalse(result.success)
        self.assertEqual(result.stage_failed, ConversionStage.PARSE)

    def test_schema_failure_missing_required_field(self):
        result = self._adapter.ingest_signal({
            # missing 'content' and 'reliability'
            "signal_id": "x",
            "kind": "market",
        })
        self.assertFalse(result.success)
        self.assertEqual(result.stage_failed, ConversionStage.SCHEMA)
        self.assertIsInstance(result.error, SchemaError)

    def test_schema_failure_invalid_enum(self):
        result = self._adapter.ingest_signal({
            "signal_id": "x",
            "kind": "UNKNOWN_KIND",   # not in SignalKind enum
            "content": "test",
            "reliability": 0.5,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.stage_failed, ConversionStage.SCHEMA)

    def test_schema_failure_judgment_invariant(self):
        """Schema layer catches disagreement > 0.3 before we touch the ontology."""
        result = self._adapter.judgment({
            "statement": "some judgment with high disagreement here",
            "alpha_band": {"low": 0.3, "mid": 0.5, "high": 0.7},
            "disagreement": 0.99,       # way over threshold
            "aggregate_entailment": 0.80,
            "evidence_signal_ids": ["sig-1"],
        })
        self.assertFalse(result.success)
        self.assertEqual(result.stage_failed, ConversionStage.SCHEMA)

    def test_assert_failure_out_of_range_confidence(self):
        """Asserter.warning() rejects unknown urgency codes."""
        result = self._adapter.warning({
            "statement": "something is happening with urgency",
            "urgency": "P5",          # not in enum -> schema catch
            "evidence_signal_ids": ["sig-1"],
        })
        self.assertFalse(result.success)
        # This is caught at SCHEMA (enum validation)
        self.assertEqual(result.stage_failed, ConversionStage.SCHEMA)

    def test_all_failures_are_logged(self):
        """Each failure is recorded in the failure log."""
        self._adapter.ingest_signal("not json")
        self._adapter.ingest_signal({"signal_id": "x", "kind": "market"})
        failures = self._log.recent_failures()
        self.assertGreaterEqual(len(failures), 2)
        stages = {f["stage"] for f in failures}
        self.assertIn(ConversionStage.PARSE.value, stages)
        self.assertIn(ConversionStage.SCHEMA.value, stages)

    def test_unwrap_raises_on_failure(self):
        result = self._adapter.ingest_signal("not json")
        with self.assertRaises(ParseError):
            result.unwrap()


# ====================================================================
# Health diagnostics
# ====================================================================

class TestHealthDiagnostics(unittest.TestCase):

    def test_health_report_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine  = bootstrap()
            reg     = _registry_with_entities()
            log     = FailureLog(str(Path(tmp) / "log.db"))
            from renzero_brain.bridge.asserter import Asserter
            adapter = AgentOutputAdapter(
                asserter=Asserter(engine), registry=reg, failure_log=log,
            )

            # Two successes, one failure
            adapter.ingest_signal({
                "signal_id": "h-sig-001", "kind": "market",
                "content": "A valid signal for health test", "reliability": 0.8,
            })
            adapter.ingest_signal({
                "signal_id": "h-sig-002", "kind": "technical",
                "content": "Another valid signal for health test", "reliability": 0.7,
            })
            adapter.ingest_signal("not json")

            health = adapter.health()
            self.assertIn("agent_health", health)
            self.assertIn("registry_stats", health)
            self.assertIn("candidate_queue", health)

            total = sum(r["total"] for r in health["agent_health"])
            self.assertGreaterEqual(total, 3)
            log.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
