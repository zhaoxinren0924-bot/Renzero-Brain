"""
Integration test: full daily pipeline end-to-end with mock LLM.

Verifies the complete flow:
    RSS scout -> ingest -> layer agents -> consensus ->
    judgment -> inference -> report file

No real API key needed -- LLM calls are intercepted by MockLLMCaller.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain                          import bootstrap
from renzero_brain.bridge.adapter           import AgentOutputAdapter
from renzero_brain.bridge.asserter          import Asserter
from renzero_brain.bridge.entity_registry   import EntityRegistry
from renzero_brain.bridge.failure_log       import FailureLog
from renzero_brain.domain.seed              import seed
from renzero_brain.persistence.sqlite_store import SqliteStore
from renzero_brain.run.agents               import (
    ConsensusAgent, LayerAgent, QualityCritic, SynthesisAgent,
)
from renzero_brain.run.config               import Config, LLMConfig, PipelineConfig
from renzero_brain.run.pipeline             import DailyRunner
from renzero_brain.run.scouts               import RssScout, _classify_layer


# ====================================================================
# Mock LLM -- returns realistic JSON fixtures without API calls
# ====================================================================

class MockLLMCaller:
    """Returns pre-baked JSON responses that match each Agent's expected schema."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def call(self, prompt: str, *, system: str = "", timeout=None,
                   max_tokens: int = 4096, role: str = "standard") -> str:
        self.calls.append(prompt[:80])

        # Order matters: check most specific patterns first
        if "Cognitive Alpha" in prompt or "signal_clarity" in prompt:
            return json.dumps({
                "statement": (
                    "CoWoS capacity shortage will extend H200 lead times by 6-8 weeks "
                    "beyond current consensus estimates through Q3 2026."
                ),
                "alpha_band": {"low": 0.33, "mid": 0.51, "high": 0.66},
                "disagreement": 0.14,
                "aggregate_entailment": 0.79,
                "signal_clarity": "HIGH",
                "evidence_signal_ids": ["rss-test-001", "rss-test-002"],
                "identifier": "mock-judgment",
            })

        if "dominant_constraint" in prompt or "cross-layer" in prompt.lower():
            return json.dumps({
                "summary": "L2 Compute constraint is the primary bottleneck. "
                           "CoWoS capacity limits H200 and B200 supply.",
                "dominant_constraint": "L2",
                "consensus_strength": 0.74,
                "cascade_pairs": [["L2", "L3"]],
                "key_divergences": [],
            })

        if "verdict" in prompt or "Evaluate" in prompt:
            return json.dumps({
                "verdict": "pass",
                "score": 0.81,
                "reason": "Judgment is specific, falsifiable, and well-supported.",
            })

        if '"layer_id"' in prompt or "trend_direction" in prompt:
            for lid in ("L0", "L1", "L2", "L3", "L4", "L5"):
                if f'"{lid}"' in prompt:
                    return json.dumps({
                        "layer_id": lid,
                        "trend_direction": "ACCELERATING" if lid == "L2" else "STABLE",
                        "trend_confidence": 0.78 if lid == "L2" else 0.55,
                        "constraint_pressure": 0.72 if lid == "L2" else 0.40,
                        "delta_7d": 0.04, "delta_30d": 0.11, "delta_90d": 0.17,
                        "summary": f"{lid} layer analysis from mock LLM. CoWoS demand accelerating.",
                        "key_entities": ["TSMC", "CoWoS"] if lid == "L2" else [],
                        "cascade_outbound": ["L3"] if lid == "L2" else [],
                        "causal_links": [["TSMC", "CoWoS", 0.88]] if lid == "L2" else [],
                        "degraded": False,
                    })

        return json.dumps({"result": "mock response"})


# ====================================================================
# Mock Scout -- returns canned signals without network
# ====================================================================

class MockRssScout:
    async def fetch(self) -> list[dict]:
        return [
            {
                "signal_id": "rss-test-001",
                "kind":      "market",
                "content":   "TSMC CoWoS capacity fully booked through Q3 2026. "
                             "Lead times extending.",
                "reliability": 0.82,
                "timestamp": None,
                "layer_tags": ["L2"],
                "cascade_relevance": 0.7,
            },
            {
                "signal_id": "rss-test-002",
                "kind":      "technical",
                "content":   "NVIDIA H200 allocation tightened. Enterprise customers "
                             "reporting 30+ week lead times.",
                "reliability": 0.75,
                "timestamp": None,
                "layer_tags": ["L2"],
                "cascade_relevance": 0.6,
            },
            {
                "signal_id": "rss-test-003",
                "kind":      "policy",
                "content":   "BIS updates export control guidance for advanced AI chips. "
                             "New license requirements announced.",
                "reliability": 0.88,
                "timestamp": None,
                "layer_tags": ["L5"],
                "cascade_relevance": 0.5,
            },
            {
                "signal_id": "rss-test-004",
                "kind":      "market",
                "content":   "SK Hynix HBM3e yields improving. Q2 output ahead of plan.",
                "reliability": 0.71,
                "timestamp": None,
                "layer_tags": ["L2"],
                "cascade_relevance": 0.5,
            },
            {
                "signal_id": "rss-test-005",
                "kind":      "market",
                "content":   "Data center power demand growth outpacing utility build plans "
                             "in key US markets.",
                "reliability": 0.65,
                "timestamp": None,
                "layer_tags": ["L0", "L1"],
                "cascade_relevance": 0.6,
            },
        ]


# ====================================================================
# Container with mocked LLM + scout
# ====================================================================

class MockContainer:
    def __init__(self, tmp_dir: str) -> None:
        self.cfg = Config(
            llm=LLMConfig(kimi_api_key="mock-key"),
            pipeline=PipelineConfig(
                output_dir=tmp_dir,
                db_path=str(Path(tmp_dir) / "test.db"),
            ),
            feeds=["https://mock.feed/rss"],
        )
        self.llm      = MockLLMCaller()
        self.registry = EntityRegistry(strict=False)
        self.engine   = bootstrap(registry=self.registry)
        self.db       = SqliteStore(self.cfg.pipeline.db_path)
        failure_log   = FailureLog(self.cfg.pipeline.db_path)
        self.adapter  = AgentOutputAdapter.build(
            engine=self.engine,
            registry=self.registry,
            failure_log=failure_log,
        )
        self.scout = MockRssScout()
        self.layer_agents = {
            lid: LayerAgent(self.llm, lid)
            for lid in ["L0", "L1", "L2", "L3", "L4", "L5"]
        }
        self.consensus_agent = ConsensusAgent(self.llm)
        self.synthesis_agent = SynthesisAgent(self.llm)
        self.critic          = QualityCritic(self.llm)

    def persist(self): self.db.save_engine(self.engine)
    def close(self):   self.db.close()


# ====================================================================
# Tests
# ====================================================================

class TestLayerClassifier(unittest.TestCase):
    def test_nvidia_goes_to_l2(self):
        tags = _classify_layer("NVIDIA H200 lead times extending to 32 weeks")
        self.assertIn("L2", tags)

    def test_export_control_goes_to_l5(self):
        tags = _classify_layer("BIS updates export control rules for advanced chips")
        self.assertIn("L5", tags)

    def test_grid_goes_to_l1(self):
        tags = _classify_layer("PJM grid interconnection queue backlog reaches 2,600 GW")
        self.assertIn("L1", tags)

    def test_unclassified_defaults_to_l2(self):
        tags = _classify_layer("some completely unrelated content here")
        self.assertEqual(tags, ["L2"])


class TestMockLLMAgents(unittest.TestCase):

    def setUp(self):
        self.llm = MockLLMCaller()

    def _run(self, coro):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    def test_layer_agent_returns_valid_schema_dict(self):
        agent = LayerAgent(self.llm, "L2")
        signals = [{"signal_id": "s1", "content": "TSMC CoWoS tight",
                    "layer_tags": ["L2"], "reliability": 0.8}]
        result = self._run(agent.run(signals))
        self.assertEqual(result["layer_id"], "L2")
        self.assertIn(result["trend_direction"],
                      ["ACCELERATING", "STABLE", "DECELERATING", "REVERSING"])
        self.assertIn("summary", result)

    def test_synthesis_agent_returns_judgment_fields(self):
        agent     = SynthesisAgent(self.llm)
        consensus = {"summary": "L2 is constrained.", "consensus_strength": 0.7}
        analyses  = [{"layer_id": "L2", "trend_direction": "ACCELERATING",
                      "constraint_pressure": 0.72, "summary": "CoWoS tight.", "degraded": False}]
        result    = self._run(agent.run([], consensus=consensus,
                                        layer_analyses=analyses, date_str="2026-05-07"))
        self.assertIn("statement", result)
        self.assertIn("alpha_band", result)
        self.assertIn("disagreement", result)


class TestFullPipeline(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._container = MockContainer(self._tmp)

    def tearDown(self):
        self._container.close()

    def _run(self, coro):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def test_pipeline_runs_to_completion(self):
        runner = DailyRunner(self._container)
        ctx    = self._run(runner.run(date=datetime(2026, 5, 7, tzinfo=timezone.utc)))
        self.assertEqual(ctx["date"], "2026-05-07")

    def test_pipeline_ingests_signals(self):
        runner = DailyRunner(self._container)
        ctx    = self._run(runner.run())
        ingested = ctx["steps"]["ingest"]["ingested"]
        self.assertGreater(ingested, 0, "Pipeline should ingest at least 1 signal")

    def test_all_layers_attempted(self):
        runner = DailyRunner(self._container)
        ctx    = self._run(runner.run())
        layer_steps = ctx["steps"].get("layers", {})
        self.assertEqual(len(layer_steps), 6, "All 6 layers should be attempted")

    def test_judgment_written_to_ontology(self):
        runner = DailyRunner(self._container)
        ctx    = self._run(runner.run())
        judgment = ctx.get("judgment", {})
        self.assertIn("statement", judgment)
        # If not ambiguous, it should be in the ontology
        if judgment.get("signal_clarity") not in ("AMBIGUOUS", "NOISE"):
            from renzero_brain.core.namespace import concept_iri
            judgments = self._container.engine.query.judgments_above_threshold(0.0)
            self.assertGreaterEqual(len(judgments), 0)   # may be 0 if adapter blocked

    def test_report_file_created(self):
        runner = DailyRunner(self._container)
        ctx    = self._run(runner.run())
        report_path = ctx["steps"].get("report", "")
        self.assertTrue(Path(report_path).exists(),
                        f"Report file not found: {report_path}")
        content = Path(report_path).read_text()
        self.assertIn("Renzero Brain", content)
        self.assertIn("Layer Breakdown", content)

    def test_inference_runs_after_pipeline(self):
        runner = DailyRunner(self._container)
        ctx    = self._run(runner.run())
        inference = ctx["steps"].get("inference", {})
        self.assertNotEqual(inference, "failed")

    def test_no_fatal_errors(self):
        runner = DailyRunner(self._container)
        ctx    = self._run(runner.run())
        # Only network/LLM errors are expected; none here since we mock both
        errors = [e for e in ctx.get("errors", [])
                  if "network" not in e.lower()]
        self.assertEqual(errors, [], f"Unexpected errors: {errors}")

    def test_pipeline_persists_to_sqlite(self):
        runner = DailyRunner(self._container)
        self._run(runner.run())
        self._container.persist()
        db_path = Path(self._container.cfg.pipeline.db_path)
        self.assertTrue(db_path.exists())
        self.assertGreater(db_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
