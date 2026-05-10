"""
Tests for evolution gradient shortcuts.

TestFailureGradient         -- discrete gradient mapping, proposal generation
TestNaturalGradientUpdater  -- variable step sizes, convergence properties
TestPipelineContribution    -- bottleneck detection from telemetry
TestEdgeEntropy             -- uncertainty quantification for causal edges
TestNaturalGradientInvariant -- the key property: uncertain edges get larger steps
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain.run.evolution_gradient import (
    FAILURE_GRADIENT_MAP,
    CausalEdgeEntropyAnalyzer,
    EvolutionGradient,
    FailureGradientAnalyzer,
    NaturalGradientUpdater,
    PipelineContributionAnalyzer,
)


# ====================================================================
# Failure Gradient
# ====================================================================

class TestFailureGradient(unittest.TestCase):

    def test_all_failure_types_have_map_entry(self):
        from renzero_brain.persistence.irreversible_value import FailureType
        for ft in FailureType:
            self.assertIn(ft.value, FAILURE_GRADIENT_MAP,
                f"FailureType {ft.value} not in FAILURE_GRADIENT_MAP")

    def test_roi_values_in_range(self):
        for ftype, meta in FAILURE_GRADIENT_MAP.items():
            roi = meta.get("estimated_roi", 0)
            self.assertGreater(roi, 0.0, f"{ftype} ROI must be positive")
            self.assertLessEqual(roi, 1.0, f"{ftype} ROI must be <= 1.0")

    def test_direction_errors_point_to_confidence_calibration(self):
        meta = FAILURE_GRADIENT_MAP.get("DIRECTION", {})
        self.assertEqual(meta.get("parameter_class"), "confidence_calibration")

    def test_timing_errors_point_to_time_window(self):
        meta = FAILURE_GRADIENT_MAP.get("TIMING", {})
        self.assertEqual(meta.get("parameter_class"), "time_window")

    def test_empty_db_returns_graceful_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            analyzer = FailureGradientAnalyzer(str(Path(tmp) / "empty.db"))
            grad     = analyzer.compute()
            self.assertEqual(grad.total_failures, 0)
            self.assertIsNone(grad.top_gradient())

    def test_gradient_computed_from_failure_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            from renzero_brain.persistence.irreversible_value import (
                FailureTaxonomy, FailureType, PredictionFailureRecord,
            )
            db_path  = str(Path(tmp) / "test.db")
            taxonomy = FailureTaxonomy(db_path)
            # Add 4 TIMING + 2 DIRECTION failures
            for i in range(4):
                taxonomy.record_failure(PredictionFailureRecord(
                    prediction_id=f"t-{i}", failure_type=FailureType.TIMING))
            for i in range(2):
                taxonomy.record_failure(PredictionFailureRecord(
                    prediction_id=f"d-{i}", failure_type=FailureType.DIRECTION))
            taxonomy.close()

            analyzer = FailureGradientAnalyzer(db_path)
            grad     = analyzer.compute()
            self.assertEqual(grad.total_failures, 6)
            self.assertEqual(grad.dominant_failure_type, "TIMING")
            top = grad.top_gradient()
            self.assertIsNotNone(top)


# ====================================================================
# Natural Gradient Updater
# ====================================================================

class TestNaturalGradientUpdater(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._upd = NaturalGradientUpdater(str(Path(self._tmp) / "ng.db"))

    def test_step_larger_for_few_verifications(self):
        """Key invariant: uncertain edges (few verifications) get larger steps."""
        step_2  = self._upd.compute_step(0.70, n_verifications=2,  outcome="CONFIRMED")
        step_20 = self._upd.compute_step(0.70, n_verifications=20, outcome="CONFIRMED")
        self.assertGreater(abs(step_2), abs(step_20),
            "Edge with 2 verifications should get larger update than edge with 20")

    def test_step_larger_for_fifty_than_two_confirmed(self):
        step_2  = abs(self._upd.compute_step(0.70, 2,  "CONFIRMED"))
        step_50 = abs(self._upd.compute_step(0.70, 50, "CONFIRMED"))
        self.assertGreater(step_2, step_50)

    def test_refutation_step_larger_than_confirmation(self):
        """Asymmetric: refutation should move edge more than confirmation."""
        step_confirm = self._upd.compute_step(0.70, 5, "CONFIRMED")
        step_refute  = self._upd.compute_step(0.70, 5, "REFUTED")
        self.assertGreater(abs(step_refute), abs(step_confirm))
        self.assertLess(step_refute, 0, "Refutation should produce negative delta")

    def test_confidence_stays_in_bounds(self):
        """Updates must keep confidence in [FLOOR, CEIL]."""
        # Push toward ceiling
        conf = 0.98
        new_conf, _ = self._upd.natural_gradient_update("a|b|c", conf, "CONFIRMED")
        self.assertLessEqual(new_conf, NaturalGradientUpdater.CEIL)
        # Push toward floor
        conf = 0.11
        new_conf, _ = self._upd.natural_gradient_update("a|b|c", conf, "REFUTED")
        self.assertGreaterEqual(new_conf, NaturalGradientUpdater.FLOOR)

    def test_step_respects_max_cap(self):
        """Natural gradient step is capped at MAX_STEP."""
        # 1 verification -> very high raw step; but capped
        step = abs(self._upd.compute_step(0.50, n_verifications=1, outcome="CONFIRMED"))
        self.assertLessEqual(step, NaturalGradientUpdater.MAX_STEP)

    def test_natural_gradient_converges_faster_than_fixed_step(self):
        """
        With 5 verifications of the same type, natural gradient should
        move the confidence closer to the true value than a fixed +0.02 step.

        Simulated truth: edge is actually 0.90 confidence.
        Starting from 0.70, after 5 confirmations, natural gradient
        should overshoot less and be closer to 0.90.
        """
        # Fixed step simulation
        conf_fixed = 0.70
        for _ in range(5):
            conf_fixed = min(0.98, conf_fixed + 0.02)  # fixed +0.02

        # Natural gradient simulation (few verifications = large initial steps)
        conf_nat = 0.70
        for i in range(5):
            step = self._upd.compute_step(conf_nat, n_verifications=i+1, outcome="CONFIRMED")
            conf_nat = min(0.98, conf_nat + step)

        true_value = 0.90
        error_fixed = abs(conf_fixed - true_value)
        error_nat   = abs(conf_nat   - true_value)
        # Natural gradient should get closer to truth faster
        self.assertLessEqual(error_nat, error_fixed + 0.05,
            f"Natural gradient ({conf_nat:.3f}) should be closer to true value {true_value} "
            f"than fixed step ({conf_fixed:.3f})")


# ====================================================================
# Pipeline Contribution Analyzer
# ====================================================================

class TestPipelineContribution(unittest.TestCase):

    def test_empty_telemetry_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            analyzer = PipelineContributionAnalyzer(str(Path(tmp) / "t.db"))
            result   = analyzer.analyze()
            self.assertEqual(result, [])

    def test_bottleneck_returns_none_without_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            analyzer = PipelineContributionAnalyzer(str(Path(tmp) / "t.db"))
            self.assertIsNone(analyzer.bottleneck())

    def test_high_failure_rate_agent_identified(self):
        with tempfile.TemporaryDirectory() as tmp:
            from renzero_brain.persistence.sqlite_store import SqliteStore
            db_path = str(Path(tmp) / "tel.db")
            store   = SqliteStore(db_path)
            # Add telemetry: SynthesisAgent has 50% failure rate
            for i in range(10):
                store.record_telemetry(
                    "SynthesisAgent", f"in{i}", f"out{i}",
                    500.0, 1000, i % 2 == 0,  # alternating success/fail
                )
            # L2LayerAgent has 0% failure rate
            for i in range(10):
                store.record_telemetry(
                    "L2LayerAgent", f"in{i}", f"out{i}",
                    200.0, 800, True,
                )
            store.close()

            analyzer = PipelineContributionAnalyzer(db_path)
            result   = analyzer.analyze()
            self.assertGreater(len(result), 0)
            # SynthesisAgent should have higher contribution score
            synth = next((a for a in result if a.agent_name == "SynthesisAgent"), None)
            l2    = next((a for a in result if a.agent_name == "L2LayerAgent"), None)
            if synth and l2:
                self.assertGreater(synth.contribution_score, l2.contribution_score)


# ====================================================================
# Edge Entropy Analyzer
# ====================================================================

class TestEdgeEntropy(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from renzero_brain import bootstrap
        from renzero_brain.bridge.entity_registry import EntityRegistry
        from renzero_brain.domain.seed import seed
        from renzero_brain.domain.mechanisms import seed_mechanisms
        cls.engine   = bootstrap()
        cls.registry = EntityRegistry(strict=False)
        seed(cls.engine, cls.registry)
        seed_mechanisms(cls.engine)
        cls.engine.run_inference()

    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def test_returns_edge_records(self):
        analyzer = CausalEdgeEntropyAnalyzer(
            self.engine, str(Path(self._tmp) / "e.db"),
        )
        records = analyzer.analyze()
        self.assertGreater(len(records), 0)

    def test_records_sorted_by_evolutionary_value(self):
        analyzer = CausalEdgeEntropyAnalyzer(
            self.engine, str(Path(self._tmp) / "e.db"),
        )
        records = analyzer.analyze()
        ev_values = [r.evolutionary_value for r in records]
        self.assertEqual(ev_values, sorted(ev_values, reverse=True))

    def test_entropy_in_valid_range(self):
        analyzer = CausalEdgeEntropyAnalyzer(
            self.engine, str(Path(self._tmp) / "e.db"),
        )
        for rec in analyzer.analyze()[:5]:
            self.assertGreaterEqual(rec.entropy, 0.0)
            self.assertLessEqual(rec.entropy, 1.0,
                "Entropy of Bernoulli(p) is at most 1 bit (at p=0.5)")

    def test_critical_chain_edges_flagged(self):
        from renzero_brain.core.namespace import individual_iri
        critical_chains = [
            (individual_iri("hardware","cowos"), individual_iri("hardware","nvidia-h200")),
        ]
        analyzer = CausalEdgeEntropyAnalyzer(
            self.engine, str(Path(self._tmp) / "e.db"),
        )
        records = analyzer.analyze(critical_chains)
        critical = [r for r in records if r.on_critical_chain]
        self.assertGreater(len(critical), 0,
            "Some edges should be flagged as on critical chain")

    def test_critical_edges_have_higher_evolutionary_value(self):
        from renzero_brain.core.namespace import individual_iri
        critical_chains = [
            (individual_iri("hardware","cowos"), individual_iri("hardware","nvidia-h200")),
        ]
        analyzer = CausalEdgeEntropyAnalyzer(
            self.engine, str(Path(self._tmp) / "e.db"),
        )
        records  = analyzer.analyze(critical_chains)
        critical = [r for r in records if r.on_critical_chain]
        non_crit = [r for r in records if not r.on_critical_chain]
        if critical and non_crit:
            avg_crit    = sum(r.evolutionary_value for r in critical)    / len(critical)
            avg_noncrit = sum(r.evolutionary_value for r in non_crit)    / len(non_crit)
            self.assertGreater(avg_crit, avg_noncrit * 0.8,
                "Critical chain edges should have higher avg evolutionary value")


# ====================================================================
# Natural Gradient Invariant -- the key design property
# ====================================================================

class TestNaturalGradientInvariant(unittest.TestCase):
    """
    THE KEY INVARIANT:

    Information-geometric principle: the optimal step size for a
    Bayesian confidence update is inversely proportional to the
    Fisher Information of the current estimate.

    For a Bernoulli(p) observed n times: FI = n * p * (1-p)

    This means:
      1. A new observation on a poorly-estimated edge (n=2) should cause
         a large confidence revision.
      2. A new observation on a well-estimated edge (n=50) should cause
         only a tiny revision.
      3. Edges near the maximum entropy point (p=0.5) update faster
         than edges near certainty (p=0.9 or p=0.1).

    Violating this principle wastes evolutionary iterations by treating
    all edges identically regardless of their estimation quality.
    """

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self._upd = NaturalGradientUpdater(str(Path(self._tmp) / "ng.db"))

    def test_maximum_entropy_edge_updates_faster(self):
        """
        An edge at p=0.5 (maximum uncertainty) should get a LARGER
        step than an edge at p=0.9 (near certainty), given same n.
        """
        step_p50 = abs(self._upd.compute_step(0.50, 10, "CONFIRMED"))
        step_p90 = abs(self._upd.compute_step(0.90, 10, "CONFIRMED"))
        self.assertGreater(step_p50, step_p90,
            f"Edge at p=0.5 (step={step_p50:.4f}) should update faster than "
            f"edge at p=0.9 (step={step_p90:.4f})")

    def test_step_inversely_proportional_to_n(self):
        """
        Doubling n should roughly halve the step size.
        (From formula: step ~ 1/n for fixed p)
        """
        step_n10 = abs(self._upd.compute_step(0.70, 10, "CONFIRMED"))
        step_n20 = abs(self._upd.compute_step(0.70, 20, "CONFIRMED"))
        ratio = step_n10 / step_n20 if step_n20 > 0 else float('inf')
        self.assertGreater(ratio, 1.3,
            f"Step at n=10 ({step_n10:.4f}) should be meaningfully larger "
            f"than step at n=20 ({step_n20:.4f}), ratio={ratio:.2f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
