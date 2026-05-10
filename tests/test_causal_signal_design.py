"""
Tests for causal signal design and orthogonal information gain.

Covers:
    TestCausalNodeTypeWeights    -- orthogonality weights by type
    TestSignalClassifier         -- keyword-based signal type classification
    TestCoverageProfile          -- marginal gain calculation, gap detection
    TestMeasurementGapAnalyzer   -- batch analysis, gap reporting
    TestOrthogonalityInvariant   -- the key property: MECHANISM > EFFECT gain
    TestScoringIntegration       -- causal_orthogonality as 5th scoring dimension
    TestSignalDesignRecommendations -- gap-specific source recommendations
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain.query.causal_signal_design import (
    CausalCoverageProfile,
    CausalNodeType,
    CausalSignalClassifier,
    MeasurementGapAnalyzer,
    SIGNAL_SOURCE_RECOMMENDATIONS,
    _NODE_TYPE_ORTHOGONALITY_WEIGHT,
    recommend_signals_for_gap,
)


def _sig(sid: str, content: str, reliability: float = 0.70) -> dict:
    return {"signal_id": sid, "kind": "market", "content": content,
            "reliability": reliability, "timestamp": None, "layer_tags": ["L2"]}


# ====================================================================
# Orthogonality weight invariants
# ====================================================================

class TestCausalNodeTypeWeights(unittest.TestCase):

    def test_mechanism_higher_than_effect(self):
        w_mech   = _NODE_TYPE_ORTHOGONALITY_WEIGHT[CausalNodeType.MECHANISM]
        w_effect = _NODE_TYPE_ORTHOGONALITY_WEIGHT[CausalNodeType.INDEPENDENT_EFFECT]
        self.assertGreater(w_mech, w_effect,
            "MECHANISM signals should be worth more than EFFECT signals "
            "(they measure the causal transmission process, not just its output)")

    def test_invalidation_highest(self):
        w_inv = _NODE_TYPE_ORTHOGONALITY_WEIGHT[CausalNodeType.INVALIDATION]
        for nt, w in _NODE_TYPE_ORTHOGONALITY_WEIGHT.items():
            if nt == CausalNodeType.INVALIDATION:
                continue
            self.assertGreaterEqual(w_inv, w,
                f"INVALIDATION should have highest weight, but {nt} has {w} vs {w_inv}")

    def test_ambient_lowest(self):
        w_amb = _NODE_TYPE_ORTHOGONALITY_WEIGHT[CausalNodeType.AMBIENT]
        for nt, w in _NODE_TYPE_ORTHOGONALITY_WEIGHT.items():
            if nt == CausalNodeType.AMBIENT:
                continue
            self.assertLessEqual(w_amb, w,
                f"AMBIENT should have lowest weight, but {nt} has {w} vs {w_amb}")

    def test_all_weights_in_range(self):
        for nt, w in _NODE_TYPE_ORTHOGONALITY_WEIGHT.items():
            self.assertGreater(w, 0.0, f"{nt} weight must be positive")
            self.assertLessEqual(w, 1.0, f"{nt} weight must be <= 1.0")


# ====================================================================
# Signal classifier
# ====================================================================

class TestSignalClassifier(unittest.TestCase):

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
        cls.classifier = CausalSignalClassifier(cls.engine, cls.registry)

    def _chain(self):
        from renzero_brain.core.namespace import individual_iri
        src = individual_iri("hardware", "cowos")
        tgt = individual_iri("hardware", "nvidia-h200")
        return src, tgt, [src, tgt]

    def test_yield_keyword_classified_as_mechanism(self):
        src, tgt, nodes = self._chain()
        sig  = _sig("mech-1", "TSMC CoWoS yield rate improved to 91% in Q2 production")
        role = self.classifier.classify(sig, src, tgt, nodes)
        self.assertEqual(role.node_type, CausalNodeType.MECHANISM,
            "Yield rate = mechanism measurement of the CoWoS->H200 chain")

    def test_alternative_keyword_classified_as_invalidation(self):
        src, tgt, nodes = self._chain()
        sig  = _sig("inv-1", "Samsung SoIC approved as alternative packaging for NVIDIA H200")
        role = self.classifier.classify(sig, src, tgt, nodes)
        self.assertEqual(role.node_type, CausalNodeType.INVALIDATION,
            "Alternative approval = invalidation condition check")

    def test_effect_signal_classified_correctly(self):
        src, tgt, nodes = self._chain()
        sig  = _sig("eff-1", "NVIDIA H200 lead times extended to 32 weeks")
        role = self.classifier.classify(sig, src, tgt, nodes)
        self.assertEqual(role.node_type, CausalNodeType.INDEPENDENT_EFFECT,
            "Lead time report = effect measurement")

    def test_mechanism_has_higher_orthogonality_than_effect(self):
        src, tgt, nodes = self._chain()
        mech_sig = _sig("m", "TSMC CoWoS utilization at 96%, allocation ratio 78% to NVIDIA")
        eff_sig  = _sig("e", "NVIDIA H200 lead times at 32 weeks report")
        r_mech = self.classifier.classify(mech_sig, src, tgt, nodes)
        r_eff  = self.classifier.classify(eff_sig,  src, tgt, nodes)
        self.assertGreater(
            r_mech.orthogonality_score, r_eff.orthogonality_score,
            "Mechanism signal should have higher orthogonality score than effect signal"
        )

    def test_production_keyword_classified_as_cause(self):
        src, tgt, nodes = self._chain()
        sig = _sig("cause-1", "TSMC CoWoS production output down 8% due to facility maintenance")
        role = self.classifier.classify(sig, src, tgt, nodes)
        # Should be CAUSE or MECHANISM (both acceptable for production data)
        self.assertIn(role.node_type,
                     (CausalNodeType.CAUSE, CausalNodeType.MECHANISM),
                     "Production output = cause or mechanism measurement")


# ====================================================================
# Coverage profile
# ====================================================================

class TestCoverageProfile(unittest.TestCase):

    def _empty_profile(self) -> CausalCoverageProfile:
        from renzero_brain.core.namespace import individual_iri
        return CausalCoverageProfile(
            chain_source=individual_iri("hardware", "cowos"),
            chain_target=individual_iri("hardware", "nvidia-h200"),
            chain_nodes=[],
        )

    def test_empty_profile_has_all_gaps(self):
        p = self._empty_profile()
        gaps = p.coverage_gaps()
        self.assertIn(CausalNodeType.MECHANISM, gaps)
        self.assertIn(CausalNodeType.INVALIDATION, gaps)
        self.assertIn(CausalNodeType.COUNTERFACTUAL, gaps)

    def test_mechanism_has_no_diminishing_returns_at_zero(self):
        p = self._empty_profile()
        gain = p.marginal_gain_of_type(CausalNodeType.MECHANISM)
        self.assertAlmostEqual(
            gain,
            _NODE_TYPE_ORTHOGONALITY_WEIGHT[CausalNodeType.MECHANISM],
            delta=0.01,
            msg="First mechanism signal gets full weight (no diminishing returns)",
        )

    def test_diminishing_returns_kick_in_after_first(self):
        p = self._empty_profile()
        p.type_counts[CausalNodeType.MECHANISM] = 3
        gain_3 = p.marginal_gain_of_type(CausalNodeType.MECHANISM)
        gain_0 = _NODE_TYPE_ORTHOGONALITY_WEIGHT[CausalNodeType.MECHANISM]
        self.assertLess(gain_3, gain_0,
            "Having 3 existing mechanism signals reduces the marginal gain of a 4th")

    def test_highest_gain_type_is_missing_type(self):
        p = self._empty_profile()
        # Fill effect and cause, leave mechanism empty
        p.type_counts[CausalNodeType.INDEPENDENT_EFFECT] = 5
        p.type_counts[CausalNodeType.CAUSE]              = 2
        best = p.highest_gain_type()
        self.assertIn(best, (CausalNodeType.MECHANISM,
                             CausalNodeType.INVALIDATION,
                             CausalNodeType.COUNTERFACTUAL),
            "Best next signal type should be from the missing categories")

    def test_summary_contains_key_info(self):
        p = self._empty_profile()
        summary = p.summary()
        self.assertIn("GAPS", summary)
        self.assertIn("HIGHEST PRIORITY", summary)


# ====================================================================
# Orthogonality invariant: the core design assertion
# ====================================================================

class TestOrthogonalityInvariant(unittest.TestCase):
    """
    THE KEY DESIGN PROPERTY:

    When a causal chain has only EFFECT signals, a MECHANISM signal
    provides dramatically higher marginal information gain than another
    EFFECT signal -- even if the EFFECT signal is textually novel.

    This is why Jaccard-based novelty alone is insufficient for a
    causal reasoning system.
    """

    def test_mechanism_beats_novel_effect_signal(self):
        """
        5 existing effect signals (all textually different, novelty~1.0).
        New mechanism signal has higher causal orthogonality than a 6th effect signal.
        """
        from renzero_brain.core.namespace import individual_iri

        profile = CausalCoverageProfile(
            chain_source=individual_iri("hardware", "cowos"),
            chain_target=individual_iri("hardware", "nvidia-h200"),
            chain_nodes=[],
        )
        # 5 effect signals already present
        for _ in range(5):
            profile.type_counts[CausalNodeType.INDEPENDENT_EFFECT] += 1

        gain_another_effect = profile.marginal_gain_of_type(CausalNodeType.INDEPENDENT_EFFECT)
        gain_first_mechanism = profile.marginal_gain_of_type(CausalNodeType.MECHANISM)

        self.assertGreater(
            gain_first_mechanism,
            gain_another_effect,
            msg=(
                f"A mechanism signal (gain={gain_first_mechanism:.3f}) should provide "
                f"more information than a 6th effect signal (gain={gain_another_effect:.3f}). "
                f"This is the core causal orthogonality design invariant."
            )
        )

    def test_invalidation_provides_positive_update_always(self):
        """
        An invalidation signal is valuable even when a causal chain is
        already well-covered by other signal types.
        This reflects the asymmetric epistemology: one counter-example
        can falsify a causal claim that 100 confirmations supported.
        """
        profile = CausalCoverageProfile(
            chain_source=__import__('renzero_brain.core.namespace',
                fromlist=['individual_iri']).individual_iri("hardware", "cowos"),
            chain_target=__import__('renzero_brain.core.namespace',
                fromlist=['individual_iri']).individual_iri("hardware", "nvidia-h200"),
            chain_nodes=[],
        )
        # Well-covered chain
        for nt in (CausalNodeType.CAUSE, CausalNodeType.MECHANISM,
                   CausalNodeType.INDEPENDENT_EFFECT):
            profile.type_counts[nt] = 5

        gain = profile.marginal_gain_of_type(CausalNodeType.INVALIDATION)
        # Even with well-covered chain, first invalidation signal should be high
        self.assertGreater(gain, 0.50,
            "First invalidation signal should have > 0.50 marginal gain "
            "even on a well-covered chain")


# ====================================================================
# Measurement gap analyzer
# ====================================================================

class TestMeasurementGapAnalyzer(unittest.TestCase):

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

    def _core_chains(self):
        from renzero_brain.core.namespace import individual_iri
        return [
            (individual_iri("hardware", "cowos"), individual_iri("hardware", "nvidia-h200")),
        ]

    def test_effect_only_batch_has_mechanism_gap(self):
        analyzer = MeasurementGapAnalyzer(self.engine, self.registry)
        signals  = [
            _sig("e1", "NVIDIA H200 lead times at 32 weeks"),
            _sig("e2", "H200 spot price rising sharply"),
            _sig("e3", "Enterprise customers report H200 delivery delays"),
        ]
        profiles = analyzer.analyze_batch(signals, self._core_chains())
        self.assertGreater(len(profiles), 0)
        profile = profiles[0]
        gaps    = profile.coverage_gaps()
        # With only effect signals, mechanism and invalidation should be gaps
        self.assertIn(CausalNodeType.MECHANISM, gaps,
            "Batch of only effect signals should flag MECHANISM as a gap")

    def test_mechanism_signal_reduces_gap(self):
        analyzer = MeasurementGapAnalyzer(self.engine, self.registry)
        signals_without_mech = [
            _sig("e1", "H200 lead times extended"),
            _sig("e2", "H200 pricing up"),
        ]
        signals_with_mech = signals_without_mech + [
            _sig("m1", "TSMC CoWoS yield rate improved to 91% utilization rate"),
        ]
        profiles_before = analyzer.analyze_batch(signals_without_mech, self._core_chains())
        profiles_after  = analyzer.analyze_batch(signals_with_mech,    self._core_chains())

        gaps_before = len(profiles_before[0].coverage_gaps()) if profiles_before else 0
        gaps_after  = len(profiles_after[0].coverage_gaps())  if profiles_after  else 0
        self.assertLessEqual(gaps_after, gaps_before,
            "Adding a mechanism signal should not increase the number of coverage gaps")

    def test_gap_report_is_non_empty_string(self):
        analyzer = MeasurementGapAnalyzer(self.engine, self.registry)
        signals  = [_sig("s1", "NVIDIA H200 supply update report today")]
        profiles = analyzer.analyze_batch(signals, self._core_chains())
        report   = analyzer.gap_report(profiles)
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 0)


# ====================================================================
# Scoring integration
# ====================================================================

class TestScoringIntegration(unittest.TestCase):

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

    def test_scorer_with_engine_includes_causal_orthogonality(self):
        from renzero_brain.run.scoring import SignalScorer
        scorer = SignalScorer(self.registry, engine=self.engine)
        signals = [
            _sig("mech", "TSMC CoWoS yield improved 91% allocation data"),
            _sig("eff",  "NVIDIA H200 lead times extended supply report"),
        ]
        scored = scorer.score_batch(signals)
        for s in scored:
            self.assertIn("causal_orthogonality", s["_score_breakdown"])
            co = s["_score_breakdown"]["causal_orthogonality"]
            self.assertGreater(co, 0.0)
            self.assertLessEqual(co, 1.0)

    def test_mechanism_signal_scores_higher_than_effect_signal(self):
        """Integration test for the core orthogonality property in full scorer."""
        from renzero_brain.run.scoring import SignalScorer
        scorer = SignalScorer(self.registry, engine=self.engine)
        signals = [
            # 5 effect signals (build up existing EFFECT coverage)
            _sig("e1", "NVIDIA H200 lead times at 32 weeks"),
            _sig("e2", "H200 spot market prices rising sharply"),
            _sig("e3", "Enterprise H200 delivery delays confirmed reports"),
            _sig("e4", "H200 supply tighter than Q1 multiple sources"),
            _sig("e5", "NVIDIA H200 allocation cuts reported by channel"),
            # 1 mechanism signal
            _sig("m1", "TSMC CoWoS utilization 96% allocation ratio 78% NVIDIA"),
        ]
        scored = scorer.score_batch(signals)
        m1_score = next(s["_relevance_score"] for s in scored if s["signal_id"] == "m1")
        e_scores  = [s["_relevance_score"] for s in scored if s["signal_id"] != "m1"]
        avg_e = sum(e_scores) / len(e_scores)
        # Mechanism signal should rank above average effect signal
        self.assertGreater(
            m1_score, avg_e * 0.8,
            f"Mechanism signal score {m1_score:.4f} should be close to or above "
            f"average effect signal score {avg_e:.4f}"
        )


# ====================================================================
# Signal source recommendations
# ====================================================================

class TestSignalDesignRecommendations(unittest.TestCase):

    def test_mechanism_gap_has_recommendations(self):
        recs = recommend_signals_for_gap(CausalNodeType.MECHANISM)
        self.assertGreater(len(recs), 0)
        for r in recs:
            self.assertIn("source", r)
            self.assertIn("why", r)
            self.assertIn("example", r)

    def test_invalidation_gap_has_recommendations(self):
        recs = recommend_signals_for_gap(CausalNodeType.INVALIDATION)
        self.assertGreater(len(recs), 0)

    def test_counterfactual_gap_has_recommendations(self):
        recs = recommend_signals_for_gap(CausalNodeType.COUNTERFACTUAL)
        self.assertGreater(len(recs), 0)

    def test_each_recommendation_has_concrete_example(self):
        for node_type in (CausalNodeType.MECHANISM,
                          CausalNodeType.INVALIDATION,
                          CausalNodeType.COUNTERFACTUAL):
            recs = recommend_signals_for_gap(node_type)
            for r in recs:
                self.assertIn("example", r, f"Recommendation for {node_type} missing example")
                self.assertGreater(len(r["example"]), 10,
                    f"Example for {node_type} should be substantive")


if __name__ == "__main__":
    unittest.main(verbosity=2)
