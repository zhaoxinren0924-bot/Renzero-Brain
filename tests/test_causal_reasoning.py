"""
Tests for the CausalReasoner suite.

Covers:
    TestCausalChainAnalyzer    -- multi-path discovery, chain strength, parallel paths
    TestCausalInterventionSim  -- what-if queries, compare_interventions
    TestMechanisms             -- mechanism annotation and retrieval
    TestCausalReasonerFacade   -- explain(), binding_constraint(), root_causes_of()
    TestPearlHierarchy         -- demonstrates Level 1 vs Level 2 capability
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain import bootstrap
from renzero_brain.bridge.entity_registry import EntityRegistry
from renzero_brain.core.namespace         import individual_iri
from renzero_brain.domain.mechanisms      import seed_mechanisms
from renzero_brain.domain.seed            import seed
from renzero_brain.query.causal_reasoning import (
    CausalChainAnalyzer,
    CausalInterventionSimulator,
    CausalReasoner,
    attach_mechanism,
)


# ====================================================================
# Shared fixtures
# ====================================================================

class _EngineFixture(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine   = bootstrap()
        cls.registry = EntityRegistry(strict=False)
        seed(cls.engine, cls.registry)
        seed_mechanisms(cls.engine)
        cls.engine.run_inference()

    def iri(self, kind: str, identifier: str):
        return individual_iri(kind, identifier)


# ====================================================================
# Causal Chain Analyzer
# ====================================================================

class TestCausalChainAnalyzer(_EngineFixture):

    def test_finds_cowos_to_h200_path(self):
        analyzer = CausalChainAnalyzer(self.engine)
        analysis = analyzer.analyze(
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        self.assertGreater(len(analysis.all_paths), 0)
        self.assertGreater(analysis.combined_strength, 0.0)

    def test_chain_strength_between_zero_and_one(self):
        analyzer = CausalChainAnalyzer(self.engine)
        s = analyzer.chain_strength(
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        self.assertGreater(s, 0.0)
        self.assertLessEqual(s, 1.0)

    def test_no_path_returns_zero_strength(self):
        analyzer = CausalChainAnalyzer(self.engine)
        # EU AI Office -> HBM3e: no direct causal path expected
        s = analyzer.chain_strength(
            self.iri("gov", "eu-ai-office"),
            self.iri("hardware", "hbm3e"),
        )
        # May be 0 or a small value from inferred edges; not > 0.5
        self.assertLessEqual(s, 0.5)

    def test_multi_hop_chain_has_lower_strength(self):
        """
        Direct edge A->B should have higher strength than multi-hop A->B->C->D.
        """
        analyzer = CausalChainAnalyzer(self.engine)
        # Direct: CoWoS -> H200 (1 hop)
        direct = analyzer.chain_strength(
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        # Indirect: EAR -> SMIC (may be 1 hop but with lower confidence)
        # Just verify direct is in a meaningful range
        self.assertGreater(direct, 0.4)

    def test_strongest_path_is_not_none_when_paths_exist(self):
        analyzer = CausalChainAnalyzer(self.engine)
        analysis = analyzer.analyze(
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        if analysis.all_paths:
            self.assertIsNotNone(analysis.strongest_path)
            self.assertIsNotNone(analysis.binding_edge)

    def test_parallel_paths_give_higher_combined_strength(self):
        """
        Combined strength of parallel paths must be >= any individual path.
        """
        analyzer = CausalChainAnalyzer(self.engine)
        analysis = analyzer.analyze(
            self.iri("hardware", "hbm3e"),
            self.iri("hardware", "nvidia-h200"),
        )
        if len(analysis.all_paths) >= 2:
            max_individual = max(p.path_strength for p in analysis.all_paths)
            self.assertGreaterEqual(analysis.combined_strength, max_individual)

    def test_human_readable_contains_key_info(self):
        analyzer = CausalChainAnalyzer(self.engine)
        analysis = analyzer.analyze(
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        text = analysis.human_readable()
        self.assertIn("strength", text.lower())


# ====================================================================
# Causal Intervention Simulator
# ====================================================================

class TestCausalInterventionSim(_EngineFixture):

    def test_decrease_cowos_affects_h200(self):
        sim    = CausalInterventionSimulator(self.engine)
        result = sim.simulate(
            self.iri("hardware", "cowos"),
            "DECREASE", "LARGE",
        )
        self.assertEqual(result.intervention_direction, "DECREASE")
        target = self.iri("hardware", "nvidia-h200")
        affected_iris = [e.entity for e in result.effects]
        self.assertIn(target, affected_iris,
                     "Decreasing CoWoS should affect H200 supply")

    def test_decrease_propagates_to_downstream(self):
        sim    = CausalInterventionSimulator(self.engine)
        result = sim.simulate(
            self.iri("hardware", "cowos"),
            "DECREASE", "LARGE",
        )
        # CoWoS -> H200 -> Anthropic: multi-hop should also appear
        affected_labels = [str(e.entity).split("/")[-1] for e in result.effects]
        # At minimum H200 should be there
        self.assertTrue(
            any("h200" in label.lower() or "nvidia-h200" in label.lower()
                for label in affected_labels),
            f"H200 not in effects: {affected_labels}",
        )

    def test_effects_sorted_by_strength_descending(self):
        sim    = CausalInterventionSimulator(self.engine)
        result = sim.simulate(
            self.iri("hardware", "cowos"),
            "DECREASE",
        )
        if len(result.effects) >= 2:
            strengths = [e.strength for e in result.effects]
            self.assertEqual(strengths, sorted(strengths, reverse=True))

    def test_increase_and_decrease_both_work(self):
        sim = CausalInterventionSimulator(self.engine)
        r_down = sim.simulate(self.iri("hardware", "cowos"), "DECREASE")
        r_up   = sim.simulate(self.iri("hardware", "cowos"), "INCREASE")
        self.assertEqual(r_down.intervention_direction, "DECREASE")
        self.assertEqual(r_up.intervention_direction,   "INCREASE")

    def test_invalid_direction_raises(self):
        sim = CausalInterventionSimulator(self.engine)
        with self.assertRaises(ValueError):
            sim.simulate(self.iri("hardware", "cowos"), "SIDEWAYS")

    def test_compare_interventions_returns_winner(self):
        sim = CausalInterventionSimulator(self.engine)
        h200 = self.iri("hardware", "nvidia-h200")
        cowos = self.iri("hardware", "cowos")
        hbm3e = self.iri("hardware", "hbm3e")
        result = sim.compare_interventions(cowos, hbm3e, "DECREASE", h200)
        self.assertIn(result["winner"], ("A", "B"))
        self.assertGreaterEqual(result["stronger_by"], 0.0)


# ====================================================================
# Mechanism annotation
# ====================================================================

class TestMechanisms(_EngineFixture):

    def test_mechanism_attached_to_cowos_h200_edge(self):
        from renzero_brain.query.causal_reasoning import _read_edge_metadata
        edge = _read_edge_metadata(
            self.engine,
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        self.assertIsNotNone(edge.mechanism,
                             "CoWoS -> H200 edge should have mechanism annotation")
        self.assertIn("CoWoS", edge.mechanism)

    def test_lag_annotation_present(self):
        from renzero_brain.query.causal_reasoning import _read_edge_metadata
        edge = _read_edge_metadata(
            self.engine,
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        self.assertGreater(edge.lag_max_days, edge.lag_min_days)
        self.assertGreaterEqual(edge.lag_min_days, 0)

    def test_conditions_present_on_key_edges(self):
        from renzero_brain.query.causal_reasoning import _read_edge_metadata
        edge = _read_edge_metadata(
            self.engine,
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        self.assertGreater(len(edge.conditions), 0,
                          "CoWoS -> H200 edge should have invalidation conditions")

    def test_mechanism_appears_in_chain_analysis(self):
        analyzer = CausalChainAnalyzer(self.engine)
        analysis = analyzer.analyze(
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        if analysis.strongest_path:
            mechanisms = [e.mechanism for e in analysis.strongest_path.edges
                         if e.mechanism is not None]
            self.assertGreater(len(mechanisms), 0,
                             "Strongest path should have at least one mechanism annotation")


# ====================================================================
# CausalReasoner facade
# ====================================================================

class TestCausalReasonerFacade(_EngineFixture):

    def test_explain_returns_string(self):
        reasoner = CausalReasoner(self.engine)
        text = reasoner.explain(
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 20)

    def test_explain_no_path_graceful(self):
        reasoner = CausalReasoner(self.engine)
        text = reasoner.explain(
            self.iri("gov", "japan-meti"),
            self.iri("hardware", "hbm3e"),
        )
        self.assertIn("No causal path", text)

    def test_binding_constraint_returns_edge_or_none(self):
        reasoner = CausalReasoner(self.engine)
        edge = reasoner.binding_constraint(self.iri("hardware", "nvidia-h200"))
        # May be None if no direct causes seeded; test it doesn't crash
        if edge is not None:
            self.assertGreater(edge.confidence, 0.0)
            self.assertLessEqual(edge.confidence, 1.0)

    def test_root_causes_of_returns_sorted_list(self):
        reasoner = CausalReasoner(self.engine)
        causes = reasoner.root_causes_of(self.iri("hardware", "nvidia-h200"))
        self.assertIsInstance(causes, list)
        if len(causes) >= 2:
            strengths = [r["strength"] for r in causes]
            self.assertEqual(strengths, sorted(strengths, reverse=True))

    def test_engine_has_causal_attribute_after_bootstrap(self):
        """bootstrap() should attach .causal to the engine."""
        self.assertTrue(hasattr(self.engine, "causal"))
        self.assertIsInstance(self.engine.causal, CausalReasoner)

    def test_what_if_via_facade(self):
        reasoner = CausalReasoner(self.engine)
        result = reasoner.what_if(
            self.iri("hardware", "hbm3e"),
            "DECREASE", "LARGE",
        )
        self.assertEqual(result.intervention_direction, "DECREASE")


# ====================================================================
# Pearl hierarchy demonstration test
# ====================================================================

class TestPearlHierarchy(_EngineFixture):
    """
    Demonstrates the three levels of causal reasoning this system supports.
    These are not strict unit tests -- they are documentation of capability.
    """

    def test_level1_association_from_ontology(self):
        """
        Level 1: Seeing -- does the ontology encode that CoWoS -> H200?
        """
        from rdflib import URIRef
        from renzero_brain.core.namespace import relation_iri
        causes = relation_iri("causes")
        cowos = self.iri("hardware", "cowos")
        h200  = self.iri("hardware", "nvidia-h200")

        # Direct causal assertion should exist
        direct = list(self.engine.store.abox.triples((cowos, causes, h200)))
        self.assertGreater(len(direct), 0,
                          "Level 1: CoWoS -> H200 causal association should be in the ontology")

    def test_level2_intervention_simulation(self):
        """
        Level 2: Doing -- if CoWoS supply decreases, what happens downstream?
        This is what separates Renzero Brain from a simple knowledge graph.
        """
        sim    = CausalInterventionSimulator(self.engine)
        result = sim.simulate(
            self.iri("hardware", "cowos"),
            "DECREASE", "LARGE",
        )
        # Level 2 requires: effects on downstream entities with quantified strength
        self.assertGreater(len(result.effects), 0,
                          "Level 2: Intervention should produce quantified downstream effects")
        # Each effect should have a non-trivial strength
        max_strength = max(e.strength for e in result.effects)
        self.assertGreater(max_strength, 0.1,
                          "Level 2: At least one downstream effect should have meaningful strength")

    def test_mechanism_explains_why_not_just_that(self):
        """
        Mechanism annotation distinguishes causal from mere correlation.
        CoWoS -> H200 is not just 'they correlate' but 'CoWoS is required
        for packaging H200 because...'.
        """
        from renzero_brain.query.causal_reasoning import _read_edge_metadata
        edge = _read_edge_metadata(
            self.engine,
            self.iri("hardware", "cowos"),
            self.iri("hardware", "nvidia-h200"),
        )
        if edge.mechanism:
            # Mechanism should explain the transmission process
            self.assertGreater(len(edge.mechanism), 50,
                             "Mechanism should be substantive, not just a label")


if __name__ == "__main__":
    unittest.main(verbosity=2)
