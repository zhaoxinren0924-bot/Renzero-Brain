"""
End-to-end tests for the Renzero Brain ontology engine.

These tests exercise the full stack:
    - bootstrap (T-Box construction)
    - Asserter (high-level A-Box writes)
    - validation (T-Box constraint enforcement)
    - reasoning (causal closure, cascade detection, evidence weakening)
    - query interface (causal chains, contradictions, active cascades)
    - persistence (SQLite save/load round-trip)

Run with: python -m pytest tests/test_engine.py -v
or:       python tests/test_engine.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

# Ensure package importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rdflib import Literal
from rdflib.namespace import XSD

from renzero_brain                  import bootstrap
from renzero_brain.bridge.asserter  import Asserter
from renzero_brain.core.exceptions  import ValidationError
from renzero_brain.core.namespace   import (
    concept_iri, relation_iri, property_iri, individual_iri,
)
from renzero_brain.persistence.sqlite_store import SqliteStore


# -- helpers -------------------------------------------------------

def fresh_engine_with_assertions():
    """Build an engine and seed it with a representative scenario."""
    engine = bootstrap()
    a = Asserter(engine)

    # Domain entities
    tsmc = a.entity(kind="company", concept=concept_iri("Company"), identifier="tsmc")
    cowos = a.entity(kind="hardware", concept=concept_iri("PackagingProcess"), identifier="cowos")
    h200 = a.entity(kind="hardware", concept=concept_iri("GPU"), identifier="h200")
    anthropic = a.entity(kind="company", concept=concept_iri("Company"), identifier="anthropic")

    # Causal chain: TSMC -> CoWoS -> H200 -> Anthropic compute cost
    a.causal_link(tsmc, cowos)
    a.causal_link(cowos, h200)
    a.causal_link(h200, anthropic)

    return engine, {"tsmc": tsmc, "cowos": cowos, "h200": h200, "anthropic": anthropic}


# ==================================================================
# Test suite
# ==================================================================

class TestBootstrap(unittest.TestCase):
    """T-Box construction & schema correctness."""

    def test_bootstrap_creates_concepts(self):
        engine = bootstrap()
        stats = engine.stats()
        self.assertGreater(stats["concepts"], 30,
                          "Should register at least 30 concepts from DOMAIN_CONCEPTS")
        self.assertGreater(stats["relations"], 15,
                          "Should register at least 15 object properties")
        self.assertGreater(stats["properties"], 8,
                          "Should register at least 8 data properties")

    def test_bootstrap_creates_layer_archetypes(self):
        engine = bootstrap()
        # All 6 layer archetypes should exist
        for layer in ("l0", "l1", "l2", "l3", "l4", "l5"):
            iri = individual_iri("layer-archetype", layer)
            types = engine.types_of(iri)
            self.assertTrue(types, f"Layer archetype {layer} should be typed")

    def test_propagation_chain_seeded(self):
        engine = bootstrap()
        l0 = individual_iri("layer-archetype", "l0")
        l1 = individual_iri("layer-archetype", "l1")
        propagates = relation_iri("propagatesTo")
        rels = list(engine.relations_of(l0, propagates))
        self.assertEqual(len(rels), 1)
        self.assertEqual(rels[0][1], l1)


class TestValidation(unittest.TestCase):
    """T-Box constraint enforcement."""

    def test_unknown_concept_rejected(self):
        engine = bootstrap()
        a = Asserter(engine)
        with self.assertRaises(ValidationError):
            a.entity(kind="x", concept=concept_iri("DoesNotExist"), identifier="x")

    def test_domain_violation_rejected(self):
        """Asserting `manufactures` from a non-Company subject should fail."""
        engine = bootstrap()
        a = Asserter(engine)
        # GPU is not a Company; it cannot be subject of `manufactures`
        gpu = a.entity(kind="hardware", concept=concept_iri("GPU"), identifier="gpu1")
        chip = a.entity(kind="hardware", concept=concept_iri("HBM"), identifier="hbm1")
        with self.assertRaises(ValidationError):
            engine.assert_relation(gpu, relation_iri("manufactures"), chip)

    def test_range_violation_rejected(self):
        """Asserting `manufactures` with non-Hardware object should fail."""
        engine = bootstrap()
        a = Asserter(engine)
        company = a.entity(kind="company", concept=concept_iri("Company"), identifier="c1")
        gov = a.entity(kind="gov", concept=concept_iri("GovernmentBody"), identifier="g1")
        with self.assertRaises(ValidationError):
            # GovernmentBody is not Hardware
            engine.assert_relation(company, relation_iri("manufactures"), gov)

    def test_alpha_band_must_be_ordered(self):
        engine = bootstrap()
        a = Asserter(engine)
        sig = a.signal(signal_id="s1", content="x", reliability=0.8)
        with self.assertRaises(ValidationError):
            a.judgment(
                statement="bad",
                alpha_low=0.6, alpha_mid=0.5, alpha_high=0.7,   # mid < low
                disagreement=0.1, evidence=[sig], aggregate_entailment=0.8,
            )

    def test_high_disagreement_blocks_judgment(self):
        engine = bootstrap()
        a = Asserter(engine)
        sig = a.signal(signal_id="s2", content="y", reliability=0.8)
        with self.assertRaises(ValidationError) as ctx:
            a.judgment(
                statement="ambiguous",
                alpha_low=0.3, alpha_mid=0.5, alpha_high=0.7,
                disagreement=0.45,    # > 0.3 -- must be Warning
                evidence=[sig], aggregate_entailment=0.8,
            )
        self.assertIn("disagreement", str(ctx.exception))

    def test_low_entailment_blocks_judgment(self):
        engine = bootstrap()
        a = Asserter(engine)
        sig = a.signal(signal_id="s3", content="z", reliability=0.8)
        with self.assertRaises(ValidationError):
            a.judgment(
                statement="weak evidence",
                alpha_low=0.3, alpha_mid=0.5, alpha_high=0.7,
                disagreement=0.1,
                evidence=[sig], aggregate_entailment=0.50,    # < 0.70
            )


class TestReasoning(unittest.TestCase):
    """Inference rules: causal closure, cascades, evidence weakening."""

    def test_causal_transitivity(self):
        engine, ents = fresh_engine_with_assertions()
        engine.run_inference()

        chain = engine.query.causal_chain(ents["tsmc"], ents["anthropic"])
        self.assertIsNotNone(chain, "Should find a causal chain TSMC -> Anthropic")
        self.assertEqual(chain[0], ents["tsmc"])
        self.assertEqual(chain[-1], ents["anthropic"])
        self.assertGreaterEqual(len(chain), 4)

    def test_things_caused_by_includes_transitive(self):
        engine, ents = fresh_engine_with_assertions()
        engine.run_inference()
        affected = engine.query.things_caused_by(ents["tsmc"])
        self.assertIn(ents["cowos"], affected)
        self.assertIn(ents["h200"], affected,
                     "Transitive: TSMC causes H200 via CoWoS")
        self.assertIn(ents["anthropic"], affected,
                     "Transitive: TSMC causes Anthropic via two hops")

    def test_cascade_detection_creates_warnings(self):
        engine = bootstrap()
        a = Asserter(engine)
        # Set L0 to ACCELERATING
        a.layer_state(layer_id="L0", state="ACCELERATING")
        engine.run_inference()
        cascades = engine.query.active_cascades()
        self.assertGreaterEqual(len(cascades), 1,
                              "L0 ACCELERATING + propagatesTo L1 should yield a cascade")
        self.assertEqual(
            cascades[0]["source_layer"],
            individual_iri("layer-archetype", "l0"),
        )

    def test_inverse_relation_inferred(self):
        engine = bootstrap()
        a = Asserter(engine)
        c1 = a.entity(kind="company", concept=concept_iri("Company"), identifier="c1")
        c2 = a.entity(kind="company", concept=concept_iri("Company"), identifier="c2")
        engine.assert_relation(c1, relation_iri("dependsOn"), c2)
        engine.run_inference()
        # c2 enables c1 should be inferred
        rels = list(engine.relations_of(c2, relation_iri("enables")))
        self.assertTrue(any(o == c1 for _, o in rels),
                       "InverseRelationRule should infer c2 enables c1")

    def test_symmetric_contradiction(self):
        engine = bootstrap()
        a = Asserter(engine)
        sig = a.signal(signal_id="s4", content="x", reliability=0.8)
        j1 = a.judgment(
            statement="A is true", alpha_low=0.3, alpha_mid=0.5, alpha_high=0.7,
            disagreement=0.1, evidence=[sig], aggregate_entailment=0.8,
            identifier="j-a",
        )
        j2 = a.judgment(
            statement="A is false", alpha_low=0.3, alpha_mid=0.5, alpha_high=0.7,
            disagreement=0.1, evidence=[sig], aggregate_entailment=0.8,
            identifier="j-b",
        )
        a.contradicts(j1, j2)
        engine.run_inference()

        # Reverse direction should be inferred
        pairs = engine.query.contradicting_intelligence_pairs()
        self.assertEqual(len(pairs), 1)

    def test_custom_rule_owns_causal_derivation_provenance(self):
        """
        Regression test: derived causal triples must be tagged with the
        custom CausalChainTransitivity rule (not OWL-RL), and the
        derivation chain must list the intermediate hops.

        This guards against the inference-order bug where OWL-RL ran first
        and claimed transitive closures with no derivation chain.
        """
        engine, ents = fresh_engine_with_assertions()
        stats = engine.run_inference()

        # Custom rule must have produced at least one derived triple.
        self.assertGreater(
            stats["rule_triples"]["CausalChainTransitivity"], 0,
            "CausalChainTransitivityRule produced 0 triples -- "
            "likely OWL-RL claimed them first, breaking provenance"
        )

        # The (TSMC causes Anthropic) shortcut must have a derivation
        # tagged with our custom rule, with a chain of intermediate hops.
        causes = relation_iri("causes")
        derivation = engine.query.derivation_of(
            ents["tsmc"], causes, ents["anthropic"],
        )
        self.assertIsNotNone(
            derivation,
            "No derivation found for inferred (TSMC causes Anthropic)"
        )
        self.assertEqual(
            derivation["rule"], "CausalChainTransitivity",
            f"Expected custom rule provenance, got {derivation['rule']!r}"
        )
        self.assertGreaterEqual(
            len(derivation["derivation_chain"]), 2,
            "Derivation chain should list intermediate hops"
        )


class TestQueryInterface(unittest.TestCase):
    """High-level query facade behavior."""

    def test_judgments_above_threshold(self):
        engine = bootstrap()
        a = Asserter(engine)
        sig = a.signal(signal_id="sig-1", content="x", reliability=0.9)

        a.judgment(
            statement="strong", alpha_low=0.4, alpha_mid=0.6, alpha_high=0.8,
            disagreement=0.1, evidence=[sig], aggregate_entailment=0.85,
            identifier="strong-judgment",
        )
        a.judgment(
            statement="weak", alpha_low=0.1, alpha_mid=0.2, alpha_high=0.3,
            disagreement=0.1, evidence=[sig], aggregate_entailment=0.85,
            identifier="weak-judgment",
        )

        results = engine.query.judgments_above_threshold(0.3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["alpha_low"], 0.4)


class TestPersistence(unittest.TestCase):
    """SQLite save/load round-trip."""

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"

            # Build, populate, save
            engine1, ents = fresh_engine_with_assertions()
            store1 = SqliteStore(str(db))
            store1.save_engine(engine1)
            stats_before = engine1.stats()
            store1.close()

            # Restore into a fresh engine (skip bootstrap to test pure restore)
            from renzero_brain.core.engine import OntologyEngine
            engine2 = OntologyEngine()
            store2 = SqliteStore(str(db))
            store2.load_engine(engine2)
            stats_after = engine2.stats()

            self.assertEqual(stats_before["triples"], stats_after["triples"])
            store2.close()

    def test_telemetry_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteStore(str(Path(tmp) / "tel.db"))
            store.record_telemetry(
                agent_name="L0LayerAgent",
                input_hash="abc", output_hash="def",
                latency_ms=420.5, token_count=1500, success=True,
            )
            store.record_telemetry(
                agent_name="L0LayerAgent",
                input_hash="xyz", output_hash="",
                latency_ms=89000, token_count=0, success=False,
                error_type="TimeoutError",
            )
            store.close()

    def test_source_reliability_ema(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteStore(str(Path(tmp) / "rel.db"))
            ema_after_hit = store.update_source_reliability("rss-bloomberg", hit=True)
            ema_after_miss = store.update_source_reliability("rss-bloomberg", hit=False)
            self.assertGreater(ema_after_hit, 0.5)
            self.assertLess(ema_after_miss, ema_after_hit)
            store.close()


# -- runner --------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
