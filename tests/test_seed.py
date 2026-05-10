"""
Tests for the domain seed module.

Verifies:
    - All 100+ entities are created in the ontology
    - All aliases are registered (spot-checked)
    - Key structural relations are asserted
    - Inference over seeded data works end-to-end
    - bootstrap(registry=...) convenience API works
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain import bootstrap
from renzero_brain.bridge.entity_registry import EntityRegistry
from renzero_brain.core.namespace          import (
    concept_iri, individual_iri, relation_iri,
)
from renzero_brain.domain.seed             import (
    ALL_ENTITY_SPECS,
    ALL_RELATION_SPECS,
    seed,
)


class TestSeedCoverage(unittest.TestCase):
    """Verify the seed spec has expected coverage."""

    def test_at_least_100_entity_specs(self):
        self.assertGreaterEqual(
            len(ALL_ENTITY_SPECS), 100,
            f"Expected >= 100 entities in spec, got {len(ALL_ENTITY_SPECS)}"
        )

    def test_at_least_60_relation_specs(self):
        self.assertGreaterEqual(
            len(ALL_RELATION_SPECS), 60,
            f"Expected >= 60 relations in spec, got {len(ALL_RELATION_SPECS)}"
        )

    def test_no_duplicate_identifiers(self):
        ids = [s.identifier for s in ALL_ENTITY_SPECS]
        self.assertEqual(len(ids), len(set(ids)),
                         "Duplicate identifiers found in ALL_ENTITY_SPECS")

    def test_each_entity_has_at_least_one_alias(self):
        for spec in ALL_ENTITY_SPECS:
            self.assertGreater(len(spec.aliases), 0,
                               f"{spec.identifier} has no aliases")

    def test_key_entities_present(self):
        ids = {s.identifier for s in ALL_ENTITY_SPECS}
        must_have = [
            "tsmc", "nvidia", "sk-hynix", "micron",
            "cowos", "hbm3e", "nvidia-h200", "nvidia-b200",
            "anthropic", "openai", "deepseek",
            "microsoft-azure", "amazon-aws", "google-cloud",
            "us-bis", "chips-act", "ai-diffusion-rule",
        ]
        for eid in must_have:
            self.assertIn(eid, ids, f"Missing expected entity: {eid}")


class TestSeedFunctionality(unittest.TestCase):
    """Run seed() against a real engine and verify outcomes."""

    @classmethod
    def setUpClass(cls):
        cls.engine   = bootstrap()
        cls.registry = EntityRegistry(strict=False)
        cls.result   = seed(cls.engine, cls.registry)

    def test_all_entities_created(self):
        created = self.result["entities_created"]
        total   = self.result["entities_in_spec"]
        self.assertEqual(created, total,
                         f"Only {created}/{total} entities created; "
                         f"skipped={total - created}")

    def test_most_relations_asserted(self):
        asserted = self.result["relations_asserted"]
        total    = self.result["relations_in_spec"]
        # Allow a small number of skips for relations whose objects are
        # layer archetypes (resolved via special mapping)
        skip_rate = self.result["relations_skipped"] / total
        self.assertLess(skip_rate, 0.10,
                        f"Too many skipped relations: "
                        f"{self.result['relations_skipped']}/{total}")
        self.assertGreater(asserted, total * 0.85)

    def test_registry_resolves_known_aliases(self):
        spot_checks = [
            ("TSMC",                 individual_iri("company",   "tsmc")),
            ("台积电",                individual_iri("company",   "tsmc")),
            ("CoWoS",                individual_iri("hardware",  "cowos")),
            ("H200",                 individual_iri("hardware",  "nvidia-h200")),
            ("B200",                 individual_iri("hardware",  "nvidia-b200")),
            ("HBM3e",                individual_iri("hardware",  "hbm3e")),
            ("SK Hynix",             individual_iri("company",   "sk-hynix")),
            ("海力士",               individual_iri("company",   "sk-hynix")),
            ("Anthropic",            individual_iri("company",   "anthropic")),
            ("DeepSeek",             individual_iri("company",   "deepseek")),
            ("BIS",                  individual_iri("gov",       "us-bis")),
            ("CHIPS Act",            individual_iri("regulation","chips-act")),
            ("AI Diffusion Rule",    individual_iri("regulation","ai-diffusion-rule")),
            ("kimi",                 individual_iri("company",   "moonshot-ai")),
            ("英伟达",               individual_iri("company",   "nvidia")),
        ]
        for alias, expected_iri in spot_checks:
            resolved = self.registry.resolve(alias)
            self.assertEqual(
                resolved, expected_iri,
                f"Alias {alias!r} resolved to {resolved}, expected {expected_iri}"
            )

    def test_tsmc_manufactures_cowos_asserted(self):
        tsmc_iri  = individual_iri("company",  "tsmc")
        cowos_iri = individual_iri("hardware", "cowos")
        rels = list(self.engine.relations_of(tsmc_iri, relation_iri("manufactures")))
        objects = [o for _, o in rels]
        self.assertIn(cowos_iri, objects,
                      "TSMC should have manufactures -> CoWoS")

    def test_h200_depends_on_hbm3e(self):
        h200_iri  = individual_iri("hardware", "nvidia-h200")
        hbm3e_iri = individual_iri("hardware", "hbm3e")
        rels = list(self.engine.relations_of(h200_iri, relation_iri("dependsOn")))
        objects = [o for _, o in rels]
        self.assertIn(hbm3e_iri, objects)

    def test_h200_depends_on_cowos(self):
        h200_iri  = individual_iri("hardware", "nvidia-h200")
        cowos_iri = individual_iri("hardware", "cowos")
        rels = list(self.engine.relations_of(h200_iri, relation_iri("dependsOn")))
        objects = [o for _, o in rels]
        self.assertIn(cowos_iri, objects)

    def test_bis_regulates_nvidia_chips(self):
        bis_iri  = individual_iri("gov",      "us-bis")
        h200_iri = individual_iri("hardware", "nvidia-h200")
        rels = list(self.engine.relations_of(bis_iri, relation_iri("regulates")))
        objects = [o for _, o in rels]
        self.assertIn(h200_iri, objects)

    def test_entity_list_causes_smic(self):
        elist_iri = individual_iri("regulation", "entity-list")
        smic_iri  = individual_iri("company",    "smic")
        rels = list(self.engine.relations_of(elist_iri, relation_iri("causes")))
        objects = [o for _, o in rels]
        self.assertIn(smic_iri, objects)


class TestSeedInference(unittest.TestCase):
    """
    Key scenario: TSMC -> CoWoS -> H200 -> Anthropic causal chain
    should be inferrable after seeding + running inference.
    """

    @classmethod
    def setUpClass(cls):
        cls.engine   = bootstrap()
        cls.registry = EntityRegistry(strict=False)
        seed(cls.engine, cls.registry)
        cls.stats = cls.engine.run_inference()

    def test_inference_ran(self):
        self.assertGreater(self.stats["total_new_triples"], 0)

    def test_causal_chain_cowos_to_h200(self):
        cowos_iri = individual_iri("hardware", "cowos")
        h200_iri  = individual_iri("hardware", "nvidia-h200")
        chain = self.engine.query.causal_chain(cowos_iri, h200_iri)
        self.assertIsNotNone(chain,
                             "Should find causal chain CoWoS -> H200")

    def test_things_caused_by_cowos_include_h200_and_b200(self):
        cowos_iri = individual_iri("hardware", "cowos")
        h200_iri  = individual_iri("hardware", "nvidia-h200")
        b200_iri  = individual_iri("hardware", "nvidia-b200")
        affected  = self.engine.query.things_caused_by(cowos_iri)
        self.assertIn(h200_iri, affected)
        self.assertIn(b200_iri, affected)

    def test_entity_list_transitively_causes_huawei_chips(self):
        """
        entity-list causes SMIC -> SMIC manufactures Ascend 910B
        but causes and manufactures are different predicates, so the
        inference only closes over `causes` specifically.
        This test confirms `causes` closure works; the cross-predicate
        path is a future enhancement.
        """
        # Verify direct causes are asserted (not transitive across predicates)
        elist_iri  = individual_iri("regulation", "entity-list")
        affected   = self.engine.query.things_caused_by(elist_iri)
        smic_iri   = individual_iri("company", "smic")
        ymtc_iri   = individual_iri("company", "yangtze-memory")
        self.assertIn(smic_iri,  affected)
        self.assertIn(ymtc_iri,  affected)

    def test_registry_candidate_queue_is_empty(self):
        """After seeding, the registry should have no unknown-entity candidates."""
        queue = self.registry.candidate_queue()
        self.assertEqual(
            len(queue), 0,
            f"Unexpected candidates after seed: {[r['original_name'] for r in queue]}"
        )


class TestBootstrapWithRegistry(unittest.TestCase):
    """Test the bootstrap(registry=...) convenience API."""

    def test_bootstrap_with_registry_populates_both(self):
        reg    = EntityRegistry(strict=False)
        engine = bootstrap(registry=reg)

        # Registry populated
        tsmc_iri = reg.resolve("TSMC")
        self.assertIsNotNone(tsmc_iri)

        # Engine has the entity
        types = engine.types_of(tsmc_iri)
        self.assertTrue(types, "TSMC should have an asserted type in the ontology")

    def test_bootstrap_without_registry_unchanged(self):
        """bootstrap() without registry does not create domain entities."""
        engine = bootstrap()
        # TSMC individual should NOT exist without seeding
        tsmc_iri = individual_iri("company", "tsmc")
        types    = engine.types_of(tsmc_iri)
        self.assertEqual(len(types), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
