"""
Tests for the signal relevance scoring model.

Covers:
  TestRecencyWeight     -- exponential decay formula
  TestEntityAlignment   -- entity registry hit counting
  TestNoveltyFactors    -- Jaccard-based duplicate detection
  TestCompositeScorer   -- end-to-end scoring + ranking
  TestConsensusSummary  -- cluster-based consensus detection
  TestScoringInvariant  -- the key non-consensus inversion property
"""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from renzero_brain.bridge.entity_registry import EntityRegistry
from renzero_brain.core.namespace          import individual_iri
from renzero_brain.run.scoring import (
    SignalScorer,
    entity_alignment,
    novelty_factors,
    recency_weight,
)


# ====================================================================
# Helpers
# ====================================================================

def _ts(days_ago: float) -> str:
    dt = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return dt.isoformat()


def _registry_with_entities() -> EntityRegistry:
    reg = EntityRegistry(strict=False)
    reg.register(individual_iri("company",  "tsmc"),     "TSMC", "taiwan semiconductor")
    reg.register(individual_iri("hardware", "cowos"),    "CoWoS")
    reg.register(individual_iri("hardware", "hbm3e"),    "HBM3e", "hbm3e")
    reg.register(individual_iri("hardware", "nvidia-h200"), "H200", "NVIDIA H200")
    reg.register(individual_iri("company",  "nvidia"),   "NVIDIA", "nvidia")
    reg.register(individual_iri("company",  "sk-hynix"), "SK Hynix", "hynix")
    return reg


def _sig(
    signal_id: str,
    content: str,
    reliability: float = 0.70,
    days_ago: float = 0.5,
    layer_tags: list | None = None,
) -> dict:
    return {
        "signal_id":   signal_id,
        "kind":        "market",
        "content":     content,
        "reliability": reliability,
        "timestamp":   _ts(days_ago),
        "layer_tags":  layer_tags or ["L2"],
    }


# ====================================================================
class TestRecencyWeight(unittest.TestCase):

    def test_fresh_signal_near_one(self):
        w = recency_weight(_ts(0.01))
        self.assertGreater(w, 0.99)

    def test_3_day_signal_near_half(self):
        w = recency_weight(_ts(3.0))
        # Half-life = 3 days -> weight should be near 0.5
        self.assertAlmostEqual(w, 0.50, delta=0.05)

    def test_7_day_signal_low(self):
        w = recency_weight(_ts(7.0))
        # e^(-ln2/3 * 7) ~= 0.20; meaningful decay but not negligible
        self.assertLess(w, 0.25)

    def test_30_day_signal_very_low(self):
        w = recency_weight(_ts(30.0))
        # e^(-ln2/3 * 30) ~= 0.001, clamped to MIN_SCORE=0.01
        self.assertLess(w, 0.02)

    def test_none_timestamp_returns_neutral(self):
        w = recency_weight(None)
        self.assertAlmostEqual(w, 0.70, delta=0.01)

    def test_malformed_timestamp_returns_neutral(self):
        w = recency_weight("not-a-date")
        self.assertAlmostEqual(w, 0.70, delta=0.01)

    def test_future_timestamp_returns_one(self):
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        w = recency_weight(future)
        self.assertGreaterEqual(w, 0.99)


# ====================================================================
class TestEntityAlignment(unittest.TestCase):

    def setUp(self):
        self.reg = _registry_with_entities()

    def test_no_entities_mentioned_returns_low(self):
        score = entity_alignment("Some unrelated content here.", self.reg)
        self.assertLessEqual(score, 0.25)

    def test_one_entity_mentioned(self):
        score = entity_alignment("TSMC reports strong earnings this quarter.", self.reg)
        self.assertGreater(score, 0.40)
        self.assertLessEqual(score, 0.65)

    def test_many_entities_mentioned(self):
        score = entity_alignment(
            "TSMC CoWoS HBM3e H200 NVIDIA SK Hynix all mentioned here.",
            self.reg,
        )
        self.assertGreater(score, 0.85)

    def test_case_insensitive(self):
        score_upper = entity_alignment("TSMC leads the foundry market.", self.reg)
        score_lower = entity_alignment("tsmc leads the foundry market.", self.reg)
        self.assertAlmostEqual(score_upper, score_lower, delta=0.01)

    def test_empty_registry_returns_neutral(self):
        empty_reg = EntityRegistry(strict=False)
        score = entity_alignment("TSMC content", empty_reg)
        self.assertAlmostEqual(score, 0.50, delta=0.01)


# ====================================================================
class TestNoveltyFactors(unittest.TestCase):

    def test_single_signal_is_fully_novel(self):
        sigs = [_sig("s1", "TSMC CoWoS capacity constraint tightening in Q2 2026")]
        factors = novelty_factors(sigs)
        self.assertEqual(len(factors), 1)
        self.assertGreater(factors[0], 0.95)

    def test_two_identical_signals_score_low(self):
        text = "TSMC CoWoS capacity constraint tightening significantly in Q2 2026 outlook"
        sigs = [_sig("s1", text), _sig("s2", text + " ")]
        factors = novelty_factors(sigs)
        # Both should score low novelty since they're near-identical
        self.assertLess(max(factors), 0.20)

    def test_two_different_signals_score_high(self):
        sigs = [
            _sig("s1", "TSMC CoWoS advanced packaging capacity is fully booked through Q3"),
            _sig("s2", "BIS export control rules updated for advanced AI chips in new guidance"),
        ]
        factors = novelty_factors(sigs)
        # Both are genuinely different topics
        self.assertGreater(min(factors), 0.75)

    def test_cluster_of_5_same_story_all_score_low(self):
        base = "nvidia h200 lead times extending to 32 weeks according to supply chain sources"
        sigs = [
            _sig("s1", base),
            _sig("s2", "nvidia h200 lead times extending to 32 weeks per supply chain"),
            _sig("s3", "h200 lead times now 32 weeks says supply chain report nvidia"),
            _sig("s4", "nvidia h200 supply chain: 32 week lead times reported"),
            _sig("s5", "32 week lead times for h200 from nvidia supply chain sources today"),
        ]
        factors = novelty_factors(sigs)
        # Near-duplicates (same story rephrased) all score well below 1.0.
        # Character-trigram Jaccard won't give perfect overlap on rephrased text,
        # but the consensus story should still be significantly discounted vs. a
        # unique signal (which would score ~1.0).
        self.assertLess(max(factors), 0.70,
                        "Cluster of near-duplicate signals should all score below 0.70")


# ====================================================================
class TestCompositeScorer(unittest.TestCase):

    def setUp(self):
        self.scorer = SignalScorer(_registry_with_entities())

    def test_score_batch_returns_sorted(self):
        sigs = [
            _sig("old",   "TSMC CoWoS shortage continues", reliability=0.80, days_ago=10.0),
            _sig("fresh", "TSMC CoWoS capacity shortage deepening", reliability=0.80, days_ago=0.1),
        ]
        scored = self.scorer.score_batch(sigs)
        self.assertEqual(len(scored), 2)
        # Fresh signal should score higher
        self.assertGreater(
            scored[0]["_relevance_score"],
            scored[1]["_relevance_score"],
        )
        self.assertEqual(scored[0]["signal_id"], "fresh")

    def test_score_attaches_breakdown(self):
        sigs = [_sig("s1", "TSMC CoWoS HBM3e supply chain update")]
        scored = self.scorer.score_batch(sigs)
        breakdown = scored[0]["_score_breakdown"]
        self.assertIn("recency", breakdown)
        self.assertIn("source_reliability", breakdown)
        self.assertIn("entity_alignment", breakdown)
        self.assertIn("novelty", breakdown)

    def test_top_for_layer_filters_by_layer(self):
        sigs = [
            _sig("l2", "TSMC CoWoS packaging", layer_tags=["L2"]),
            _sig("l5", "BIS export control regulation update", layer_tags=["L5"]),
        ]
        top_l2 = self.scorer.top_for_layer(sigs, "L2")
        ids = [s["signal_id"] for s in top_l2]
        self.assertIn("l2", ids)
        self.assertNotIn("l5", ids)

    def test_top_for_layer_respects_k(self):
        sigs = [
            _sig(f"s{i}", f"TSMC CoWoS signal number {i}", layer_tags=["L2"])
            for i in range(20)
        ]
        top = self.scorer.top_for_layer(sigs, "L2", k=5)
        self.assertLessEqual(len(top), 5)

    def test_high_reliability_source_ranks_higher(self):
        """Source reliability directly affects score -- high-quality sources win."""
        sigs = [
            _sig("low_rel", "TSMC CoWoS supply chain news", reliability=0.55, days_ago=0.1),
            _sig("hi_rel",  "TSMC CoWoS supply chain news similar", reliability=0.92, days_ago=0.2),
        ]
        scored = self.scorer.score_batch(sigs)
        self.assertEqual(scored[0]["signal_id"], "hi_rel")


# ====================================================================
class TestConsensusSummary(unittest.TestCase):

    def setUp(self):
        self.scorer = SignalScorer(_registry_with_entities())

    def test_all_unique_gives_high_lone_fraction(self):
        sigs = [
            _sig("s1", "TSMC CoWoS capacity shortage deepening"),
            _sig("s2", "BIS export control rule updated for AI chips"),
            _sig("s3", "SK Hynix HBM3e yields improving beyond expectations"),
        ]
        summary = self.scorer.consensus_summary(sigs)
        self.assertEqual(summary["unique_stories"], 3)
        self.assertAlmostEqual(summary["lone_fraction"], 1.0, delta=0.01)
        self.assertEqual(summary["consensus_stories"], 0)

    def test_duplicate_cluster_detected(self):
        text = "nvidia h200 lead times extending to 32 weeks supply chain report"
        sigs = [
            _sig("s1", text),
            _sig("s2", text + " confirmed by multiple vendors"),
            _sig("s3", "BIS totally different story about export controls regulation"),
        ]
        summary = self.scorer.consensus_summary(sigs)
        self.assertGreaterEqual(summary["consensus_stories"], 1)

    def test_empty_batch(self):
        summary = self.scorer.consensus_summary([])
        self.assertEqual(summary["total_signals"], 0)
        self.assertEqual(summary["unique_stories"], 0)


# ====================================================================
class TestScoringInvariant(unittest.TestCase):
    """
    Verifies the core non-consensus design invariant:
    A lone signal on an important topic should outrank a consensus story
    even when the consensus story has higher individual source reliability.

    This is the key mathematical property that makes the scoring model
    serve the system's mission instead of fighting it.
    """

    def setUp(self):
        self.scorer = SignalScorer(_registry_with_entities())

    def test_lone_high_entity_signal_beats_consensus_story(self):
        """
        A unique signal about TSMC CoWoS from a moderately reliable source
        should score higher than one of five near-duplicate signals from a
        slightly more reliable source.
        """
        consensus_text_base = (
            "nvidia h200 extended lead times supply chain report "
            "32 weeks multiple sources confirmed"
        )
        sigs = [
            # The lone unique signal (entity-rich, fresh, unique)
            _sig("lone", "TSMC CoWoS HBM3e allocation reduced for non-NVIDIA customers",
                 reliability=0.75, days_ago=0.5),

            # Five near-duplicate consensus signals (slightly higher per-source reliability)
            _sig("c1", consensus_text_base,              reliability=0.78, days_ago=0.3),
            _sig("c2", consensus_text_base + " report",  reliability=0.78, days_ago=0.4),
            _sig("c3", consensus_text_base + " today",   reliability=0.78, days_ago=0.5),
            _sig("c4", consensus_text_base + " updates", reliability=0.78, days_ago=0.6),
            _sig("c5", consensus_text_base + " sources", reliability=0.78, days_ago=0.7),
        ]
        scored = self.scorer.score_batch(sigs)
        lone_score = next(s["_relevance_score"] for s in scored if s["signal_id"] == "lone")
        c1_score   = next(s["_relevance_score"] for s in scored if s["signal_id"] == "c1")

        self.assertGreater(
            lone_score, c1_score,
            msg=(
                f"Lone unique signal ({lone_score:.4f}) should outrank "
                f"consensus duplicate ({c1_score:.4f}). "
                f"The novelty penalty on consensus stories is not working correctly."
            ),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
