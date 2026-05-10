"""
Signal relevance scoring for Renzero Brain.

Score = recency_weight * source_reliability * entity_alignment * novelty_factor
        * causal_orthogonality  (5th dimension, added v4.1)

Design rationale:
  recency_weight   -- exponential decay; half-life 3 days.
                      A 7-day-old signal is worth ~20% of a fresh one.

  source_reliability -- per-feed prior (from FeedSpec). Updated by EMA
                        as verification outcomes come in.

  entity_alignment -- fraction of signal content that references known
                      ontology entities. A signal mentioning TSMC, CoWoS,
                      HBM3e gets 0.90; one mentioning only "chip companies" gets 0.20.
                      Uses the EntityRegistry -- zero extra calls.

  novelty_factor   -- 1 - coverage_breadth, where coverage_breadth is the
                      fraction of today's feeds that carried essentially
                      the same story (Jaccard similarity on word trigrams).
                      KEY INVERSION: broadly-covered stories score LOW.
                      This directly serves the non-consensus mission:
                      if Reuters + NYT + TechCrunch + Axios all wrote it,
                      it is already consensus and has zero alpha.

  causal_orthogonality -- conditional information gain given existing signal set.
                      A signal measuring a MECHANISM or INVALIDATION node on a
                      causal chain where only EFFECT signals exist scores high.
                      A 6th "H200 lead time" signal when we already have 5 scores low
                      even if it appears textually novel.
                      Requires the ontology engine + coverage profiles.
                      Default 0.60 (neutral) when engine not available.

The composite score drives two decisions:
  1. Whether a signal reaches the LLM at all (threshold filter)
  2. In what order signals are presented to each LayerAgent (top-K)

No embeddings. No external API calls. Pure Python + stdlib.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from renzero_brain.bridge.entity_registry import EntityRegistry
    from renzero_brain.core.engine             import OntologyEngine


# ====================================================================
# Tuneable parameters
# ====================================================================

RECENCY_HALF_LIFE_DAYS   = 3.0    # signal value halves every 3 days
NOVELTY_CLUSTER_THRESHOLD = 0.35  # Jaccard >= this -> "same story"
ENTITY_MATCH_BONUS        = 0.30  # added to base alignment when top entities match
MIN_SCORE                 = 0.01  # floor; prevents complete suppression but allows old/redundant signals to score very low
MAX_SIGNALS_PER_LAYER     = 12    # top-K after scoring


# ====================================================================
# Sub-scores
# ====================================================================

def recency_weight(timestamp_iso: str | None) -> float:
    """
    Exponential decay from publication time.
    Returns 1.0 for brand-new signals, ~0.5 for 3-day-old, ~0.1 for 7-day-old.
    Returns 0.7 (neutral) if timestamp is missing.
    """
    if not timestamp_iso:
        return 0.70   # unknown age -- use mild discount

    try:
        if timestamp_iso.endswith("Z"):
            timestamp_iso = timestamp_iso[:-1] + "+00:00"
        pub  = datetime.fromisoformat(timestamp_iso)
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - pub).total_seconds() / 86400
        age_days = max(0.0, age_days)
    except (ValueError, OverflowError):
        return 0.70

    decay_const = math.log(2) / RECENCY_HALF_LIFE_DAYS
    return max(MIN_SCORE, math.exp(-decay_const * age_days))


def entity_alignment(
    content: str,
    registry: "EntityRegistry",
) -> float:
    """
    Fraction of known ontology entities found in the signal content.

    We check the content against every registered alias. The more known
    entities the signal references, the more actionable it is for the
    ontology -- the LLM can ground its analysis in existing graph nodes.

    Scoring:
      0 matches  -> 0.20 (base floor: might still be useful)
      1-2 matches -> 0.55
      3-5 matches -> 0.75
      6+ matches  -> 0.90 (high entity density)
    """
    content_lower = content.lower()
    # Quick scan: check every registered alias key
    stats = registry.stats()
    if stats["registered_aliases"] == 0:
        return 0.50   # no registry to check against

    # Access the internal lookup dict directly for speed
    # (avoid calling resolve() in a tight loop)
    matches = 0
    checked_iris: set = set()
    for key, iri in registry._iri_by_key.items():
        if iri in checked_iris:
            continue   # only count each entity once
        if len(key) >= 3 and key in content_lower:
            matches += 1
            checked_iris.add(iri)
            if matches >= 6:
                break   # no need to keep counting

    if matches == 0:   return 0.20
    if matches <= 2:   return 0.55
    if matches <= 5:   return 0.75
    return 0.90


def _trigrams(text: str) -> frozenset[str]:
    """Character trigrams of a normalised text string."""
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return frozenset(t[i:i+3] for i in range(len(t) - 2))


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def novelty_factors(signals: list[dict]) -> list[float]:
    """
    Compute novelty factor for every signal in the batch simultaneously.

    For each signal, novelty = 1 - max_similarity_to_any_other_signal.
    Similarity is Jaccard on character trigrams of the content.

    Inversion logic:
      - Unique story (no similar signals)        -> novelty ~ 1.0
      - Covered by 3 sources at Jaccard 0.60     -> novelty ~ 0.40
      - Covered by 8 sources at Jaccard 0.75     -> novelty ~ 0.25

    This is the core mathematical argument:
      Broad coverage = consensus = low alpha.
      Narrow coverage = potentially non-consensus = high alpha.
    """
    n = len(signals)
    if n == 0:
        return []
    if n == 1:
        return [1.0]

    grams = [_trigrams(s.get("content", "")) for s in signals]
    factors: list[float] = []

    for i in range(n):
        max_sim = 0.0
        for j in range(n):
            if i == j:
                continue
            sim = _jaccard(grams[i], grams[j])
            if sim > max_sim:
                max_sim = sim
                if max_sim >= NOVELTY_CLUSTER_THRESHOLD:
                    break   # early exit once we know it's a duplicate cluster
        factors.append(max(MIN_SCORE, 1.0 - max_sim))

    return factors


# ====================================================================
# Composite scorer
# ====================================================================

class SignalScorer:
    """
    Scores a batch of raw signal dicts and returns them ranked.

    Usage:
        scorer  = SignalScorer(registry)
        scored  = scorer.score_batch(signals)
        # Optional: enable causal orthogonality scoring
        scorer  = SignalScorer(registry, engine=engine)
        scored  = scorer.score_batch(signals)
    """

    def __init__(
        self,
        registry: "EntityRegistry",
        *,
        engine: "Optional[OntologyEngine]" = None,
    ) -> None:
        self._registry = registry
        self._engine   = engine
        # Pre-compute causal coverage profiles if engine available
        self._coverage_profiles: list = []
        self._core_chains: list = []
        if engine is not None:
            self._build_coverage_state()

    def _build_coverage_state(self) -> None:
        """Identify the core causal chains to track."""
        from renzero_brain.core.namespace import individual_iri
        # Core chains: the ones most relevant to daily signals
        pairs = [
            ("hardware", "cowos",        "hardware", "nvidia-h200"),
            ("hardware", "cowos",        "hardware", "nvidia-b200"),
            ("hardware", "hbm3e",        "hardware", "nvidia-h200"),
            ("hardware", "nvidia-h200",  "company",  "anthropic"),
            ("hardware", "nvidia-h200",  "company",  "openai"),
            ("regulation", "us-ear",     "company",  "smic"),
            ("regulation", "entity-list","company",  "yangtze-memory"),
            ("company",   "tsmc",        "hardware", "cowos"),
        ]
        self._core_chains = [
            (individual_iri(ka, ia), individual_iri(kb, ib))
            for ka, ia, kb, ib in pairs
        ]

    def _causal_orthogonality(
        self, signal: dict, existing_batch: list[dict],
    ) -> float:
        """
        Compute causal orthogonality for a signal given existing batch.
        Returns 0.60 (neutral) if engine not available.
        """
        if self._engine is None:
            return 0.60

        try:
            from renzero_brain.query.causal_signal_design import MeasurementGapAnalyzer
            analyzer  = MeasurementGapAnalyzer(self._engine, self._registry)
            profiles  = analyzer.analyze_batch(existing_batch, self._core_chains)
            gain      = analyzer.orthogonal_gain_score(signal, self._core_chains, profiles)
            return max(0.10, gain)
        except Exception:
            return 0.60

    def score_batch(
        self,
        signals: list[dict],
        *,
        include_causal: bool = True,
    ) -> list[dict]:
        """
        Attach a '_relevance_score' key to each signal and return them
        sorted by score descending. Does not mutate the originals.

        include_causal: whether to compute the causal orthogonality dimension.
        Slightly slower when engine is attached; set False for tests that don't need it.
        """
        if not signals:
            return []

        nov_factors = novelty_factors(signals)

        scored = []
        for sig, nov in zip(signals, nov_factors):
            r   = recency_weight(sig.get("timestamp"))
            rel = float(sig.get("reliability", 0.60))
            ea  = entity_alignment(sig.get("content", ""), self._registry)
            co  = (
                self._causal_orthogonality(sig, [s for s in signals if s != sig])
                if (include_causal and self._engine is not None)
                else 0.60
            )
            composite = r * rel * ea * nov * co

            scored.append({
                **sig,
                "_relevance_score": round(composite, 4),
                "_score_breakdown": {
                    "recency":              round(r,   3),
                    "source_reliability":   round(rel, 3),
                    "entity_alignment":     round(ea,  3),
                    "novelty":              round(nov, 3),
                    "causal_orthogonality": round(co,  3),
                },
            })

        scored.sort(key=lambda s: s["_relevance_score"], reverse=True)
        return scored

    def top_for_layer(
        self,
        signals: list[dict],
        layer_id: str,
        *,
        k: int = MAX_SIGNALS_PER_LAYER,
        min_score: float = 0.02,
    ) -> list[dict]:
        """
        Score all signals tagged for a layer, filter by min_score,
        return the top-k by composite relevance.
        """
        layer_signals = [
            s for s in signals
            if layer_id in s.get("layer_tags", [])
        ]
        scored = self.score_batch(layer_signals)
        filtered = [s for s in scored if s["_relevance_score"] >= min_score]
        return filtered[:k]

    def coverage_clusters(
        self, signals: list[dict]
    ) -> list[list[dict]]:
        """
        Group signals that cover the same story (Jaccard >= threshold).
        Returns a list of clusters; each cluster is a list of signals.
        Used for the 'consensus coverage' diagnostic in the health report.
        """
        if not signals:
            return []

        grams  = [_trigrams(s.get("content", "")) for s in signals]
        n      = len(signals)
        parent = list(range(n))   # union-find

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            parent[find(x)] = find(y)

        for i in range(n):
            for j in range(i + 1, n):
                if _jaccard(grams[i], grams[j]) >= NOVELTY_CLUSTER_THRESHOLD:
                    union(i, j)

        # collect
        cluster_map: dict[int, list[dict]] = {}
        for i, sig in enumerate(signals):
            root = find(i)
            cluster_map.setdefault(root, []).append(sig)

        return sorted(cluster_map.values(), key=len, reverse=True)

    def consensus_summary(self, signals: list[dict]) -> dict:
        """
        High-level summary: how much of today's signal batch is already
        consensus (covered by multiple sources)?

        Returns:
          {
            "total_signals":       int,
            "unique_stories":      int,   -- distinct story clusters
            "consensus_stories":   int,   -- covered by 2+ sources
            "consensus_fraction":  float, -- 0.0-1.0
            "lone_signals":        int,   -- covered by exactly 1 source
            "lone_fraction":       float, -- potentially non-consensus
          }
        """
        clusters = self.coverage_clusters(signals)
        consensus = sum(1 for c in clusters if len(c) >= 2)
        lone      = sum(1 for c in clusters if len(c) == 1)
        total     = len(signals)
        return {
            "total_signals":      total,
            "unique_stories":     len(clusters),
            "consensus_stories":  consensus,
            "consensus_fraction": consensus / len(clusters) if clusters else 0.0,
            "lone_signals":       lone,
            "lone_fraction":      lone / len(clusters) if clusters else 0.0,
        }
