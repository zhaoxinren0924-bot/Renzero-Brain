"""
Causal Signal Design -- orthogonal information gain for causal chains.

Core question: given what we already know about a causal chain,
what TYPE of new signal would reduce our uncertainty the most?

Information-theoretic framing:
    I(S_new; chain | S_existing) = H(chain | S_existing) - H(chain | S_existing, S_new)

This is high when S_new measures a causal node NOT covered by existing signals.

Five signal types, ordered by typical scarcity and gain:

    CAUSE          Measures the source entity directly
    MECHANISM      Measures the transmission process A->B
    INDEPENDENT_EFFECT  Measures effect through independent channel
    INVALIDATION   Measures conditions that would BREAK the causal link
    COUNTERFACTUAL Measures whether an alternative path exists

Typical signal distribution in news media:
    EFFECT:        ~70% (lead times, prices, announcements)
    CAUSE:         ~20% (production data, capacity announcements)
    MECHANISM:     ~5%  (allocation ratios, yield data, technical specs)
    INVALIDATION:  ~4%  (alternative supplier news, bypass announcements)
    COUNTERFACTUAL: ~1%  (practically never covered by mainstream media)

Design implication:
    The system should ACTIVELY SEEK mechanism, invalidation, and
    counterfactual signals. These are the rarest and most valuable.
    Standard RSS feeds almost never surface them. Specialist sources
    (SemiAnalysis, supply chain consultants, regulatory filings) do.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional

from rdflib import URIRef

from renzero_brain.core.namespace        import relation_iri
from renzero_brain.query.causal_reasoning import CausalChainAnalyzer, _read_edge_metadata

if TYPE_CHECKING:
    from renzero_brain.core.engine          import OntologyEngine
    from renzero_brain.bridge.entity_registry import EntityRegistry

_log = logging.getLogger(__name__)

_CAUSES = relation_iri("causes")


# ====================================================================
# Signal types and measurement roles
# ====================================================================

class CausalNodeType(str, Enum):
    CAUSE               = "CAUSE"           # measures the source entity
    MECHANISM           = "MECHANISM"       # measures the A->B transmission process
    INDEPENDENT_EFFECT  = "INDEPENDENT_EFFECT"  # measures effect via different channel
    INVALIDATION        = "INVALIDATION"    # checks if chain conditions still hold
    COUNTERFACTUAL      = "COUNTERFACTUAL"  # measures alternative path
    AMBIENT             = "AMBIENT"         # does not map to a specific causal node


# Relative orthogonality weight: how much conditional information gain
# each type provides, averaged over typical existing signal distributions.
# MECHANISM, INVALIDATION, COUNTERFACTUAL are rare and thus most valuable.
_NODE_TYPE_ORTHOGONALITY_WEIGHT: dict[CausalNodeType, float] = {
    CausalNodeType.CAUSE:              0.65,
    CausalNodeType.MECHANISM:          0.90,
    CausalNodeType.INDEPENDENT_EFFECT: 0.35,
    CausalNodeType.INVALIDATION:       0.95,
    CausalNodeType.COUNTERFACTUAL:     0.85,
    CausalNodeType.AMBIENT:            0.20,
}


@dataclass
class SignalCausalRole:
    """Classification of a signal's role in a specific causal chain."""
    signal_id:         str
    chain_source:      URIRef
    chain_target:      URIRef
    node_type:         CausalNodeType
    measured_node:     Optional[URIRef]    # which node in the chain this signal measures
    confidence:        float               # 0-1: how confident are we in this classification
    orthogonality_score: float             # estimated conditional information gain

    def description(self) -> str:
        src  = str(self.chain_source).split("/")[-1]
        tgt  = str(self.chain_target).split("/")[-1]
        node = str(self.measured_node).split("/")[-1] if self.measured_node else "unknown"
        return (
            f"{self.signal_id} -> {self.node_type.value} on chain {src}-->{tgt} "
            f"(measures: {node}, orthogonality: {self.orthogonality_score:.2f})"
        )


# ====================================================================
# Coverage profile for a causal chain
# ====================================================================

@dataclass
class CausalCoverageProfile:
    """
    What types of signals currently cover a given causal chain?
    Where are the measurement gaps?
    """
    chain_source:       URIRef
    chain_target:       URIRef
    chain_nodes:        list[URIRef]

    # Count of signals per type in recent batch
    type_counts: dict[CausalNodeType, int] = field(
        default_factory=lambda: defaultdict(int))

    # Orthogonality-weighted coverage score per type (0-1)
    type_coverage: dict[CausalNodeType, float] = field(
        default_factory=lambda: defaultdict(float))

    def dominant_type(self) -> CausalNodeType:
        """The signal type most over-represented in current coverage."""
        if not self.type_counts:
            return CausalNodeType.AMBIENT
        return max(self.type_counts, key=lambda t: self.type_counts[t])

    def coverage_gaps(self) -> list[CausalNodeType]:
        """Types with zero or minimal coverage -- highest priority for new signals."""
        all_types = [
            CausalNodeType.CAUSE,
            CausalNodeType.MECHANISM,
            CausalNodeType.INVALIDATION,
            CausalNodeType.COUNTERFACTUAL,
        ]
        return [t for t in all_types if self.type_counts.get(t, 0) == 0]

    def marginal_gain_of_type(self, node_type: CausalNodeType) -> float:
        """
        Estimated marginal information gain of adding one more signal of this type.
        Diminishing returns: each additional signal of the same type adds less.
        """
        base_weight = _NODE_TYPE_ORTHOGONALITY_WEIGHT[node_type]
        existing    = self.type_counts.get(node_type, 0)

        # Logarithmic diminishing returns: gain halves with each doubling
        # of existing signals of this type
        if existing == 0:
            return base_weight
        return base_weight / (1.0 + 0.5 * existing)

    def highest_gain_type(self) -> CausalNodeType:
        """The type of signal that would provide the most marginal gain."""
        all_types = [t for t in CausalNodeType if t != CausalNodeType.AMBIENT]
        return max(all_types, key=self.marginal_gain_of_type)

    def summary(self) -> str:
        src = str(self.chain_source).split("/")[-1]
        tgt = str(self.chain_target).split("/")[-1]
        lines = [f"Coverage: {src} -> {tgt}"]
        for nt in [CausalNodeType.CAUSE, CausalNodeType.MECHANISM,
                   CausalNodeType.INDEPENDENT_EFFECT, CausalNodeType.INVALIDATION,
                   CausalNodeType.COUNTERFACTUAL]:
            count = self.type_counts.get(nt, 0)
            gain  = self.marginal_gain_of_type(nt)
            lines.append(f"  {nt.value:22s} count={count:2d}  next_gain={gain:.2f}")
        gaps = self.coverage_gaps()
        if gaps:
            lines.append(f"  GAPS (zero coverage): {[g.value for g in gaps]}")
        lines.append(f"  HIGHEST PRIORITY: {self.highest_gain_type().value}")
        return "\n".join(lines)


# ====================================================================
# Signal classifier: which causal node does this signal measure?
# ====================================================================

class CausalSignalClassifier:
    """
    Classifies incoming signals by their role in known causal chains.

    Classification is keyword-based (fast, no LLM) with optional
    entity-registry enrichment. For production, supplement with
    an LLM-based classifier for ambiguous cases.
    """

    # Keywords that suggest each node type
    _MECHANISM_KEYWORDS = [
        "yield", "allocation", "utilization", "wafer output", "throughput",
        "process", "packaging", "interposer", "capacity utilization",
        "ramp", "production rate", "fab output", "line usage",
        "产能利用率", "良率", "出货量", "封装工艺",
    ]
    _INVALIDATION_KEYWORDS = [
        "alternative", "replacement", "substitute", "bypass", "workaround",
        "qualified", "approved alternative", "second source", "pivot",
        "license", "exemption", "waiver", "carve-out",
        "替代", "备选", "豁免", "绕过", "认证通过",
    ]
    _COUNTERFACTUAL_KEYWORDS = [
        "if not", "without", "instead", "alternative path",
        "circumvent", "independent", "domestic equivalent",
        "不依赖", "绕开", "独立方案",
    ]
    _UPSTREAM_KEYWORDS = [
        "production", "output", "capacity", "supply", "manufacturing",
        "shipment", "volume", "wafer", "fab", "foundry",
        "生产", "产能", "供应", "晶圆", "出货",
    ]

    def __init__(
        self,
        engine: "OntologyEngine",
        registry: "EntityRegistry",
    ) -> None:
        self._engine   = engine
        self._registry = registry

    def classify(
        self,
        signal: dict,
        chain_source: URIRef,
        chain_target: URIRef,
        chain_nodes: list[URIRef],
    ) -> SignalCausalRole:
        """
        Classify a signal's role in the given causal chain.
        Returns a SignalCausalRole with node_type and orthogonality_score.
        """
        content = signal.get("content", "").lower()
        sig_id  = signal.get("signal_id", "?")

        # Check which known entities from the chain the signal mentions
        mentioned_chain_nodes = self._find_mentioned_nodes(content, chain_nodes)

        # Classify by content patterns and mentioned nodes
        node_type, measured_node = self._infer_node_type(
            content, mentioned_chain_nodes, chain_source, chain_target, chain_nodes,
        )

        base_ortho  = _NODE_TYPE_ORTHOGONALITY_WEIGHT[node_type]
        # Boost if the signal mentions upstream (cause) nodes specifically
        if measured_node == chain_source:
            base_ortho = max(base_ortho, 0.70)

        return SignalCausalRole(
            signal_id=sig_id,
            chain_source=chain_source,
            chain_target=chain_target,
            node_type=node_type,
            measured_node=measured_node,
            confidence=0.65,   # heuristic; LLM-based would be higher
            orthogonality_score=round(base_ortho, 3),
        )

    def _find_mentioned_nodes(
        self, content: str, chain_nodes: list[URIRef],
    ) -> list[URIRef]:
        """Check which chain nodes are mentioned in the signal content."""
        mentioned = []
        for node_iri in chain_nodes:
            node_key = str(node_iri).split("/")[-1].lower().replace("-", " ")
            # Check all known aliases for this entity
            for alias_key, alias_iri in self._registry._iri_by_key.items():
                if alias_iri == node_iri and alias_key in content:
                    mentioned.append(node_iri)
                    break
        return mentioned

    def _infer_node_type(
        self,
        content: str,
        mentioned_nodes: list[URIRef],
        source: URIRef,
        target: URIRef,
        chain_nodes: list[URIRef],
    ) -> tuple[CausalNodeType, Optional[URIRef]]:
        """Infer the causal node type from content keywords and entity mentions."""

        # Invalidation: signals about alternatives or bypasses (highest priority check)
        if self._any_keyword(content, self._INVALIDATION_KEYWORDS):
            # An invalidation signal measures the source entity's substitutability
            return CausalNodeType.INVALIDATION, source

        # Counterfactual: signals about alternative paths
        if self._any_keyword(content, self._COUNTERFACTUAL_KEYWORDS):
            return CausalNodeType.COUNTERFACTUAL, None

        # Mechanism: signals about the production/transmission process itself
        if self._any_keyword(content, self._MECHANISM_KEYWORDS):
            # Mechanism signals are about the source entity's process
            if source in mentioned_nodes:
                return CausalNodeType.MECHANISM, source
            return CausalNodeType.MECHANISM, None

        # If signal mentions source entity with upstream keywords -> Cause
        if source in mentioned_nodes and self._any_keyword(content, self._UPSTREAM_KEYWORDS):
            return CausalNodeType.CAUSE, source

        # If signal mentions intermediate/target nodes -> Effect
        if target in mentioned_nodes:
            return CausalNodeType.INDEPENDENT_EFFECT, target
        if any(n in mentioned_nodes for n in chain_nodes if n != source):
            return CausalNodeType.INDEPENDENT_EFFECT, mentioned_nodes[0]

        return CausalNodeType.AMBIENT, None

    @staticmethod
    def _any_keyword(content: str, keywords: list[str]) -> bool:
        return any(kw in content for kw in keywords)


# ====================================================================
# Measurement gap analyzer
# ====================================================================

class MeasurementGapAnalyzer:
    """
    Given a batch of signals and a set of causal chains,
    computes coverage profiles and identifies measurement gaps.

    The primary output is a ranked list of "what signal types would
    provide the most orthogonal information gain right now?"
    """

    def __init__(
        self,
        engine: "OntologyEngine",
        registry: "EntityRegistry",
    ) -> None:
        self._engine     = engine
        self._registry   = registry
        self._classifier = CausalSignalClassifier(engine, registry)
        self._analyzer   = CausalChainAnalyzer(engine)

    def analyze_batch(
        self,
        signals: list[dict],
        chains: list[tuple[URIRef, URIRef]],
    ) -> list[CausalCoverageProfile]:
        """
        For each causal chain, build a coverage profile from the signal batch.
        Returns profiles sorted by severity of measurement gap.
        """
        profiles: list[CausalCoverageProfile] = []

        for source, target in chains:
            analysis = self._analyzer.analyze(source, target)
            if not analysis.all_paths:
                continue
            chain_nodes = list(analysis.strongest_path.nodes) if analysis.strongest_path else [source, target]

            profile = CausalCoverageProfile(
                chain_source=source,
                chain_target=target,
                chain_nodes=chain_nodes,
            )

            for sig in signals:
                role = self._classifier.classify(sig, source, target, chain_nodes)
                if role.node_type != CausalNodeType.AMBIENT:
                    profile.type_counts[role.node_type] += 1
                    # Running max orthogonality coverage per type
                    profile.type_coverage[role.node_type] = max(
                        profile.type_coverage.get(role.node_type, 0),
                        role.orthogonality_score,
                    )

            profiles.append(profile)

        # Sort: chains with most measurement gaps first
        profiles.sort(key=lambda p: len(p.coverage_gaps()), reverse=True)
        return profiles

    def orthogonal_gain_score(
        self,
        signal: dict,
        chains: list[tuple[URIRef, URIRef]],
        existing_coverage: list[CausalCoverageProfile],
    ) -> float:
        """
        Score a single signal's orthogonal causal information gain
        given the current coverage profiles.

        This is the 5th dimension in the signal scoring formula:
            total_score = recency * reliability * entity_alignment * novelty * causal_orthogonality
        """
        if not chains:
            return 0.50   # no chains to evaluate against

        max_gain = 0.0
        coverage_by_chain = {
            (p.chain_source, p.chain_target): p
            for p in existing_coverage
        }

        for source, target in chains:
            analysis = self._analyzer.analyze(source, target)
            if not analysis.all_paths:
                continue
            chain_nodes = (
                list(analysis.strongest_path.nodes)
                if analysis.strongest_path else [source, target]
            )
            role    = self._classifier.classify(signal, source, target, chain_nodes)
            profile = coverage_by_chain.get((source, target))

            if profile is None:
                # No existing coverage -- any measurement has high gain
                gain = _NODE_TYPE_ORTHOGONALITY_WEIGHT.get(role.node_type, 0.50)
            else:
                gain = profile.marginal_gain_of_type(role.node_type)

            max_gain = max(max_gain, gain)

        return round(max_gain, 4)

    def gap_report(
        self,
        profiles: list[CausalCoverageProfile],
    ) -> str:
        """
        Human-readable report of measurement gaps across all chains.
        Used in daily reports and health dashboards.
        """
        if not profiles:
            return "No causal chains analyzed."

        lines = ["=== Causal Measurement Gap Report ===\n"]
        for profile in profiles:
            gaps = profile.coverage_gaps()
            src  = str(profile.chain_source).split("/")[-1]
            tgt  = str(profile.chain_target).split("/")[-1]
            lines.append(f"Chain: {src} --> {tgt}")
            if not gaps:
                lines.append("  Coverage: adequate across all measurement types")
            else:
                lines.append(f"  MISSING measurement types: {[g.value for g in gaps]}")
                best = profile.highest_gain_type()
                lines.append(f"  Highest-gain next signal type: {best.value}")
                lines.append(f"  Marginal gain if acquired: {profile.marginal_gain_of_type(best):.2f}")
            lines.append("")

        # Summary recommendations
        all_gaps: dict[CausalNodeType, int] = defaultdict(int)
        for p in profiles:
            for g in p.coverage_gaps():
                all_gaps[g] += 1

        if all_gaps:
            lines.append("Priority signal types missing across ALL chains:")
            for nt, count in sorted(all_gaps.items(), key=lambda x: -x[1]):
                lines.append(f"  {nt.value}: missing from {count} chain(s)")

        return "\n".join(lines)


# ====================================================================
# Signal source recommendations: what sources fill which gap types
# ====================================================================

# Map from node type to recommended signal sources (ranked by value)
SIGNAL_SOURCE_RECOMMENDATIONS: dict[CausalNodeType, list[dict]] = {

    CausalNodeType.MECHANISM: [
        {
            "source": "SemiAnalysis",
            "url": "https://www.semianalysis.com/feed",
            "why": "Publishes CoWoS allocation ratios, TSMC capacity utilization, "
                   "packaging yield data -- true mechanism measurements unavailable elsewhere",
            "example": "CoWoS-L utilization at 96%, with NVIDIA taking 78% allocation"
        },
        {
            "source": "Semiconductor Engineering",
            "url": "https://semiengineering.com/feed/",
            "why": "Technical process articles: HBM3e yield rates, "
                   "CoWoS interposer dimensions, packaging process changes",
            "example": "HBM3e yield improvements: from 72% to 84% at SK Hynix Icheon"
        },
        {
            "source": "Supply chain consultants (primary research)",
            "url": None,
            "why": "Channel checks on packaging line utilization and lead time drivers",
            "example": "TSMC CoWoS booking windows extended to 18 months from 12"
        },
    ],

    CausalNodeType.INVALIDATION: [
        {
            "source": "Nikkei Asia",
            "url": "https://asia.nikkei.com/rss/feed/tnews",
            "why": "Reports on Samsung/Intel foundry qualification progress, "
                   "alternative packaging approvals by NVIDIA",
            "example": "Samsung SoIC passes NVIDIA's board-level qualification for GB200"
        },
        {
            "source": "Digitimes",
            "url": "https://www.digitimes.com/rss/rss.asp",
            "why": "Taiwan supply chain: when TSMC CoWoS alternatives emerge, "
                   "it appears first in Digitimes' supply chain coverage",
            "example": "NVIDIA exploring OSAT partners for CoWoS-R alternative"
        },
        {
            "source": "BIS Federal Register",
            "url": "https://www.federalregister.gov/api/v1/articles.rss?conditions%5Bagencies%5D%5B%5D=industry-and-security-bureau",
            "why": "Export license approvals and exemptions invalidate causal chains "
                   "built on export control assumptions",
            "example": "Commerce grants license for ASML EUV to non-entity-listed entity"
        },
    ],

    CausalNodeType.COUNTERFACTUAL: [
        {
            "source": "IEEE Spectrum",
            "url": "https://spectrum.ieee.org/feeds/feed.rss",
            "why": "Technical coverage of emerging packaging alternatives "
                   "(UCIe, silicon photonics interconnect, 2.5D alternatives)",
            "example": "UCIe interconnect enables chiplet integration without CoWoS interposer"
        },
        {
            "source": "Interconnects.ai",
            "url": "https://interconnects.ai/feed",
            "why": "AI infrastructure alternative paths: when labs use TPU/Trainium "
                   "instead of H200, the CoWoS->AI_lab causal chain is bypassed",
            "example": "Anthropic shifting 30% of training workloads to Google TPU v5p"
        },
    ],

    CausalNodeType.CAUSE: [
        {
            "source": "TSMC Investor Relations",
            "url": "https://investor.tsmc.com/news-releases.xml",
            "why": "Direct TSMC production guidance is the primary CAUSE measurement "
                   "for CoWoS and advanced node supply",
            "example": "TSMC Q2 guidance: CoWoS capacity +25% YoY, N3 utilization 91%"
        },
        {
            "source": "SK Hynix IR",
            "url": "https://investor.skhynix.com/news-releases.xml",
            "why": "HBM capacity and yield guidance directly measures the cause "
                   "of HBM3e supply constraints",
            "example": "SK Hynix HBM3e output: 300K units/month by Q3 2026"
        },
    ],
}


def recommend_signals_for_gap(
    gap_type: CausalNodeType,
    max_sources: int = 3,
) -> list[dict]:
    """Return recommended signal sources for a given gap type."""
    return SIGNAL_SOURCE_RECOMMENDATIONS.get(gap_type, [])[:max_sources]
