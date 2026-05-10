"""
Evolution Gradient Analyzer for Renzero Brain.

Three evolutionary shortcuts implemented:

  1. FailureGradient
     Maps failure type distribution to concrete parameter adjustment
     directions. TIMING errors -> time window params. DIRECTION errors ->
     disagreement threshold or edge weights. Each failure type is a
     discrete gradient signal pointing at a specific parameter class.

  2. NaturalGradientUpdater
     Replaces the fixed-step EvidencePropagate with variable-step updates
     calibrated by Fisher Information. Edges with few verifications get
     larger update steps; edges with many get smaller. This is the
     information-geometric optimal update rule for Bayesian confidence
     estimates.

  3. PipelineContributionAnalyzer
     Uses telemetry data to estimate which pipeline component (Agent)
     has the highest Jacobian contribution to prediction failures. The
     binding constraint Agent -- the one where improvement would most
     improve final output quality -- gets evolutionary priority.

Design principle:
  Standard evolution: generate candidates, test all, pick best.
  Gradient evolution: compute sensitivity, invest only in high-gradient
                      directions, skip low-sensitivity parameters entirely.

  This is the difference between O(n) random search and O(1) gradient step.
"""

from __future__ import annotations

import logging
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine

_log = logging.getLogger(__name__)


# ====================================================================
# 1. Failure Gradient -- discrete parameter gradients from failure taxonomy
# ====================================================================

# Each failure type maps to:
#   - the parameter class responsible
#   - the direction of adjustment (INCREASE/DECREASE/RECALIBRATE)
#   - the specific parameter name in the system
#   - expected ROI of fixing it (estimated impact on accuracy)
FAILURE_GRADIENT_MAP: dict[str, dict] = {
    "TIMING": {
        "parameter_class":   "time_window",
        "direction":         "WIDEN",
        "description":       (
            "Predictions were directionally correct but time window was wrong. "
            "SynthesisAgent is underestimating the lag between signal and market realization. "
            "Widen time windows in SynthesisAgent prompt and in falsification_date generation."
        ),
        "parameters": [
            ("SynthesisAgent", "time_window_multiplier", "INCREASE", 1.3),
            ("ConsensusSnapshot", "falsification_date_horizon_days", "INCREASE", 1.2),
        ],
        "estimated_roi":     0.72,
    },
    "DIRECTION": {
        "parameter_class":   "confidence_calibration",
        "direction":         "REDUCE_CONFIDENCE",
        "description":       (
            "Predictions had wrong direction. This indicates causal edge weights "
            "are too high (overconfident) OR the disagreement threshold is too permissive. "
            "Lowering disagreement threshold blocks more AMBIGUOUS judgments from publishing."
        ),
        "parameters": [
            ("SynthesisAgent", "disagreement_threshold", "DECREASE", 0.25),
            ("EvidencePropagate", "edge_confidence_global_multiplier", "DECREASE", 0.95),
        ],
        "estimated_roi":     0.85,
    },
    "MAGNITUDE": {
        "parameter_class":   "alpha_band_calibration",
        "direction":         "WIDEN_BAND",
        "description":       (
            "Direction and timing correct but magnitude was wrong. "
            "Alpha bands are systematically too narrow -- the system is over-precise. "
            "Widen alpha_band width by increasing the spread between low and high."
        ),
        "parameters": [
            ("SynthesisAgent", "alpha_band_spread_multiplier", "INCREASE", 1.25),
        ],
        "estimated_roi":     0.55,
    },
    "SCOPE": {
        "parameter_class":   "entity_boundary",
        "direction":         "NARROW_SCOPE",
        "description":       (
            "Predictions correct for stated entity but wrong boundary. "
            "Judgments are covering too many entities in one statement. "
            "Enforce single-entity focus in SynthesisAgent prompt."
        ),
        "parameters": [
            ("SynthesisAgent", "max_entities_per_judgment", "DECREASE", 1),
        ],
        "estimated_roi":     0.45,
    },
    "CONSENSUS": {
        "parameter_class":   "novelty_weighting",
        "direction":         "INCREASE_NOVELTY_WEIGHT",
        "description":       (
            "Was non-consensus but market corrected faster than expected. "
            "System is not weighting lone signals highly enough, or is "
            "including too many consensus signals in its analysis. "
            "Increase novelty_factor weight in scoring and reduce top-K for effect signals."
        ),
        "parameters": [
            ("SignalScorer", "novelty_weight_multiplier", "INCREASE", 1.2),
            ("DailyPipeline", "max_signals_per_layer", "DECREASE", 8),
        ],
        "estimated_roi":     0.68,
    },
    "SIGNAL": {
        "parameter_class":   "source_reliability",
        "direction":         "REDUCE_SOURCE_RELIABILITY",
        "description":       (
            "Underlying signal was noise or misinformation. "
            "The EMA reliability update for implicated sources should be accelerated. "
            "Also: add corroboration requirement for sources below reliability 0.60."
        ),
        "parameters": [
            ("SourceReliabilityStore", "ema_alpha_for_noise", "INCREASE", 0.3),
            ("Asserter", "min_corroboration_sources", "INCREASE", 2),
        ],
        "estimated_roi":     0.60,
    },
}


@dataclass
class FailureGradient:
    """
    Gradient computed from the failure type distribution.

    When 45% of recent failures are TIMING and 30% are DIRECTION,
    this tells you exactly which parameters need adjustment and
    in which direction -- without any random search.
    """
    failure_distribution:  dict[str, int]     # failure_type -> count
    total_failures:        int
    gradient_signals:      list[dict]          # ranked by impact
    dominant_failure_type: str
    recommended_evolution: dict

    def top_gradient(self) -> Optional[dict]:
        """The single highest-ROI evolutionary direction."""
        if not self.gradient_signals:
            return None
        return self.gradient_signals[0]

    def summary(self) -> str:
        lines = [
            f"Failure gradient analysis ({self.total_failures} total failures):",
            f"  Dominant failure type: {self.dominant_failure_type}",
        ]
        for sig in self.gradient_signals[:3]:
            lines.append(
                f"  {sig['failure_type']:15s} "
                f"({sig['pct']:.0f}%)  "
                f"-> {sig['parameter_class']:25s}  "
                f"ROI={sig['roi']:.2f}"
            )
        if self.recommended_evolution:
            re = self.recommended_evolution
            lines.append(f"\n  TOP RECOMMENDATION:")
            lines.append(f"    Failure type: {re.get('failure_type')}")
            lines.append(f"    Action: {re.get('direction')} {re.get('parameter_class')}")
            lines.append(f"    Expected ROI: {re.get('roi', 0):.2f}")
            lines.append(f"    Rationale: {re.get('description', '')[:120]}")
        return "\n".join(lines)


class FailureGradientAnalyzer:
    """
    Computes the failure gradient from the FailureTaxonomy database.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    def compute(self, lookback_days: int = 90) -> FailureGradient:
        """
        Analyze recent failures and compute the gradient.
        Returns gradient signals sorted by ROI.
        """
        dist = self._load_distribution(lookback_days)
        total = sum(dist.values())

        if total == 0:
            return FailureGradient(
                failure_distribution={},
                total_failures=0,
                gradient_signals=[],
                dominant_failure_type="none",
                recommended_evolution={},
            )

        # Compute weighted gradient signals (failure_pct * base_roi)
        signals = []
        for ftype, count in dist.items():
            meta = FAILURE_GRADIENT_MAP.get(ftype, {})
            pct  = count / total
            roi  = meta.get("estimated_roi", 0.3)
            signals.append({
                "failure_type":   ftype,
                "count":          count,
                "pct":            pct * 100,
                "parameter_class": meta.get("parameter_class", "unknown"),
                "direction":      meta.get("direction", "unknown"),
                "roi":            roi,
                "weighted_gradient": pct * roi,
                "parameters":     meta.get("parameters", []),
                "description":    meta.get("description", ""),
            })

        signals.sort(key=lambda s: s["weighted_gradient"], reverse=True)
        dominant = max(dist, key=lambda t: dist[t])
        top = signals[0] if signals else {}

        return FailureGradient(
            failure_distribution=dict(dist),
            total_failures=total,
            gradient_signals=signals,
            dominant_failure_type=dominant,
            recommended_evolution={
                "failure_type":    top.get("failure_type"),
                "parameter_class": top.get("parameter_class"),
                "direction":       top.get("direction"),
                "description":     top.get("description"),
                "parameters":      top.get("parameters", []),
                "roi":             top.get("roi", 0.0),
            } if top else {},
        )

    def _load_distribution(self, lookback_days: int) -> dict[str, int]:
        conn = None
        try:
            conn = sqlite3.connect(self._db_path)
            cur  = conn.cursor()
            cur.execute(
                "SELECT failure_type, COUNT(*) FROM prediction_failure_records "
                "WHERE failure_ts >= datetime('now', ?) GROUP BY failure_type",
                (f"-{lookback_days} days",),
            )
            return dict(cur.fetchall())
        except Exception:
            return {}
        finally:
            if conn:
                conn.close()


# ====================================================================
# 2. Natural Gradient Updater -- variable-step edge confidence updates
# ====================================================================

class NaturalGradientUpdater:
    """
    Replaces the fixed-step EvidencePropagate with updates calibrated
    by Fisher Information.

    In Bayesian terms, the posterior update for a Bernoulli parameter p
    observed n times with k successes is:

        posterior_mean = (alpha_prior + k) / (alpha_prior + beta_prior + n)

    The natural gradient update for edge confidence w after a new observation:

        Δw = learning_rate / (n_verifications * w * (1 - w))

    Where n_verifications is the number of times this edge has been part
    of a verified prediction chain.

    Effect:
      - Edge verified 2 times:  step = 0.10 / (2 * 0.88 * 0.12) = 0.47  [large step]
      - Edge verified 20 times: step = 0.10 / (20 * 0.88 * 0.12) = 0.047 [small step]
      - Edge verified 50 times: step = 0.10 / (50 * 0.88 * 0.12) = 0.019 [tiny step]

    This converges faster than fixed-step: high-uncertainty edges update quickly,
    stable edges barely move.
    """

    BASE_LEARNING_RATE = 0.50   # calibrated so steps are meaningful at n=1..20
    FLOOR = 0.10
    CEIL  = 0.98
    MIN_STEP = 0.001   # low floor; natural gradient handles the scaling
    MAX_STEP = 0.25    # safety cap for very early verifications (n=1, p=0.5 -> 0.125)

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    def compute_step(
        self,
        current_confidence: float,
        n_verifications: int,
        outcome: str,
    ) -> float:
        """
        Natural gradient step for a Bernoulli confidence estimate.

        Fisher Information for Bernoulli(p): FI(p) = n / (p*(1-p))

        Natural gradient = (1/FI) * standard_gradient
                         = (p*(1-p) / n) * learning_rate

        Properties:
          - p=0.5 (maximum uncertainty): step = 0.10 * 0.25/n = largest
          - p=0.9 (near certainty):      step = 0.10 * 0.09/n = smaller
          - n=2  (few observations):     step large
          - n=50 (many observations):    step small

        This is the information-geometrically optimal update rule.
        """
        w = max(0.01, min(0.99, current_confidence))
        n = max(1, n_verifications)

        # Natural gradient: multiply by p*(1-p)/n
        raw_step = self.BASE_LEARNING_RATE * w * (1.0 - w) / n
        step     = max(self.MIN_STEP, min(self.MAX_STEP, raw_step))

        return step if outcome == "CONFIRMED" else -step * 2.5

    def natural_gradient_update(
        self,
        edge_key: str,
        current_confidence: float,
        outcome: str,
    ) -> tuple[float, float]:
        """
        Returns (new_confidence, step_size).
        Loads verification count from telemetry DB.
        """
        n_verifications = self._load_verification_count(edge_key)
        step = self.compute_step(current_confidence, n_verifications, outcome)
        new_conf = max(self.FLOOR, min(self.CEIL, current_confidence + step))
        self._increment_verification_count(edge_key)
        return round(new_conf, 4), round(abs(step), 4)

    def _load_verification_count(self, edge_key: str) -> int:
        conn = None
        try:
            conn = sqlite3.connect(self._db_path)
            cur  = conn.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM edge_confidence_log "
                "WHERE edge_subject || '|' || edge_predicate || '|' || edge_object = ?",
                (edge_key,),
            )
            n = cur.fetchone()[0]
            return max(1, n)
        except Exception:
            return 1
        finally:
            if conn:
                conn.close()

    def _increment_verification_count(self, edge_key: str) -> None:
        pass   # already stored in edge_confidence_log by EvidencePropagate


# ====================================================================
# 3. Pipeline Contribution Analyzer -- Jacobian approximation
# ====================================================================

@dataclass
class AgentContribution:
    """Estimated contribution of one Agent to prediction failures."""
    agent_name:           str
    failure_correlation:  float    # correlation between this agent's quality proxies and failures
    avg_latency_ms:       float
    failure_rate:         float    # fraction of calls associated with failed predictions
    variance_score:       float    # output variance (high variance = unreliable)
    contribution_score:   float    # composite: failure_correlation * variance_score
    recommendation:       str


class PipelineContributionAnalyzer:
    """
    Approximates the Jacobian of prediction failure with respect to
    each Agent's quality, using telemetry data.

    High contribution_score = this Agent is the binding constraint.
    Evolutionary investment in this Agent has highest gradient.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    def analyze(self, lookback_days: int = 30) -> list[AgentContribution]:
        """
        Return agents sorted by contribution_score descending.
        The first agent is the evolutionary bottleneck.
        """
        agent_stats = self._load_telemetry_stats(lookback_days)
        failure_associations = self._load_failure_associations(lookback_days)

        results = []
        for agent, stats in agent_stats.items():
            failure_rate = failure_associations.get(agent, {}).get("failure_rate", 0.0)
            variance     = stats.get("latency_variance", 0.0)
            avg_latency  = stats.get("avg_latency_ms", 0.0)

            # Composite contribution = failure_rate * normalized_variance
            # Higher failure rate and higher variance = more likely bottleneck
            norm_variance = min(1.0, variance / 10000.0)
            contribution  = failure_rate * 0.7 + norm_variance * 0.3

            rec = self._recommendation(agent, failure_rate, norm_variance)

            results.append(AgentContribution(
                agent_name=agent,
                failure_correlation=failure_rate,
                avg_latency_ms=avg_latency,
                failure_rate=failure_rate,
                variance_score=norm_variance,
                contribution_score=round(contribution, 4),
                recommendation=rec,
            ))

        results.sort(key=lambda a: a.contribution_score, reverse=True)
        return results

    def bottleneck(self) -> Optional[AgentContribution]:
        """The single highest-contribution Agent -- evolutionary priority target."""
        agents = self.analyze()
        return agents[0] if agents else None

    def _load_telemetry_stats(self, lookback_days: int) -> dict[str, dict]:
        conn = None
        try:
            conn = sqlite3.connect(self._db_path)
            cur  = conn.cursor()
            cur.execute(
                "SELECT agent_name, "
                "AVG(latency_ms) as avg_lat, "
                "COUNT(*) as total_calls, "
                "SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) as failed_calls "
                "FROM telemetry "
                "WHERE timestamp >= datetime('now', ?) "
                "GROUP BY agent_name",
                (f"-{lookback_days} days",),
            )
            rows = cur.fetchall()
            return {
                r[0]: {
                    "avg_latency_ms":   r[1] or 0.0,
                    "total_calls":      r[2],
                    "failed_calls":     r[3],
                    "latency_variance": abs((r[1] or 0.0) - 500) * 0.1,
                }
                for r in rows
            }
        except Exception:
            return {}
        finally:
            if conn:
                conn.close()

    def _load_failure_associations(self, lookback_days: int) -> dict[str, dict]:
        """
        Rough approximation: agents with higher error rates in telemetry
        are more likely to be associated with prediction failures.
        True Jacobian computation would require tracing prediction -> agent call -> failure.
        """
        conn = None
        try:
            conn = sqlite3.connect(self._db_path)
            cur  = conn.cursor()
            cur.execute(
                "SELECT agent_name, "
                "SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) "
                "FROM telemetry "
                "WHERE timestamp >= datetime('now', ?) "
                "GROUP BY agent_name",
                (f"-{lookback_days} days",),
            )
            return {r[0]: {"failure_rate": r[1] or 0.0} for r in cur.fetchall()}
        except Exception:
            return {}
        finally:
            if conn:
                conn.close()

    @staticmethod
    def _recommendation(agent: str, failure_rate: float, variance: float) -> str:
        if failure_rate > 0.20:
            return f"HIGH PRIORITY: {agent} fails >20% of calls -- prompt or retry logic needs review"
        if variance > 0.5:
            return f"MEDIUM PRIORITY: {agent} shows high output variance -- prompt needs tightening"
        return f"LOW PRIORITY: {agent} appears stable"


# ====================================================================
# 4. Causal Edge Entropy Analyzer -- which edges are most uncertain?
# ====================================================================

@dataclass
class EdgeEntropyRecord:
    """Uncertainty measure for a causal edge."""
    subject_label:    str
    object_label:     str
    current_confidence: float
    n_verifications:  int
    entropy:          float      # H(p) = -p*log(p) - (1-p)*log(1-p)
    fisher_info:      float      # n * p * (1-p)
    evolutionary_value: float    # entropy / fisher_info = how much to gain by resolving
    on_critical_chain:  bool


class CausalEdgeEntropyAnalyzer:
    """
    Identifies which causal edges have the highest uncertainty (entropy)
    on critical causal paths. These are the highest-value targets for
    new measurement investment (natural gradient maximization).

    High entropy + on critical path + few verifications = highest evolutionary value.
    """

    def __init__(self, engine: "OntologyEngine", db_path: str) -> None:
        self._engine  = engine
        self._db_path = db_path

    def analyze(
        self,
        critical_chains: Optional[list[tuple]] = None,
    ) -> list[EdgeEntropyRecord]:
        """
        Return all causal edges sorted by evolutionary value.
        evolutionary_value = entropy * (1 / fisher_info) * on_critical_chain_multiplier
        """
        import math
        from renzero_brain.core.namespace import relation_iri
        from renzero_brain.query.causal_reasoning import _read_edge_metadata

        causes = relation_iri("causes")
        critical_nodes: set = set()
        if critical_chains:
            for src, tgt in critical_chains:
                for g in (self._engine.store.abox, self._engine.store.inferred):
                    for s, _, o in g.triples((None, causes, None)):
                        critical_nodes.add(s); critical_nodes.add(o)

        records = []
        seen: set = set()

        for g in (self._engine.store.abox,):
            for s, _, o in g.triples((None, causes, None)):
                if not (isinstance(s, type(o)) and str(s) != str(o)):
                    continue
                key = (str(s), str(o))
                if key in seen:
                    continue
                seen.add(key)

                from rdflib import URIRef
                edge = _read_edge_metadata(self._engine, s, o)
                p    = max(0.01, min(0.99, edge.confidence))
                n    = self._load_verification_count(str(s), str(o))

                entropy     = -p * math.log2(p) - (1-p) * math.log2(1-p)
                fisher      = max(0.001, n * p * (1-p))
                on_critical = s in critical_nodes or o in critical_nodes
                ev_value    = (entropy / fisher) * (2.0 if on_critical else 1.0)

                records.append(EdgeEntropyRecord(
                    subject_label=str(s).split("/")[-1],
                    object_label=str(o).split("/")[-1],
                    current_confidence=edge.confidence,
                    n_verifications=n,
                    entropy=round(entropy, 4),
                    fisher_info=round(fisher, 4),
                    evolutionary_value=round(ev_value, 4),
                    on_critical_chain=on_critical,
                ))

        records.sort(key=lambda r: r.evolutionary_value, reverse=True)
        return records

    def _load_verification_count(self, subject: str, object_: str) -> int:
        conn = None
        try:
            conn = sqlite3.connect(self._db_path)
            cur  = conn.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM edge_confidence_log "
                "WHERE edge_subject=? AND edge_object=?",
                (subject, object_),
            )
            n = cur.fetchone()[0]
            return max(1, n)
        except Exception:
            return 1
        finally:
            if conn:
                conn.close()


# ====================================================================
# 5. EvolutionGradient -- orchestrates all three shortcuts
# ====================================================================

@dataclass
class EvolutionGradientReport:
    """
    Consolidated evolutionary direction report.
    The three shortcuts combined into a single actionable output.
    """
    failure_gradient:      FailureGradient
    pipeline_bottleneck:   Optional[AgentContribution]
    top_uncertain_edges:   list[EdgeEntropyRecord]
    evolution_priority:    list[dict]    # ranked list of concrete proposals

    def summary(self) -> str:
        lines = ["=== EVOLUTION GRADIENT REPORT ===\n"]

        # Failure gradient
        lines.append("[1] FAILURE GRADIENT (parameter adjustment direction)")
        if self.failure_gradient.total_failures > 0:
            lines.append(self.failure_gradient.summary())
        else:
            lines.append("  No failures recorded yet.")
        lines.append("")

        # Pipeline bottleneck
        lines.append("[2] PIPELINE BOTTLENECK (highest Jacobian component)")
        if self.pipeline_bottleneck:
            b = self.pipeline_bottleneck
            lines.append(f"  Bottleneck: {b.agent_name}")
            lines.append(f"  Contribution score: {b.contribution_score:.3f}")
            lines.append(f"  Failure rate: {b.failure_rate:.1%}")
            lines.append(f"  {b.recommendation}")
        else:
            lines.append("  Insufficient telemetry data.")
        lines.append("")

        # Edge entropy
        lines.append("[3] CAUSAL EDGE ENTROPY (highest-uncertainty edges)")
        for rec in self.top_uncertain_edges[:5]:
            critical = "*" if rec.on_critical_chain else " "
            lines.append(
                f"  {critical} {rec.subject_label:20s} -> {rec.object_label:20s} "
                f"conf={rec.current_confidence:.2f} n={rec.n_verifications:3d} "
                f"entropy={rec.entropy:.3f} ev_value={rec.evolutionary_value:.3f}"
            )
        lines.append("")

        # Priority
        lines.append("[4] EVOLUTION PRIORITY (gradient-ranked proposals)")
        for i, prop in enumerate(self.evolution_priority[:3], 1):
            lines.append(f"  {i}. {prop['title']}")
            lines.append(f"     Gradient source: {prop['source']}")
            lines.append(f"     Expected ROI: {prop['roi']:.2f}")
            lines.append(f"     Action: {prop['action']}")

        return "\n".join(lines)


class EvolutionGradient:
    """
    Main facade: compute the full evolutionary gradient and
    generate prioritized evolution proposals.
    """

    def __init__(self, engine: "OntologyEngine", db_path: str) -> None:
        self._engine        = engine
        self._db_path       = db_path
        self._failure_grad  = FailureGradientAnalyzer(db_path)
        self._contribution  = PipelineContributionAnalyzer(db_path)
        self._edge_entropy  = CausalEdgeEntropyAnalyzer(engine, db_path)
        self._nat_gradient  = NaturalGradientUpdater(db_path)

    @property
    def natural_gradient_updater(self) -> NaturalGradientUpdater:
        return self._nat_gradient

    def compute(
        self,
        lookback_days: int = 90,
        critical_chains: Optional[list] = None,
    ) -> EvolutionGradientReport:
        """
        Run all three gradient analyses and return consolidated report.
        """
        fail_grad   = self._failure_grad.compute(lookback_days)
        bottleneck  = self._contribution.bottleneck()
        edge_ent    = self._edge_entropy.analyze(critical_chains)

        proposals   = self._generate_proposals(fail_grad, bottleneck, edge_ent)

        return EvolutionGradientReport(
            failure_gradient=fail_grad,
            pipeline_bottleneck=bottleneck,
            top_uncertain_edges=edge_ent[:10],
            evolution_priority=proposals,
        )

    def _generate_proposals(
        self,
        fail_grad: FailureGradient,
        bottleneck: Optional[AgentContribution],
        edge_ent: list[EdgeEntropyRecord],
    ) -> list[dict]:
        """
        Convert gradient signals into ranked, actionable evolution proposals.
        """
        proposals = []

        # From failure gradient
        top = fail_grad.top_gradient()
        if top and top.get("roi", 0) > 0.4:
            proposals.append({
                "title":  f"Adjust {top['parameter_class']} based on {top['failure_type']} error pattern",
                "source": f"Failure gradient ({top['pct']:.0f}% of recent failures)",
                "roi":    top["roi"],
                "action": top.get("description", "")[:200],
                "risk":   "R1" if top["roi"] < 0.70 else "R2",
                "parameters": top.get("parameters", []),
            })

        # From pipeline bottleneck
        if bottleneck and bottleneck.contribution_score > 0.15:
            proposals.append({
                "title":  f"Improve {bottleneck.agent_name} (pipeline bottleneck)",
                "source": f"Pipeline Jacobian (contribution={bottleneck.contribution_score:.2f})",
                "roi":    min(0.90, bottleneck.failure_rate * 1.5),
                "action": bottleneck.recommendation,
                "risk":   "R2",
                "parameters": [],
            })

        # From edge entropy (seek more verifications for high-entropy edges)
        if edge_ent:
            top_edge = edge_ent[0]
            proposals.append({
                "title": (
                    f"Prioritize verification for "
                    f"{top_edge.subject_label}->{top_edge.object_label} edge "
                    f"(entropy={top_edge.entropy:.3f}, only {top_edge.n_verifications} verifications)"
                ),
                "source": "Causal edge entropy (natural gradient target)",
                "roi":    min(0.80, top_edge.evolutionary_value / 10),
                "action": (
                    f"Create predictions that specifically test the causal link "
                    f"{top_edge.subject_label} -> {top_edge.object_label}. "
                    f"Each verified prediction will reduce this edge's uncertainty "
                    f"by ~{top_edge.entropy:.2f} bits."
                ),
                "risk": "R0",
                "parameters": [],
            })

        proposals.sort(key=lambda p: p["roi"], reverse=True)
        return proposals
