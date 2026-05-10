"""
ActiveLearningPlanner — closes the gradient evolution loop.

The missing link in the gradient evolution system:

  Current (passive):
    [Verification] → [EvidencePropagate] → [Updated edge weights]
    System waits for predictions to be verified.

  With ActiveLearning (active):
    [Edge Entropy] → [ActiveLearningPlanner] → [Prediction Design]
    → [SynthesisAgent] → [Verification] → [EvidencePropagate]
    System DESIGNS predictions that maximize calibration speed.

The core insight: the choice of WHAT to predict determines HOW FAST
the causal model calibrates. Most systems predict opportunistically
(whatever the daily signals suggest). This system predicts strategically
(specifically targeting the edges with the highest uncertainty on the
most critical causal paths).

Information-theoretic basis:
    For a prediction that will verify edge (s,o) with current confidence p:

    Expected information gain = H(p) - E[H(p')]
    where:
        H(p) = current entropy = -p·log2(p) - (1-p)·log2(1-p)
        E[H(p')] = p · H(nat_grad_confirm(p,n))
                 + (1-p) · H(nat_grad_refute(p,n))

    This is maximized when:
        (a) p is near 0.5 (maximum current uncertainty)
        (b) n is small (few verifications → larger gradient step)
        (c) edge is on a critical causal chain (2× evolutionary value)

Track record acceleration:
    Standard (90-day predictions only, passive):
        18 months → ~70 verified predictions

    With ActiveLearningPlanner (mixed horizons, strategic):
        Short (7-21d) predictions: fast calibration of intermediate nodes
        Medium (30-60d) predictions: balance of alpha and calibration
        Long (90d) predictions: genuine alpha, slow calibration
        → 18 months → 300-500 verified predictions, key edges well-calibrated
        → Equivalent calibration quality achievable in ~6 months
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import TYPE_CHECKING, Optional

from rdflib import URIRef

if TYPE_CHECKING:
    from renzero_brain.core.engine          import OntologyEngine
    from renzero_brain.bridge.entity_registry import EntityRegistry

_log = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────
NAT_GRAD_LR     = 0.50   # Must match NaturalGradientUpdater.BASE_LEARNING_RATE
NAT_GRAD_ASYM   = 2.50   # Refutation multiplier
MIN_EIG         = 0.01   # Minimum expected information gain to be worth designing
MAX_DESIGNS     = 5      # Max prediction designs per daily run
HORIZON_MIX     = {7: 2, 21: 2, 60: 1}  # short/medium/long count targets
REDUNDANCY_OPEN = 2      # Max open predictions per edge before skipping
P_CERTAINTY_THRESHOLD = 0.92  # Skip edges near certainty (IG ≈ 0)
P_FLOOR_THRESHOLD     = 0.15  # Skip edges near impossibility


# ── Data types ────────────────────────────────────────────────────────

class PredictionNodeType(str, Enum):
    CAPACITY        = "CAPACITY"        # production output, utilization
    QUALIFICATION   = "QUALIFICATION"   # supplier approval, certification
    PRICING         = "PRICING"         # price changes
    TIMELINE        = "TIMELINE"        # delivery schedule, ramp date
    REGULATORY      = "REGULATORY"      # rule change, license, sanction
    CONSTRAINT_HOLD = "CONSTRAINT_HOLD" # whether constraint persists


@dataclass
class PredictionDesign:
    """
    A specific, falsifiable prediction targeting one causal edge.

    Designed by ActiveLearningPlanner to maximize expected information
    gain (entropy reduction) per calendar day.
    """
    # Target edge
    source_label:   str
    target_label:   str
    source_iri:     URIRef
    target_iri:     URIRef

    # Prediction content
    node_type:      PredictionNodeType
    horizon_days:   int                    # how soon can this be verified
    statement:      str                    # specific, falsifiable statement
    falsification_metric: str             # what observable will verify it
    falsification_date:   datetime

    # Information-theoretic value
    edge_confidence:      float            # current p
    edge_verifications:   int              # current n
    current_entropy:      float            # H(p) bits
    expected_info_gain:   float            # bits of entropy reduction from verification
    evolutionary_value:   float            # ev_value from EdgeEntropyRecord
    on_critical_chain:    bool

    # Signal support
    signal_alignment:     float            # 0-1: how much today's signals support this
    supporting_signals:   list[str]        # signal IDs that are relevant
    recommended_source:   str             # best source to verify this

    # Composite priority score
    priority_score:       float            # EIG × alignment × critical_bonus
    priority_rank:        int              # 1 = highest priority

    def summary(self) -> str:
        crit = "★ CRITICAL" if self.on_critical_chain else "  "
        return (
            f"{crit} [{self.priority_rank}] {self.source_label} → {self.target_label}\n"
            f"    {self.node_type.value} | {self.horizon_days}d horizon | "
            f"EIG={self.expected_info_gain:.4f} bits\n"
            f"    Statement: {self.statement}\n"
            f"    Verify via: {self.recommended_source}\n"
            f"    Metric: {self.falsification_metric}\n"
            f"    Due: {self.falsification_date.strftime('%Y-%m-%d')}"
        )


# ── Information gain calculations ─────────────────────────────────────

def _entropy(p: float) -> float:
    p = max(1e-9, min(1 - 1e-9, p))
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def _natural_gradient_step(p: float, n: int, outcome: str) -> float:
    """Same formula as NaturalGradientUpdater.compute_step()."""
    p = max(0.01, min(0.99, p))
    n = max(1, n)
    raw = NAT_GRAD_LR * p * (1 - p) / n
    raw = max(0.001, min(0.25, raw))
    return raw if outcome == "CONFIRMED" else -raw * NAT_GRAD_ASYM


def expected_information_gain(p: float, n: int) -> float:
    """
    E[H(p)] - E[H(p')] after one verification of an edge with
    current confidence p and n prior verifications.

    Uses current p as prior for P(CONFIRMED) and P(REFUTED).
    """
    step_c = _natural_gradient_step(p, n, "CONFIRMED")
    step_r = _natural_gradient_step(p, n, "REFUTED")
    p_c = max(0.10, min(0.98, p + step_c))
    p_r = max(0.10, min(0.98, p + step_r))   # step_r is negative

    h_now = _entropy(p)
    h_after = p * _entropy(p_c) + (1 - p) * _entropy(p_r)
    return max(0.0, round(h_now - h_after, 6))


# ── Prediction template library ────────────────────────────────────────

# Maps (source_kind, target_kind) to a list of (node_type, horizon_days, template, metric, source)
# Templates use {source} and {target} placeholders + {date} for the falsification date.

_TEMPLATES: dict[tuple[str, str], list[tuple]] = {

    # Packaging → GPU chip
    ("cowos", "nvidia-h200"): [
        (PredictionNodeType.CONSTRAINT_HOLD, 21,
         "TSMC CoWoS capacity will remain the binding packaging constraint for H200 through {date}, "
         "with no alternative packaging source qualifying at scale.",
         "H200 quoted lead time ≥ 24 weeks from 3 VARs OR CoWoS-alternative news absent from Nikkei Asia/Digitimes",
         "Nikkei Asia, Digitimes"),
        (PredictionNodeType.QUALIFICATION, 30,
         "Samsung SoIC will NOT achieve NVIDIA qualification for H200-class packaging before {date}.",
         "No Samsung SoIC H200 qualification announcement on NVIDIA newsroom or Digitimes",
         "Digitimes, NVIDIA Newsroom"),
        (PredictionNodeType.CAPACITY, 14,
         "TSMC CoWoS-L utilization will exceed 90% through {date}, with no capacity release to spot market.",
         "SemiAnalysis or supply chain check: CoWoS utilization > 90% OR no spot allocation reported",
         "SemiAnalysis, Digitimes"),
    ],
    ("cowos", "nvidia-b200"): [
        (PredictionNodeType.CONSTRAINT_HOLD, 21,
         "CoWoS-L demand for B200/GB200 will consume ≥ 80% of TSMC CoWoS output through {date}, "
         "leaving minimal allocation for H200-class systems.",
         "B200 shipment reports from SemiAnalysis + CoWoS share analysis",
         "SemiAnalysis"),
        (PredictionNodeType.TIMELINE, 30,
         "GB200 NVL72 rack shipments will not exceed consensus estimates through {date} "
         "due to CoWoS packaging constraints.",
         "NVIDIA GB200 revenue/shipment guidance vs analyst consensus in next earnings",
         "NVIDIA IR, Bloomberg consensus"),
    ],

    # Memory → GPU chip
    ("hbm3e", "nvidia-h200"): [
        (PredictionNodeType.PRICING, 21,
         "HBM3e contract prices will increase ≥ 5% quarter-over-quarter as of {date}.",
         "TrendForce or DRAMeXchange quarterly HBM3e pricing report",
         "TrendForce, DRAMeXchange"),
        (PredictionNodeType.QUALIFICATION, 30,
         "Samsung HBM3e yields will NOT reach NVIDIA's acceptance threshold before {date}, "
         "keeping SK Hynix as dominant H200 HBM3e supplier.",
         "No Samsung HBM3e full-qualification announcement; SK Hynix remains primary in SemiAnalysis supply chain data",
         "SemiAnalysis, SK Hynix IR"),
        (PredictionNodeType.CAPACITY, 14,
         "SK Hynix will not release additional HBM3e to non-NVIDIA customers before {date}, "
         "maintaining allocation priority for H200/H200 Ultra.",
         "SK Hynix quarterly earnings HBM allocation commentary OR SemiAnalysis channel check",
         "SK Hynix IR, SemiAnalysis"),
    ],
    ("hbm3e", "nvidia-b200"): [
        (PredictionNodeType.PRICING, 21,
         "HBM3e demand from B200 Blackwell ramp will sustain prices above H100-generation levels through {date}.",
         "TrendForce HBM price index; Micron/SK Hynix earnings HBM ASP guidance",
         "TrendForce, Micron IR"),
    ],

    # Regulation → Chinese chip companies
    ("us-ear", "smic"): [
        (PredictionNodeType.REGULATORY, 30,
         "BIS will NOT grant SMIC a license for sub-7nm process equipment before {date}.",
         "Federal Register: no SMIC equipment license published at federalregister.gov",
         "BIS Federal Register"),
        (PredictionNodeType.CONSTRAINT_HOLD, 21,
         "SMIC will remain unable to produce commercial AI chips at ≤ 7nm before {date} "
         "due to EAR/FDPR equipment restrictions.",
         "No SMIC advanced node yield announcement; no BIS license in Federal Register",
         "BIS Federal Register, SemiAnalysis"),
    ],
    ("entity-list", "yangtze-memory"): [
        (PredictionNodeType.REGULATORY, 30,
         "YMTC will not receive any BIS license exceptions for advanced NAND before {date}.",
         "Federal Register search: no YMTC license published",
         "BIS Federal Register"),
    ],

    # CHIPS Act → Foundries
    ("chips-act", "tsmc"): [
        (PredictionNodeType.TIMELINE, 60,
         "TSMC Arizona Fab 21 N4 production will not reach commercial yield targets before {date}.",
         "TSMC Arizona production announcement OR absence thereof in TSMC quarterly report",
         "TSMC IR, Arizona Commerce Authority"),
        (PredictionNodeType.CAPACITY, 30,
         "CHIPS Act disbursements to TSMC will remain at ≤ $3B through {date}, "
         "with remaining $3.6B conditional on construction milestones.",
         "Commerce Department CHIPS award disbursement notice OR TSMC IR disclosure",
         "US Commerce Dept, TSMC IR"),
    ],

    # GPU → AI lab compute costs
    ("nvidia-h200", "anthropic"): [
        (PredictionNodeType.CONSTRAINT_HOLD, 30,
         "Anthropic will NOT publicly announce a shift of primary training workloads "
         "away from NVIDIA H200 to Google TPU or AWS Trainium before {date}.",
         "No Anthropic infrastructure announcement; Anthropic compute footnotes in public releases",
         "Anthropic blog, Interconnects.ai"),
    ],
    ("nvidia-h200", "openai"): [
        (PredictionNodeType.CAPACITY, 21,
         "Microsoft Azure will not publicly announce expanded H200/B200 cluster capacity "
         "for OpenAI workloads before {date} due to supply constraints.",
         "No Azure AI capacity announcement targeting OpenAI; Azure IR CapEx commentary",
         "Microsoft IR, Azure blog"),
    ],

    # TSMC → CoWoS (upstream)
    ("tsmc", "cowos"): [
        (PredictionNodeType.CAPACITY, 21,
         "TSMC will not announce new CoWoS-L line capacity additions deliverable before {date}.",
         "No TSMC CoWoS capacity expansion announcement in TSMC quarterly call or investor day",
         "TSMC IR quarterly earnings"),
        (PredictionNodeType.TIMELINE, 60,
         "TSMC CoWoS-L monthly capacity will not exceed current levels by more than 15% before {date}.",
         "SemiAnalysis supply chain data: CoWoS monthly wafer output estimate",
         "SemiAnalysis"),
    ],
}

# Fallback templates for edges without specific templates
_FALLBACK_TEMPLATES = [
    (PredictionNodeType.CONSTRAINT_HOLD, 21,
     "{source} will continue to constrain {target} supply through {date}, "
     "with no material change in the causal mechanism.",
     "No news of {source} alternative or capacity release in specialist semiconductor press",
     "SemiAnalysis, Nikkei Asia"),
    (PredictionNodeType.TIMELINE, 30,
     "The causal relationship between {source} and {target} will remain intact through {date}, "
     "with no major structural change.",
     "No {source} alternative announcement; causal chain observable in supply chain data",
     "SemiAnalysis, Digitimes"),
]


def _get_templates(source_label: str, target_label: str) -> list[tuple[PredictionNodeType, int, str, str, str]]:
    """Return templates for this edge pair, with fallback."""
    return _TEMPLATES.get(
        (source_label.lower(), target_label.lower()),
        _FALLBACK_TEMPLATES,
    )


# ── Signal alignment scorer ───────────────────────────────────────────

def _signal_alignment(
    source_label: str,
    target_label: str,
    signals: list[dict],
    registry: "EntityRegistry",
) -> tuple[float, list[str]]:
    """
    How much do today's signals support creating a prediction
    about this specific edge?

    Returns (score 0-1, list of supporting signal IDs).
    """
    source_kw = source_label.lower().replace("-", " ")
    target_kw = target_label.lower().replace("-", " ")
    mechanism_kws = ["yield", "utilization", "allocation", "capacity", "qualification",
                     "alternative", "wafer", "lead time", "output", "certified"]

    supporting: list[str] = []
    for sig in signals:
        content = sig.get("content", "").lower()
        sid     = sig.get("signal_id", "?")
        source_mentioned = source_kw in content or source_label.lower() in content
        target_mentioned = target_kw in content or target_label.lower() in content
        mechanism_hit    = any(kw in content for kw in mechanism_kws)

        if source_mentioned and (target_mentioned or mechanism_hit):
            supporting.append(sid)
        elif source_mentioned and mechanism_hit:
            supporting.append(sid)

    # Score: 0 if no supporting signals, 1 if 3+ signals all relevant
    raw = len(supporting) / max(1, len(signals))
    score = min(1.0, raw * 5.0 + (0.30 if supporting else 0.0))
    return round(score, 3), supporting[:5]


# ── Main planner ──────────────────────────────────────────────────────

class ActiveLearningPlanner:
    """
    Designs daily prediction targets that maximize track record
    calibration speed by targeting high-entropy causal edges.

    Usage:
        planner = ActiveLearningPlanner(engine, registry, db_path)
        designs = planner.plan(signals, critical_chains=chains)
        # designs[0] is the highest-priority prediction to make today
    """

    def __init__(
        self,
        engine:   "OntologyEngine",
        registry: "EntityRegistry",
        db_path:  str,
    ) -> None:
        self._engine   = engine
        self._registry = registry
        self._db_path  = db_path

    def plan(
        self,
        signals: list[dict],
        *,
        critical_chains: Optional[list[tuple[URIRef, URIRef]]] = None,
        max_designs: int = MAX_DESIGNS,
        open_predictions: Optional[dict[tuple, int]] = None,
    ) -> list[PredictionDesign]:
        """
        Return up to max_designs prediction designs, sorted by priority.

        Args:
            signals:           Today's scored signal batch.
            critical_chains:   (source_iri, target_iri) pairs to monitor.
            max_designs:       Max predictions to return.
            open_predictions:  {(source_label, target_label): open_count}
                               edges with ≥ REDUNDANCY_OPEN open predictions skipped.
        """
        from renzero_brain.run.evolution_gradient import CausalEdgeEntropyAnalyzer
        open_preds = open_predictions or {}

        # 1. Get edge entropy records
        ea      = CausalEdgeEntropyAnalyzer(self._engine, self._db_path)
        records = ea.analyze(critical_chains)

        # 2. Filter to edges worth targeting
        candidates = [
            r for r in records
            if P_FLOOR_THRESHOLD < r.current_confidence < P_CERTAINTY_THRESHOLD
        ]

        if not candidates:
            _log.info("ActiveLearningPlanner: no candidate edges (all near certainty/floor)")
            return []

        # 3. Design predictions for each candidate
        designs: list[PredictionDesign] = []
        now = datetime.now(timezone.utc)

        # Distribute across horizon targets
        horizon_budget = dict(HORIZON_MIX)   # {7:2, 21:2, 60:1}
        horizon_used   = {h: 0 for h in horizon_budget}

        for rec in candidates:
            if len(designs) >= max_designs:
                break

            # Redundancy check
            edge_key = (rec.subject_label, rec.object_label)
            if open_preds.get(edge_key, 0) >= REDUNDANCY_OPEN:
                continue

            # Information gain check
            eig = expected_information_gain(rec.current_confidence, rec.n_verifications)
            if eig < MIN_EIG:
                continue

            # Signal alignment
            alignment, supporting = _signal_alignment(
                rec.subject_label, rec.object_label, signals, self._registry,
            )

            # Pick horizon (try to fill all buckets)
            templates = _get_templates(rec.subject_label, rec.object_label)
            selected_template = None
            selected_horizon  = None

            for node_type, h_days, stmt_tpl, metric_tpl, source in templates:
                if horizon_used.get(h_days, 0) < horizon_budget.get(h_days, 999):
                    selected_template = (node_type, h_days, stmt_tpl, metric_tpl, source)
                    selected_horizon  = h_days
                    break

            if selected_template is None:
                # Use any remaining template
                node_type, h_days, stmt_tpl, metric_tpl, source = templates[0]
                selected_template = templates[0]
                selected_horizon  = h_days

            node_type, h_days, stmt_tpl, metric_tpl, source = selected_template
            assert selected_horizon is not None
            fdate = now + timedelta(days=selected_horizon)

            # Render template
            statement = stmt_tpl.format(
                source=rec.subject_label,
                target=rec.object_label,
                date=fdate.strftime("%Y-%m-%d"),
            )
            metric = metric_tpl.format(
                source=rec.subject_label,
                target=rec.object_label,
            )

            # Priority score: EIG × (1 + alignment) × critical_bonus
            critical_bonus = 1.5 if rec.on_critical_chain else 1.0
            priority_score = eig * (1.0 + alignment) * critical_bonus

            assert selected_horizon is not None
            designs.append(PredictionDesign(
                source_label=rec.subject_label,
                target_label=rec.object_label,
                source_iri=URIRef(f"http://renzero.ai/entity/{rec.subject_label}"),
                target_iri=URIRef(f"http://renzero.ai/entity/{rec.object_label}"),
                node_type=node_type,
                horizon_days=selected_horizon,
                statement=statement,
                falsification_metric=metric,
                falsification_date=fdate,
                edge_confidence=rec.current_confidence,
                edge_verifications=rec.n_verifications,
                current_entropy=rec.entropy,
                expected_info_gain=eig,
                evolutionary_value=rec.evolutionary_value,
                on_critical_chain=rec.on_critical_chain,
                signal_alignment=alignment,
                supporting_signals=supporting,
                recommended_source=source,
                priority_score=round(priority_score, 4),
                priority_rank=0,  # set after sorting
            ))

            if selected_horizon in horizon_used:
                horizon_used[selected_horizon] = horizon_used.get(selected_horizon, 0) + 1

        # 4. Sort by priority, assign ranks
        designs.sort(key=lambda d: d.priority_score, reverse=True)
        for i, d in enumerate(designs):
            d.priority_rank = i + 1
            d.source_iri = URIRef(f"http://renzero.ai/entity/{d.source_label}")
            d.target_iri = URIRef(f"http://renzero.ai/entity/{d.target_label}")

        _log.info(
            "ActiveLearningPlanner: %d designs generated from %d candidates",
            len(designs), len(candidates),
        )
        return designs[:max_designs]

    def report(
        self,
        designs: list[PredictionDesign],
        *,
        show_context: bool = True,
    ) -> str:
        """Human-readable daily active learning report."""
        if not designs:
            return "ActiveLearning: no high-value prediction targets today (all edges near certainty)."

        lines = [
            f"=== ACTIVE LEARNING — Today's Prediction Targets ===",
            f"",
            f"Strategy: design predictions that calibrate the causal graph fastest.",
            f"Designed {len(designs)} targets sorted by expected information gain.",
            f"",
        ]
        for d in designs:
            lines.append(d.summary())
            if show_context and d.supporting_signals:
                lines.append(
                    f"    Signal support: {', '.join(d.supporting_signals[:3])}"
                    + (f" (+{len(d.supporting_signals)-3} more)" if len(d.supporting_signals) > 3 else "")
                )
            lines.append("")

        # Aggregate stats
        total_eig = sum(d.expected_info_gain for d in designs)
        short  = sum(1 for d in designs if d.horizon_days <= 21)
        medium = sum(1 for d in designs if 21 < d.horizon_days <= 60)
        long_  = sum(1 for d in designs if d.horizon_days > 60)
        lines += [
            f"Total expected information gain: {total_eig:.4f} bits",
            f"Horizon mix: {short} short (≤21d) / {medium} medium / {long_} long",
            f"",
            "To generate these predictions, SynthesisAgent receives this list as context.",
            "Each verified prediction directly calibrates the corresponding causal edge.",
        ]
        return "\n".join(lines)
