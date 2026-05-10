"""
Domain causal mechanisms for the AI infrastructure ontology.

Each causal edge in the seed data gets annotated with:
    - mechanism:      WHY A causes B (the transmission mechanism)
    - lag_min/max:    HOW LONG before the effect materializes
    - conditions:     WHEN this link holds (and when it might break)

This transforms the causal graph from "A -> B (correlation)" to
"A -> B because [mechanism] under [conditions] with [lag]" -- the
difference between a knowledge graph and a causal model.

Call seed_mechanisms(engine) after seed() and before run_inference().
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from renzero_brain.core.namespace          import individual_iri
from renzero_brain.query.causal_reasoning  import attach_mechanism

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


def seed_mechanisms(engine: "OntologyEngine") -> int:
    """
    Annotate core causal edges with mechanisms and transmission lags.
    Returns the number of edges annotated.
    """
    from rdflib import URIRef

    def iri(kind: str, identifier: str) -> URIRef:
        return individual_iri(kind, identifier)

    MECHANISMS = [

        # ── L2: Compute Capacity causal mechanisms ─────────────────

        dict(
            cause=iri("hardware", "cowos"),
            effect=iri("hardware", "nvidia-h200"),
            mechanism=(
                "CoWoS (Chip on Wafer on Substrate) is the advanced packaging process "
                "used to integrate H200 compute dies with HBM3e memory stacks on a "
                "silicon interposer. TSMC controls 100% of CoWoS-L production. "
                "Without sufficient CoWoS interposers, H200 wafers cannot be packaged "
                "into shippable units regardless of die production."
            ),
            lag_min_days=2, lag_max_days=8,
            conditions=[
                "NVIDIA has no approved alternative packaging process at scale",
                "TSMC CoWoS-L capacity is the binding packaging bottleneck",
            ],
        ),
        dict(
            cause=iri("hardware", "cowos"),
            effect=iri("hardware", "nvidia-b200"),
            mechanism=(
                "B200 (Blackwell) uses CoWoS at even higher density than H200. "
                "Each GB200 NVL72 system requires 2x B200 dies each packaged via CoWoS. "
                "CoWoS constraint on B200 is structurally tighter than on H200."
            ),
            lag_min_days=2, lag_max_days=10,
            conditions=[
                "Samsung SoIC not qualified as B200 alternative",
                "NVIDIA GB200 demand remains primary allocation priority",
            ],
        ),
        dict(
            cause=iri("hardware", "hbm3e"),
            effect=iri("hardware", "nvidia-h200"),
            mechanism=(
                "H200 = H100 compute die + HBM3e memory upgrade. "
                "Each H200 requires 6 HBM3e stacks (141 GB total). "
                "SK Hynix controls ~50-55% of HBM3e supply; "
                "Micron provides second-source. "
                "HBM3e and CoWoS are co-bottlenecks: both must be available "
                "to ship H200 units."
            ),
            lag_min_days=1, lag_max_days=6,
            conditions=[
                "No HBM4 transition accelerating HBM3e release",
                "Samsung HBM3e yield issues persist",
            ],
        ),
        dict(
            cause=iri("company", "tsmc"),
            effect=iri("hardware", "cowos"),
            mechanism=(
                "TSMC is the sole HVM (high-volume manufacturing) provider of CoWoS. "
                "All capacity expansion is gated by TSMC's capital expenditure decisions, "
                "which have 18-24 month lead times for new CoWoS lines. "
                "No alternative foundry has qualified CoWoS-equivalent at scale."
            ),
            lag_min_days=0, lag_max_days=3,
            conditions=[
                "Samsung or Intel foundry not qualified for equivalent advanced packaging",
                "TSMC capital expenditure on track",
            ],
        ),
        dict(
            cause=iri("company", "sk-hynix"),
            effect=iri("hardware", "hbm3e"),
            mechanism=(
                "SK Hynix leads HBM3e production with ~50-55% market share. "
                "Supply is gated by their fab capacity at Icheon and Cheongju. "
                "Yield improvements directly translate to available supply units."
            ),
            lag_min_days=0, lag_max_days=5,
            conditions=[
                "Micron and Samsung HBM3e yield issues not resolved",
                "No major SK Hynix fab disruption",
            ],
        ),

        # ── L5 -> L2: Regulation causal mechanisms ──────────────────

        dict(
            cause=iri("regulation", "us-ear"),
            effect=iri("company", "smic"),
            mechanism=(
                "US Export Administration Regulations (EAR) apply Foreign Direct "
                "Product Rule (FDPR): any chip made anywhere using US technology "
                "cannot be sold to SMIC without license. "
                "This blocks SMIC from accessing ASML EUV (essential for <7nm), "
                "TSMC from serving as subcontractor for SMIC designs, "
                "and US equipment vendors from SMIC upgrades. "
                "Limits SMIC to N+2 process (~7nm equivalent) without foreign EUV."
            ),
            lag_min_days=30, lag_max_days=180,
            conditions=[
                "EAR FDPR enforcement remains consistent",
                "SMIC does not acquire EUV via third-party channels",
            ],
        ),
        dict(
            cause=iri("regulation", "entity-list"),
            effect=iri("company", "smic"),
            mechanism=(
                "BIS Entity List designation (added November 2020) requires US suppliers "
                "to obtain a license before exporting to SMIC. "
                "In practice: Applied Materials, Lam Research, KLA cannot sell "
                "advanced etch, deposition, or inspection equipment. "
                "Compounds EAR restriction by blocking process equipment upgrades."
            ),
            lag_min_days=0, lag_max_days=30,
            conditions=[
                "Entity list designation maintained",
                "No significant carve-out granted",
            ],
        ),
        dict(
            cause=iri("regulation", "chips-act"),
            effect=iri("company", "tsmc"),
            mechanism=(
                "CHIPS and Science Act (2022) provides $39B in manufacturing subsidies "
                "and $13B in R&D. TSMC received $6.6B grant for Arizona fab construction. "
                "Creates incentive for TSMC to increase US production, "
                "builds redundant capacity outside Taiwan (geopolitical risk reduction), "
                "slightly loosens single-point Taiwan dependency for US customers."
            ),
            lag_min_days=365, lag_max_days=730,
            conditions=[
                "TSMC Arizona fab construction on schedule",
                "US labor and supply chain constraints manageable",
            ],
        ),

        # ── Cross-layer: L2 -> L3 mechanisms ───────────────────────

        dict(
            cause=iri("hardware", "nvidia-h200"),
            effect=iri("company", "anthropic"),
            mechanism=(
                "Anthropic's model training and inference infrastructure depends "
                "heavily on NVIDIA H200 clusters (and successor B200/GB200). "
                "H200 supply constraints directly affect: "
                "(1) training run cost and timeline for next-gen models, "
                "(2) inference capacity for Claude API, "
                "(3) negotiating leverage on compute pricing. "
                "Anthropic has no proprietary chip alternative (unlike Google/Amazon)."
            ),
            lag_min_days=14, lag_max_days=60,
            conditions=[
                "Anthropic has not diversified to Google TPU or AWS Trainium at scale",
                "H200 spot market remains primary procurement channel",
            ],
        ),
        dict(
            cause=iri("hardware", "nvidia-h200"),
            effect=iri("company", "openai"),
            mechanism=(
                "OpenAI relies on Microsoft Azure infrastructure, which in turn "
                "depends on NVIDIA H200 and upcoming B200 availability. "
                "Supply constraints affect Azure AI capacity expansion and "
                "OpenAI's ability to scale GPT-4 class inference globally."
            ),
            lag_min_days=14, lag_max_days=90,
            conditions=[
                "Microsoft Azure GPU allocation remains OpenAI's primary infrastructure",
                "Microsoft has not pre-purchased sufficient H200 inventory",
            ],
        ),

        # ── L3 -> L4: Model efficiency -> application ───────────────

        dict(
            cause=iri("company", "deepseek"),
            effect=iri("model", "deepseek-r1"),
            mechanism=(
                "DeepSeek (Hangzhou-based) developed R1 using highly optimized "
                "training pipeline achieving GPT-4 class reasoning at ~1/50 the "
                "training cost. Key technique: GRPO (Group Relative Policy Optimization) "
                "for RL fine-tuning without separate value model. "
                "Demonstrates that frontier model efficiency is improving faster "
                "than consensus believed, compressing the compute advantage."
            ),
            lag_min_days=0, lag_max_days=30,
            conditions=[
                "DeepSeek R1 training claims verified by independent benchmark",
                "No material overfitting to benchmark datasets",
            ],
        ),
    ]

    count = 0
    for m in MECHANISMS:
        try:
            attach_mechanism(
                engine,
                cause=m["cause"],
                effect=m["effect"],
                mechanism=m["mechanism"],
                lag_min_days=m["lag_min_days"],
                lag_max_days=m["lag_max_days"],
                conditions=m.get("conditions", []),
            )
            count += 1
        except Exception as exc:
            # Entity may not exist if seed was skipped
            pass

    return count
