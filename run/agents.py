"""
Agents -- LLM-driven analysis units.

Each Agent:
    1. Receives a list of signal dicts + optional context
    2. Builds a prompt using domain-specific instructions
    3. Calls LLM
    4. Returns a validated schema dict (NOT yet written to ontology --
       that is the pipeline's job via adapter.*)

All agents output JSON only. The schema layer will validate the structure.

Layer Agent output format (LayerAnalysisSchema):
    {
      "layer_id":            "L2",
      "trend_direction":     "ACCELERATING",
      "trend_confidence":    0.82,
      "constraint_pressure": 0.71,
      "delta_7d": 0.04, "delta_30d": 0.12, "delta_90d": 0.18,
      "summary":             "...",
      "key_entities":        ["TSMC", "CoWoS", ...],
      "cascade_outbound":    ["L3"],
      "causal_links":        [["TSMC", "CoWoS", 0.9], ...],
      "degraded":            false
    }
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from renzero_brain.run.llm import LLMCaller

_log = logging.getLogger(__name__)


# ====================================================================
# Shared utilities
# ====================================================================

def _fmt_signals(signals: list[dict], max_n: int = 15) -> str:
    lines = []
    for s in signals[:max_n]:
        ts = (s.get("timestamp") or "")[:10]
        lines.append(f"[{ts}] {s['content'][:300]}")
    return "\n".join(lines) if lines else "(no signals)"


def _safe_parse(raw: str, fallback: dict) -> dict:
    text = raw.strip()
    # strip markdown fences
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            p2 = p.strip().lstrip("json").strip()
            if p2.startswith("{"):
                text = p2
                break
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        _log.warning("JSON parse failed; using fallback. Raw: %s", raw[:200])
        return fallback


# ====================================================================
# Base class
# ====================================================================

class BaseAgent:

    SYSTEM = (
        "You are an expert AI infrastructure analyst. "
        "You MUST respond with valid JSON only. "
        "No markdown, no explanation, no preamble. "
        "Output a single JSON object exactly matching the schema requested."
    )

    def __init__(self, llm: LLMCaller) -> None:
        self._llm = llm

    async def run(self, signals: list[dict], **kwargs) -> dict:
        prompt = self._build_prompt(signals, **kwargs)
        raw    = await self._llm.call(prompt, system=self.SYSTEM, role="standard")
        return _safe_parse(raw, self._fallback(signals))

    def _build_prompt(self, signals: list[dict], **kwargs) -> str:
        raise NotImplementedError

    def _fallback(self, signals: list[dict]) -> dict:
        raise NotImplementedError


# ====================================================================
# Layer Agents
# ====================================================================

_LAYER_META = {
    "L0": {
        "name":   "L0 Energy Supply",
        "focus":  (
            "electricity generation capacity for AI data centers, PUE trends, "
            "renewable energy buildout, nuclear restarts, energy cost per MWh, "
            "data center power demand growth rate"
        ),
    },
    "L1": {
        "name":   "L1 Grid Constraint",
        "focus":  (
            "grid interconnection queue backlogs, substation capacity shortfalls, "
            "permitting timelines, transmission bottlenecks, grid stability events, "
            "regional power availability for large load connections"
        ),
    },
    "L2": {
        "name":   "L2 Compute Capacity",
        "focus":  (
            "GPU/AI chip supply and lead times (H100/H200/B200/MI300X), "
            "HBM memory (HBM3e/HBM4) supply constraints, "
            "CoWoS and advanced packaging capacity at TSMC, "
            "foundry capacity utilization (TSMC/Samsung), "
            "AI chip export controls and allocation dynamics"
        ),
    },
    "L3": {
        "name":   "L3 Model Efficiency",
        "focus":  (
            "tokens per dollar improvement rate, quantization and compression advances, "
            "inference efficiency benchmarks (throughput, latency, cost), "
            "new model releases and capability jumps, "
            "training cost trends, model architecture shifts"
        ),
    },
    "L4": {
        "name":   "L4 Application Monetization",
        "focus":  (
            "AI SaaS ARR growth rates, API call volume trends, "
            "enterprise AI adoption and contract values, "
            "customer retention and churn, "
            "revenue per inference unit, new AI use case adoption"
        ),
    },
    "L5": {
        "name":   "L5 Macro Regime",
        "focus":  (
            "AI export control rule changes (BIS, Commerce), "
            "chip legislation (CHIPS Act, EU AI Act), "
            "geopolitical tech decoupling developments, "
            "data localization requirements, "
            "regulatory approvals or investigations of AI companies"
        ),
    },
}


class LayerAgent(BaseAgent):

    def __init__(self, llm: LLMCaller, layer_id: str) -> None:
        super().__init__(llm)
        self._layer_id = layer_id
        self._meta     = _LAYER_META[layer_id]

    async def run(self, signals: list[dict], **_) -> dict:
        # filter to signals tagged for this layer
        layer_signals = [
            s for s in signals
            if self._layer_id in s.get("layer_tags", [])
        ]
        if not layer_signals:
            return self._fallback([])
        prompt = self._build_prompt(layer_signals)
        raw    = await self._llm.call(prompt, system=self.SYSTEM)
        result = _safe_parse(raw, self._fallback(layer_signals))
        result["layer_id"] = self._layer_id   # ensure correct layer_id
        return result

    def _build_prompt(self, signals: list[dict], **_) -> str:
        return f"""Analyze the following signals for {self._meta['name']}.

Focus areas: {self._meta['focus']}

Signals ({len(signals)} total):
{_fmt_signals(signals)}

Output a JSON object with EXACTLY these fields:
{{
  "layer_id":            "{self._layer_id}",
  "trend_direction":     "ACCELERATING" | "STABLE" | "DECELERATING" | "REVERSING",
  "trend_confidence":    <float 0.0-1.0>,
  "constraint_pressure": <float 0.0-1.0, where 1.0 = maximum constraint>,
  "delta_7d":            <float, normalized change vs 7-day baseline>,
  "delta_30d":           <float, normalized change vs 30-day baseline>,
  "delta_90d":           <float, normalized change vs 90-day baseline>,
  "summary":             "<1-3 sentence analysis, max 400 chars>",
  "key_entities":        ["<entity name>", ...],
  "cascade_outbound":    ["L0"|"L1"|"L2"|"L3"|"L4"|"L5", ...],
  "causal_links":        [["<source entity>", "<target entity>", <confidence 0-1>], ...],
  "degraded":            false
}}

Rules:
- key_entities: use EXACT names from the seed list (e.g. "TSMC" not "Taiwan Semi")
- cascade_outbound: layers that will FEEL the impact of changes in this layer
- causal_links: only structural causal pairs you can directly observe in the signals
- confidence values should be conservative (0.5 = neutral, 0.8 = strong signal)
"""

    def _fallback(self, signals: list[dict]) -> dict:
        return {
            "layer_id":            self._layer_id,
            "trend_direction":     "STABLE",
            "trend_confidence":    0.3,
            "constraint_pressure": 0.3,
            "delta_7d":  0.0, "delta_30d": 0.0, "delta_90d": 0.0,
            "summary":   f"No signals for {self._layer_id} in today's batch.",
            "key_entities":     [],
            "cascade_outbound": [],
            "causal_links":     [],
            "degraded":         True,
        }


# ====================================================================
# Consensus Agent (takes layer analyses, builds shared view)
# ====================================================================

class ConsensusAgent(BaseAgent):

    async def run(self, signals: list[dict], *, layer_analyses: list[dict]) -> dict:
        prompt = self._build_prompt(signals, layer_analyses=layer_analyses)
        raw    = await self._llm.call(prompt, system=self.SYSTEM, max_tokens=2000, role="standard")
        return _safe_parse(raw, {"summary": "Consensus unavailable.", "consensus_strength": 0.3})

    def _build_prompt(self, signals: list[dict], *, layer_analyses: list[dict]) -> str:
        analyses_text = "\n".join(
            f"[{a.get('layer_id','?')}] {a.get('trend_direction','?')} "
            f"(pressure={a.get('constraint_pressure', 0):.2f}): "
            f"{a.get('summary','')}"
            for a in layer_analyses if not a.get("degraded")
        )
        return f"""Synthesize the following layer analyses into a cross-layer consensus.

Layer analyses:
{analyses_text}

Identify:
- Where multiple layers show correlated changes (cascade signatures)
- The dominant constraint in the AI infrastructure stack today
- Any non-consensus divergence worth flagging

Output JSON:
{{
  "summary":             "<2-4 sentence cross-layer synthesis>",
  "dominant_constraint": "L0"|"L1"|"L2"|"L3"|"L4"|"L5",
  "consensus_strength":  <float 0.0-1.0>,
  "cascade_pairs":       [["<source_layer>", "<target_layer>"], ...],
  "key_divergences":     ["<divergence description>", ...]
}}"""

    def _fallback(self, signals: list[dict]) -> dict:
        return {"summary": "Consensus unavailable.", "consensus_strength": 0.3}


# ====================================================================
# Synthesis Agent (consensus + layer analyses -> Judgment)
# ====================================================================

class SynthesisAgent(BaseAgent):

    async def run(
        self,
        signals: list[dict],
        *,
        consensus: dict,
        layer_analyses: list[dict],
        date_str: str,
        active_designs: list | None = None,
    ) -> dict:
        prompt = self._build_prompt(
            signals, consensus=consensus,
            layer_analyses=layer_analyses, date_str=date_str,
            active_designs=active_designs or [],
        )
        raw = await self._llm.call(prompt, system=self.SYSTEM, max_tokens=2000, role="critical")
        result = _safe_parse(raw, self._fallback(signals))
        if not result.get("evidence_signal_ids"):
            result["evidence_signal_ids"] = [
                s["signal_id"] for s in signals[:5]
            ]
        return result

    def _build_prompt(
        self,
        signals: list[dict],
        *,
        consensus: dict,
        layer_analyses: list[dict],
        date_str: str,
        active_designs: list | None = None,
    ) -> str:
        layer_summary = "\n".join(
            f"  {a['layer_id']}: {a['trend_direction']} | "
            f"pressure={a['constraint_pressure']:.2f} | {a['summary'][:150]}"
            for a in layer_analyses
        )
        evidence_ids = [s["signal_id"] for s in signals[:10]]
        active_designs = active_designs or []

        # Build active learning section
        al_section = ""
        if active_designs:
            al_lines = [
                "\nACTIVE LEARNING — Causal graph calibration targets for today:",
                "(These edges have high uncertainty. If today's signals support it, design",
                " your judgment around one of these specific predictions — they calibrate",
                " the causal model faster than generic judgments.)",
            ]
            for d in active_designs[:3]:
                al_lines.append(
                    f"  [{d.priority_rank}] {d.source_label}→{d.target_label} "
                    f"({d.horizon_days}d): {d.statement[:120]}"
                )
            al_section = "\n".join(al_lines)

        return f"""Today is {date_str}. Generate a Cognitive Alpha Judgment for AI infrastructure.

Cross-layer consensus:
{consensus.get('summary', '')}

Layer states:
{layer_summary}
{al_section}

STEP 1 -- Describe the CURRENT MARKET CONSENSUS on the most important topic:
  What does the majority of analyst/media opinion currently believe?
  Which feeds/outlets are saying this (name 2-3)?
  How confident are you that this IS the consensus (0.0-1.0)?
  What specific, measurable claim does consensus make?
  What observable and date will confirm or refute the alternative view?

STEP 2 -- State your judgment where you differ from consensus:
  Only issue a judgment where alpha_band.low > 0.25 AND disagreement < 0.30
  AND aggregate_entailment >= 0.70.
  If conditions are not met, set signal_clarity = "AMBIGUOUS".

Output a single JSON object:
{{
  "statement":            "<one precise, falsifiable claim, max 200 chars>",
  "alpha_band":           {{"low": float, "mid": float, "high": float}},
  "disagreement":         float,
  "aggregate_entailment": float,
  "signal_clarity":       "HIGH"|"MEDIUM"|"AMBIGUOUS"|"NOISE",
  "evidence_signal_ids":  {json.dumps(evidence_ids[:5])},
  "identifier":           "{date_str}-judgment",
  "consensus_snapshot": {{
    "consensus_statement":   "<what market believes, specific and measurable>",
    "consensus_sources":     ["<source1>", "<source2>"],
    "consensus_confidence":  float,
    "our_delta":             float,
    "our_direction":         "ABOVE"|"BELOW"|"ORTHOGONAL",
    "falsification_date":    "YYYY-MM-DD",
    "falsification_metric":  "<what observable on what date proves us right/wrong>"
  }}
}}

CRITICAL: alpha_band must have low <= mid <= high. consensus_snapshot is REQUIRED."""

    def _fallback(self, signals: list[dict]) -> dict:
        return {
            "statement":            "Insufficient signals for judgment.",
            "alpha_band":           {"low": 0.0, "mid": 0.1, "high": 0.2},
            "disagreement":         0.9,
            "aggregate_entailment": 0.3,
            "signal_clarity":       "AMBIGUOUS",
            "evidence_signal_ids":  [],
            "identifier":           None,
        }


# ====================================================================
# Quality Critic
# ====================================================================

class QualityCritic(BaseAgent):

    async def run(self, signals: list[dict], *, consensus: dict, judgment: dict) -> dict:
        prompt = self._build_prompt(signals, consensus=consensus, judgment=judgment)
        raw    = await self._llm.call(prompt, system=self.SYSTEM, max_tokens=500, role="fast")
        return _safe_parse(raw, {"verdict": "fail", "score": 0.3, "reason": "parse failed"})

    def _build_prompt(self, signals, *, consensus, judgment) -> str:
        return f"""Evaluate the quality of this AI infrastructure analysis.

Consensus summary: {consensus.get('summary', '')[:300]}
Judgment statement: {judgment.get('statement', '')[:300]}
Alpha band: {judgment.get('alpha_band', {})}
Disagreement: {judgment.get('disagreement', 1.0)}
Entailment: {judgment.get('aggregate_entailment', 0.0)}
Signal clarity: {judgment.get('signal_clarity', 'AMBIGUOUS')}

Evaluate against these criteria:
1. Is the judgment statement specific and falsifiable?
2. Does the alpha band reflect genuine non-consensus insight?
3. Is the evidence base adequate (entailment >= 0.70)?
4. Is disagreement low enough (< 0.30) for a strong claim?

Output JSON:
{{
  "verdict": "pass" | "fail",
  "score":   <float 0.0-1.0>,
  "reason":  "<one sentence>"
}}"""

    def _fallback(self, signals) -> dict:
        return {"verdict": "fail", "score": 0.3, "reason": "parse failed"}
