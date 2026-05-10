"""
Daily pipeline runner.

Orchestrates the 8-step daily run:
    1. INGEST    -- fetch signals from RSS scouts
    2. ROUTE     -- keyword-classify signals by layer (no LLM)
    3. LAYERS    -- run L0..L5 agents in parallel (allSettled pattern)
    4. CONSENSUS -- merge layer analyses into cross-layer view
    5. CRITIC    -- quality-check the synthesis
    6. JUDGMENT  -- generate today's Cognitive Alpha judgment
    7. INFERENCE -- run ontology inference (causal closure, cascade detection)
    8. REPORT    -- write Markdown output to brain/judgments/YYYY-MM-DD.md

On any step failure the pipeline degrades gracefully (never stops entirely).

Usage:
    runner = DailyRunner(container)
    result = await runner.run()
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from renzero_brain.run.container import AppContainer

_log = logging.getLogger(__name__)


class DailyRunner:

    def __init__(self, container: "AppContainer") -> None:
        self._c = container

    async def run(self, *, date: datetime | None = None) -> dict:
        date    = date or datetime.now(timezone.utc)
        date_str = date.strftime("%Y-%m-%d")
        ctx: dict = {"date": date_str, "steps": {}, "errors": []}

        _log.info("=== Daily pipeline starting: %s ===", date_str)

        # ── Step 1: INGEST ─────────────────────────────────────────
        signals = await self._step_ingest(ctx)
        if len(signals) < self._c.cfg.pipeline.min_signals:
            _log.warning("Low-signal day (%d signals). Generating brief.", len(signals))
            ctx["low_signal"] = True

        # ── Step 2: SCORE + ROUTE ───────────────────────────────────
        from renzero_brain.run.scoring import SignalScorer
        scorer  = SignalScorer(self._c.registry)
        signals = scorer.score_batch(signals)   # attach _relevance_score

        # Log consensus diagnostic
        summary = scorer.consensus_summary(signals)
        ctx["signal_summary"] = summary
        ctx["steps"]["route"]  = "ok"
        _log.info(
            "Signals: %d total | %d unique stories | %d consensus (%.0f%%) | %d lone (%.0f%%)",
            summary["total_signals"], summary["unique_stories"],
            summary["consensus_stories"], summary["consensus_fraction"] * 100,
            summary["lone_signals"], summary["lone_fraction"] * 100,
        )

        # ── Step 3: LAYER ANALYSES (parallel, allSettled) ───────────
        layer_analyses = await self._step_layers(ctx, signals)

        good_layers = [a for a in layer_analyses if not a.get("degraded")]
        if len(good_layers) < 4:
            _log.warning(
                "Only %d/%d layers produced good analysis. Degraded mode.",
                len(good_layers), len(layer_analyses),
            )
            ctx["degraded"] = True

        # ── Step 4: CONSENSUS ───────────────────────────────────────
        consensus = await self._step_consensus(ctx, signals, layer_analyses)

        # ── Step 5: QUALITY CRITIC ─────────────────────────────────
        # (runs again after judgment -- see below)

        # ── Step 6: JUDGMENT ────────────────────────────────────────
        judgment = await self._step_judgment(ctx, signals, consensus, layer_analyses, date_str)

        # ── Step 5b: CRITIC ────────────────────────────────────────
        await self._step_critic(ctx, signals, consensus, judgment)

        # ── Step 7: INFERENCE ──────────────────────────────────────
        self._step_inference(ctx)

        # ── Step 8: REPORT ─────────────────────────────────────────
        self._step_report(ctx, date_str, signals, layer_analyses, consensus, judgment)

        _log.info("=== Daily pipeline complete: %s ===", date_str)
        return ctx

    # ----------------------------------------------------------------
    # Step implementations
    # ----------------------------------------------------------------

    async def _step_ingest(self, ctx: dict) -> list[dict]:
        try:
            signals = await self._c.scout.fetch()
        except Exception as exc:
            _log.error("Scout failed: %s", exc)
            ctx["errors"].append(f"ingest: {exc}")
            signals = []

        ingested = 0
        _SIGNAL_FIELDS = {"signal_id", "kind", "content", "reliability",
                          "timestamp", "mentions", "affects"}
        for sig_dict in signals:
            # Strip scout routing metadata (layer_tags, cascade_relevance, source_url)
            # that are not part of SignalSchema
            clean = {k: v for k, v in sig_dict.items() if k in _SIGNAL_FIELDS}
            result = self._c.adapter.ingest_signal(clean, agent_name="RssScout")
            if result.success:
                ingested += 1
            else:
                _log.debug("Signal dropped at %s: %s", result.stage_failed, result.error)

        ctx["steps"]["ingest"] = {
            "fetched": len(signals),
            "ingested": ingested,
        }
        _log.info("Ingest: %d fetched, %d written to ontology", len(signals), ingested)
        return signals

    async def _step_layers(self, ctx: dict, signals: list[dict]) -> list[dict]:
        from renzero_brain.run.scoring import SignalScorer
        scorer = SignalScorer(self._c.registry)

        async def run_layer(layer_id: str) -> dict:
            # Use scored top-K for this layer, not the full signal batch
            layer_signals = scorer.top_for_layer(signals, layer_id)
            _log.debug(
                "Layer %s: %d/%d signals after scoring",
                layer_id, len(layer_signals), len(signals),
            )
            try:
                raw = await self._c.layer_agents[layer_id].run(layer_signals)
                result = self._c.adapter.layer_analysis(raw, agent_name=f"{layer_id}LayerAgent")
                if not result.success:
                    _log.warning("Layer %s adapter error: %s", layer_id, result.error)
                    raw["degraded"] = True
                return raw
            except Exception as exc:
                _log.warning("Layer %s agent failed: %s", layer_id, exc)
                ctx["errors"].append(f"layer_{layer_id}: {exc}")
                return {"layer_id": layer_id, "degraded": True,
                        "trend_direction": "STABLE", "trend_confidence": 0.3,
                        "constraint_pressure": 0.3, "summary": f"{layer_id} failed.",
                        "delta_7d": 0.0, "delta_30d": 0.0, "delta_90d": 0.0,
                        "key_entities": [], "cascade_outbound": [], "causal_links": []}

        # allSettled: all run regardless of individual failures
        tasks = [run_layer(lid) for lid in ["L0", "L1", "L2", "L3", "L4", "L5"]]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        analyses = []
        for i, r in enumerate(results):
            layer_id = ["L0", "L1", "L2", "L3", "L4", "L5"][i]
            if isinstance(r, Exception):
                analyses.append({"layer_id": layer_id, "degraded": True,
                                  "summary": str(r)})
            else:
                analyses.append(r)

        ctx["steps"]["layers"] = {
            lid: ("ok" if not a.get("degraded") else "degraded")
            for lid, a in zip(["L0","L1","L2","L3","L4","L5"], analyses)
        }
        return analyses

    async def _step_consensus(
        self, ctx: dict, signals: list[dict], layer_analyses: list[dict],
    ) -> dict:
        try:
            consensus = await self._c.consensus_agent.run(
                signals, layer_analyses=layer_analyses,
            )
        except Exception as exc:
            _log.error("Consensus agent failed: %s", exc)
            ctx["errors"].append(f"consensus: {exc}")
            consensus = {"summary": "Consensus unavailable.", "consensus_strength": 0.3}

        ctx["steps"]["consensus"] = consensus.get("consensus_strength", 0.0)
        return consensus

    async def _step_judgment(
        self, ctx: dict, signals: list[dict],
        consensus: dict, layer_analyses: list[dict], date_str: str,
    ) -> dict:
        # ── Active learning: design high-value prediction targets ────
        active_designs = []
        try:
            from renzero_brain.query.active_learning import ActiveLearningPlanner
            from renzero_brain.core.namespace import individual_iri
            planner = ActiveLearningPlanner(
                self._c.engine, self._c.registry, self._c.cfg.pipeline.db_path,
            )
            critical_chains = [
                (individual_iri("hardware","cowos"),     individual_iri("hardware","nvidia-h200")),
                (individual_iri("hardware","cowos"),     individual_iri("hardware","nvidia-b200")),
                (individual_iri("hardware","hbm3e"),     individual_iri("hardware","nvidia-h200")),
                (individual_iri("regulation","us-ear"),  individual_iri("company", "smic")),
                (individual_iri("company",  "tsmc"),     individual_iri("hardware","cowos")),
            ]
            active_designs = planner.plan(signals, critical_chains=critical_chains)
            ctx["active_designs"]    = [d.statement for d in active_designs]
            ctx["active_design_eig"] = round(
                sum(d.expected_info_gain for d in active_designs), 4)
            _log.info("ActiveLearning: %d designs, EIG=%.4f bits",
                      len(active_designs), ctx["active_design_eig"])
        except Exception as exc:
            _log.warning("ActiveLearning failed (non-blocking): %s", exc)

        try:
            judgment = await self._c.synthesis_agent.run(
                signals,
                consensus=consensus,
                layer_analyses=layer_analyses,
                date_str=date_str,
                active_designs=active_designs,
            )
        except Exception as exc:
            _log.error("Synthesis agent failed: %s", exc)
            ctx["errors"].append(f"judgment: {exc}")
            judgment = {
                "statement": "Synthesis unavailable.",
                "alpha_band": {"low": 0.0, "mid": 0.1, "high": 0.2},
                "disagreement": 0.9, "aggregate_entailment": 0.2,
                "signal_clarity": "AMBIGUOUS",
                "evidence_signal_ids": [],
                "identifier": f"{date_str}-judgment",
            }

        clarity = judgment.get("signal_clarity", "AMBIGUOUS")
        if clarity not in ("AMBIGUOUS", "NOISE"):
            # Strip pipeline-only fields before passing to schema validator
            judgment_for_adapter = {
                k: v for k, v in judgment.items()
                if k not in ("signal_clarity", "consensus_snapshot")
            }
            result = self._c.adapter.judgment(judgment_for_adapter, agent_name="SynthesisAgent")
            if result.success:
                ctx["steps"]["judgment"] = "published"
                # Vector 1: capture ConsensusSnapshot immediately at issuance
                self._capture_consensus_snapshot(
                    judgment_id=judgment.get("identifier", f"{date_str}-judgment"),
                    raw_judgment=judgment,
                )
            else:
                ctx["steps"]["judgment"] = f"blocked:{result.stage_failed}"
                _log.warning("Judgment blocked at %s: %s", result.stage_failed, result.error)
        else:
            ctx["steps"]["judgment"] = f"skipped:{clarity}"
            _log.info("Judgment skipped (signal_clarity=%s)", clarity)

        ctx["judgment"] = judgment
        return judgment

    async def _step_critic(
        self, ctx: dict, signals: list[dict], consensus: dict, judgment: dict,
    ) -> None:
        try:
            verdict = await self._c.critic.run(
                signals, consensus=consensus, judgment=judgment,
            )
            ctx["steps"]["critic"] = verdict
            if verdict.get("verdict") == "fail":
                _log.warning("QualityCritic: FAIL (%s)", verdict.get("reason"))
        except Exception as exc:
            _log.warning("Critic failed (non-blocking): %s", exc)
            ctx["steps"]["critic"] = {"verdict": "skip", "reason": str(exc)}

    def _capture_consensus_snapshot(
        self, judgment_id: str, raw_judgment: dict,
        signals: Optional[list] = None,
    ) -> None:
        """Vector 1: persist ConsensusSnapshot + cross-validate against signal evidence."""
        try:
            from renzero_brain.persistence.consensus_snapshot import (
                ConsensusSnapshotStore, parse_consensus_snapshot_from_llm,
            )
            store = ConsensusSnapshotStore(self._c.cfg.pipeline.db_path)
            snap  = parse_consensus_snapshot_from_llm(judgment_id, raw_judgment)
            if snap:
                store.save(snap)
                _log.info("ConsensusSnapshot saved for judgment %s", judgment_id)

                # Cross-validate LLM consensus claim against signal evidence
                if signals:
                    from renzero_brain.persistence.consensus_validator import validate_in_pipeline
                    topic_kw = []
                    stmt = raw_judgment.get("statement","").lower()
                    for kw in ["cowos","h200","hbm3e","smic","tsmc","nvidia","export"]:
                        if kw in stmt:
                            topic_kw.append(kw)
                    validate_in_pipeline(
                        snap, signals,
                        topic_keywords=topic_kw,
                        db_path=self._c.cfg.pipeline.db_path,
                    )
            else:
                _log.warning(
                    "ConsensusSnapshot MISSING for judgment %s", judgment_id,
                )
            store.close()
        except Exception as exc:
            _log.error("ConsensusSnapshot capture failed: %s", exc)

    def _step_inference(self, ctx: dict) -> None:
        try:
            stats = self._c.engine.run_inference()
            ctx["steps"]["inference"] = stats
            _log.info(
                "Inference: %d custom + %d OWL-RL triples derived",
                sum(stats["rule_triples"].values()), stats["owl_rl_triples"],
            )
        except Exception as exc:
            _log.error("Inference failed: %s", exc)
            ctx["errors"].append(f"inference: {exc}")
            ctx["steps"]["inference"] = "failed"

    def _step_report(
        self, ctx: dict, date_str: str,
        signals: list[dict], layer_analyses: list[dict],
        consensus: dict, judgment: dict,
    ) -> None:
        output_dir = Path(self._c.cfg.pipeline.output_dir) / "judgments"
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / f"{date_str}.md"

        # Generate causal gap analysis
        gap_report = ""
        try:
            from renzero_brain.query.causal_signal_design import MeasurementGapAnalyzer
            from renzero_brain.core.namespace import individual_iri
            core_chains = [
                (individual_iri("hardware", "cowos"),      individual_iri("hardware", "nvidia-h200")),
                (individual_iri("hardware", "hbm3e"),      individual_iri("hardware", "nvidia-h200")),
                (individual_iri("regulation", "us-ear"),   individual_iri("company",  "smic")),
            ]
            gap_analyzer = MeasurementGapAnalyzer(self._c.engine, self._c.registry)
            profiles = gap_analyzer.analyze_batch(signals, core_chains)
            gap_report = gap_analyzer.gap_report(profiles)
        except Exception as exc:
            _log.debug("Gap report failed (non-blocking): %s", exc)

        report = _render_report(
            date_str, signals, layer_analyses, consensus, judgment, ctx,
            gap_report=gap_report,
        )
        report_path.write_text(report, encoding="utf-8")
        ctx["steps"]["report"] = str(report_path)
        _log.info("Report written: %s", report_path)


# ----------------------------------------------------------------
# Report renderer
# ----------------------------------------------------------------

def _render_report(
    date_str: str,
    signals: list[dict],
    layer_analyses: list[dict],
    consensus: dict,
    judgment: dict,
    ctx: dict,
    *,
    gap_report: str = "",
) -> str:
    clarity  = judgment.get("signal_clarity", "AMBIGUOUS")
    alpha    = judgment.get("alpha_band", {})
    good_layers = [a for a in layer_analyses if not a.get("degraded")]
    degraded    = [a["layer_id"] for a in layer_analyses if a.get("degraded")]

    lines = [
        f"# Renzero Brain -- Daily Intelligence Report",
        f"**Date:** {date_str}",
        f"**Signals:** {ctx['steps'].get('ingest', {}).get('ingested', 0)} ingested  |  "
        f"**Layers:** {len(good_layers)}/6 good",
        "",
    ]

    # Signal consensus diagnostic
    sig_summary = ctx.get("signal_summary", {})
    if sig_summary:
        lone_pct = sig_summary.get("lone_fraction", 0) * 100
        cons_pct = sig_summary.get("consensus_fraction", 0) * 100
        lines += [
            f"**Signal diversity:**  "
            f"{sig_summary.get('unique_stories', 0)} unique stories from "
            f"{sig_summary.get('total_signals', 0)} raw signals  |  "
            f"{cons_pct:.0f}% consensus (multi-source)  |  "
            f"{lone_pct:.0f}% lone (non-consensus candidates)",
            "",
        ]

    if degraded:
        lines += [f"> **Degraded layers:** {', '.join(degraded)}", ""]

    # Judgment
    lines += ["## Cognitive Alpha Judgment", ""]
    if clarity in ("AMBIGUOUS", "NOISE"):
        lines += [
            f"**Signal Clarity:** {clarity} -- No publishable judgment today.",
            "",
            f"> {judgment.get('statement', '')}",
            "",
        ]
    else:
        low  = alpha.get("low",  0)
        mid  = alpha.get("mid",  0)
        high = alpha.get("high", 0)
        lines += [
            f"**Signal Clarity:** {clarity}",
            f"**Alpha Band:** [{low:.2f}, **{mid:.2f}**, {high:.2f}]  "
            f"Disagreement: {judgment.get('disagreement', 0):.2f}  "
            f"Entailment: {judgment.get('aggregate_entailment', 0):.2f}",
            "",
            f"> {judgment.get('statement', '')}",
            "",
        ]

    # Consensus
    lines += [
        "## Cross-Layer Consensus",
        "",
        consensus.get("summary", "N/A"),
        f"",
        f"**Dominant constraint:** {consensus.get('dominant_constraint', 'N/A')}  "
        f"**Consensus strength:** {consensus.get('consensus_strength', 0):.2f}",
        "",
    ]

    # Layer breakdown
    lines += ["## Layer Breakdown", ""]
    for a in layer_analyses:
        lid    = a.get("layer_id", "?")
        td     = a.get("trend_direction", "STABLE")
        cp     = a.get("constraint_pressure", 0.0)
        status = "DEGRADED" if a.get("degraded") else f"{td} (pressure={cp:.2f})"
        summ   = a.get("summary", "")[:200]
        lines += [f"**{lid}** -- {status}", f"  {summ}", ""]

    # Active cascades from query
    try:
        cascades = ctx.get("_container_ref", {})
    except Exception:
        cascades = []

    # Pipeline health
    errors = ctx.get("errors", [])
    if errors:
        lines += ["## Pipeline Errors", ""]
        for e in errors:
            lines.append(f"- {e}")
        lines.append("")

    lines += [
        "---",
        f"*Generated by Renzero Brain v1.0 at {datetime.now(timezone.utc).isoformat()}*",
    ]

    if gap_report:
        lines += ["", "---", "", "## Causal Measurement Gaps", "", "```", gap_report, "```"]

    return "\n".join(lines)
