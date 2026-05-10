"""
Entry point: python -m renzero_brain [options]

Commands:
    run       -- run the daily pipeline (default)
    health    -- print agent health report
    cascade   -- print active cascades from the ontology
    query     -- run a named semantic query
    seed-info -- print seed statistics

Examples:
    python -m renzero_brain
    python -m renzero_brain --config /path/to/config.toml
    python -m renzero_brain health
    python -m renzero_brain cascade
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging setup -- always run before any imports that might log
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_log = logging.getLogger("renzero")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m renzero_brain",
        description="Renzero Brain -- Cognitive Alpha Engine",
    )
    p.add_argument(
        "command", nargs="?", default="run",
        choices=["run","health","cascade","seed-info","gradient","serve",
                 "annotate","verify","maturity","domain-template","load-domain"],
        help="Command to execute (default: run)",
    )
    p.add_argument("--port", type=int, default=7788)
    p.add_argument("--prediction-id", default=None)
    p.add_argument("--outcome", choices=["CONFIRMED","REFUTED","INCONCLUSIVE"], default=None)
    p.add_argument("--domain-file", default=None, help="Path to domain YAML for load-domain")
    p.add_argument(
        "--config", default="config.toml",
        help="Path to config file (default: ./config.toml)",
    )
    p.add_argument(
        "--date", default=None,
        help="Override analysis date (YYYY-MM-DD, default: today)",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG logging",
    )
    return p


async def cmd_run(container, args) -> int:
    from renzero_brain.run.pipeline import DailyRunner
    from datetime import datetime, timezone

    date = None
    if args.date:
        date = datetime.fromisoformat(args.date).replace(tzinfo=timezone.utc)

    runner = DailyRunner(container)
    try:
        ctx = await runner.run(date=date)
    finally:
        container.persist()
        container.close()

    errors = ctx.get("errors", [])
    report_path = ctx["steps"].get("report", "")
    judgment    = ctx.get("judgment", {})
    clarity     = judgment.get("signal_clarity", "AMBIGUOUS")

    print("\n" + "="*60)
    print(f"  Date:     {ctx['date']}")
    print(f"  Signals:  {ctx['steps'].get('ingest', {}).get('ingested', 0)}")
    print(f"  Clarity:  {clarity}")
    alpha = judgment.get("alpha_band", {})
    if clarity not in ("AMBIGUOUS", "NOISE"):
        print(f"  Alpha:    [{alpha.get('low',0):.2f}, "
              f"{alpha.get('mid',0):.2f}, {alpha.get('high',0):.2f}]")
        print(f"  Judgment: {judgment.get('statement','')[:100]}")
    print(f"  Report:   {report_path}")
    if errors:
        print(f"  Errors:   {len(errors)}")
        for e in errors[:3]:
            print(f"    - {e}")
    print("="*60)
    return 0 if not errors else 1


async def cmd_health(container, args) -> int:
    health = container.adapter.health()
    import json
    print(json.dumps(health, indent=2, default=str))
    container.close()
    return 0


async def cmd_cascade(container, args) -> int:
    container.engine.run_inference()
    cascades = container.engine.query.active_cascades()
    if not cascades:
        print("No active cascades detected.")
    else:
        print(f"{len(cascades)} active cascade(s):\n")
        from renzero_brain.core.namespace import short_form
        for c in cascades:
            src = str(c["source_layer"]).split("/")[-1]
            dws = [str(d).split("/")[-1] for d in c["downstream_layers"]]
            print(f"  {src}  ->  {', '.join(dws)}")
    container.close()
    return 0


async def cmd_maturity(container, args) -> int:
    """Run maturity assessment against the live database."""
    from renzero_brain.run.maturity import assess_maturity, render_report
    report = assess_maturity(container.cfg.pipeline.db_path)
    print(render_report(report))
    container.close()
    return 0


async def cmd_domain_template(container, args) -> int:
    """Print a blank domain YAML template."""
    from renzero_brain.domain.yaml_loader import domain_to_yaml_template
    print(domain_to_yaml_template())
    container.close()
    return 0


async def cmd_load_domain(container, args) -> int:
    """Load a YAML domain and print stats."""
    path = getattr(args, "domain_file", None)
    if not path:
        path = input("Path to domain YAML file: ").strip()
    if not path:
        print("No path provided.")
        container.close()
        return 1
    from renzero_brain.domain.yaml_loader import load_yaml_domain
    from renzero_brain.domain.base import load_domain as ld
    try:
        config = load_yaml_domain(path)
        engine, registry = ld(config)
        s = engine.stats()
        print(f"\nDomain loaded: {config.domain_name}")
        print(f"  Layers:   {len(config.layers())}")
        print(f"  Entities: {s['individuals']}")
        print(f"  Triples:  {sum(s['triples'].values())}")
        print(f"  Aliases:  {registry.stats()['registered_aliases']}")
        chains = config.critical_chains()
        if chains:
            src, tgt = chains[0]
            res = engine.causal.what_if(src, "DECREASE", "MEDIUM")
            print(f"  Causal test: DECREASE {str(src).split('/')[-1]} → {len(res.effects)} downstream effects")
        print("\n✓ Domain config is valid and loadable.")
    except Exception as exc:
        print(f"Error: {exc}")
        container.close()
        return 1
    container.close()
    return 0


async def cmd_serve(container, args) -> int:
    """Start the Provenance Browser web UI."""
    from renzero_brain.run.server import serve_async
    print(f"\nProvenance Browser starting at http://localhost:{args.port}")
    print("Press Ctrl+C to stop.\n")
    await serve_async(container, port=args.port)
    return 0


async def cmd_annotate(container, args) -> int:
    """Interactive failure annotation CLI."""
    from renzero_brain.persistence.irreversible_value import FailureTaxonomy
    ft      = FailureTaxonomy(container.cfg.pipeline.db_path)
    pending = ft.pending_annotation()

    if not pending:
        print("\n✓ 无待标注失败记录。")
        ft.close(); container.close()
        return 0

    print(f"\n待标注失败记录（{len(pending)} 条）\n")
    for i, p in enumerate(pending, 1):
        print(f"  [{i}] {p['prediction_id']:<30} | {p['failure_type']:<12} | {p['failure_ts'][:10]}")

    print()
    while True:
        sel = input("选择记录编号（1-{0}）或 q 退出: ".format(len(pending))).strip()
        if sel.lower() == 'q':
            break
        try:
            idx = int(sel) - 1
            if not 0 <= idx < len(pending):
                print("  无效编号。")
                continue
        except ValueError:
            print("  请输入数字。")
            continue

        rec = pending[idx]
        print(f"\n  预测 ID:   {rec['prediction_id']}")
        print(f"  失败类型:  {rec['failure_type']}")
        print(f"  失败时间:  {rec['failure_ts'][:19]}")
        print()

        annotation = input("  根因说明（必填）: ").strip()
        if not annotation:
            print("  根因说明不能为空，跳过。")
            continue

        condition  = input("  具体触发条件（可选，回车跳过）: ").strip() or None
        prevents   = input("  防止哪类未来预测（可选，回车跳过）: ").strip() or None

        ft.annotate(
            rec["failure_id"],
            human_annotation=annotation,
            condition_text=condition,
            annotation_by="cli_user",
            prevents_type=prevents,
        )

        gate = ft.layer_gate_status("ALL")
        print(f"\n  ✓ 已保存。未标注积压: {gate['unannotated']} 条")
        pending = ft.pending_annotation()
        if not pending:
            print("  ✓ 全部标注完成！")
            break
        print(f"  剩余 {len(pending)} 条。")

    ft.close(); container.close()
    return 0


async def cmd_verify(container, args) -> int:
    """Record a verification outcome for a prediction."""
    from renzero_brain.persistence.irreversible_value import (
        EvidencePropagate, FailureTaxonomy, FailureType, PredictionFailureRecord,
    )
    from renzero_brain.persistence.sqlite_store import SqliteStore

    prediction_id = args.prediction_id
    outcome       = args.outcome

    # Interactive mode if flags not provided
    if not prediction_id:
        prediction_id = input("预测 ID（judgment identifier）: ").strip()
    if not outcome:
        print("验证结果: [1] CONFIRMED  [2] REFUTED  [3] INCONCLUSIVE")
        sel = input("选择 (1/2/3): ").strip()
        outcome = {"1":"CONFIRMED","2":"REFUTED","3":"INCONCLUSIVE"}.get(sel,"INCONCLUSIVE")

    print(f"\n录入验证结果...")
    print(f"  预测: {prediction_id}")
    print(f"  结果: {outcome}")

    # Record in sqlite verification_results
    db = SqliteStore(container.cfg.pipeline.db_path)
    missed = (outcome == "REFUTED")
    db.record_verification(
        prediction_id=prediction_id,
        horizon_days=90,
        outcome=outcome,
        missed_alpha=missed,
    )
    db.close()

    # If refuted, prompt for failure taxonomy entry
    if outcome == "REFUTED":
        print()
        print("  预测被反驳。请分类失败类型：")
        print("  [1] TIMING  [2] DIRECTION  [3] MAGNITUDE")
        print("  [4] SCOPE   [5] CONSENSUS  [6] SIGNAL")
        sel = input("  选择 (1-6): ").strip()
        ftype_map = {
            "1": FailureType.TIMING, "2": FailureType.DIRECTION,
            "3": FailureType.MAGNITUDE, "4": FailureType.SCOPE,
            "5": FailureType.CONSENSUS, "6": FailureType.SIGNAL,
        }
        ftype = ftype_map.get(sel, FailureType.TIMING)
        ft = FailureTaxonomy(container.cfg.pipeline.db_path)
        rec = PredictionFailureRecord(
            prediction_id=prediction_id,
            failure_type=ftype,
        )
        ft.record_failure(rec)
        gate = ft.layer_gate_status("ALL")
        ft.close()
        print(f"  ✓ 失败记录已添加（{ftype.value}）")
        print(f"  未标注积压: {gate['unannotated']}（超过 10 将封锁新判断）")
        print(f"  运行 'python -m renzero_brain annotate' 完成标注")

    # Evidence propagation
    if outcome != "INCONCLUSIVE":
        from renzero_brain.core.namespace import individual_iri
        source_id = input("\n  因果链源实体 ID（如 cowos，回车跳过）: ").strip()
        target_id = input("  因果链目标实体 ID（如 nvidia-h200，回车跳过）: ").strip()
        if source_id and target_id:
            # Try common kinds
            ep = EvidencePropagate(container.engine, container.cfg.pipeline.db_path)
            for src_kind in ("hardware","company","regulation"):
                src_iri = str(individual_iri(src_kind, source_id))
                for tgt_kind in ("hardware","company","regulation"):
                    tgt_iri = str(individual_iri(tgt_kind, target_id))
                    r = ep.propagate(
                        prediction_id=prediction_id,
                        outcome=outcome,
                        source_entity_iri=src_iri,
                        target_entity_iri=tgt_iri,
                    )
                    if r.get("edges_updated", 0) > 0:
                        print(f"  ✓ EvidencePropagate: {r['edges_updated']} 条边已更新（NaturalGradient）")
                        break
                else:
                    continue
                break
            else:
                print("  ⚠ 未找到因果链，边权未更新")
            ep.close()

    print(f"\n✓ 验证结果 {outcome} 已记录。")
    container.close()
    return 0


async def cmd_gradient(container, args) -> int:
    """Show the evolutionary gradient report."""
    from renzero_brain.run.evolution_gradient import EvolutionGradient
    from renzero_brain.core.namespace import individual_iri
    eg = EvolutionGradient(container.engine, container.cfg.pipeline.db_path)
    critical_chains = [
        (individual_iri("hardware", "cowos"),       individual_iri("hardware", "nvidia-h200")),
        (individual_iri("hardware", "hbm3e"),       individual_iri("hardware", "nvidia-h200")),
        (individual_iri("regulation", "us-ear"),    individual_iri("company",  "smic")),
        (individual_iri("regulation","entity-list"),individual_iri("company","yangtze-memory")),
    ]
    report = eg.compute(lookback_days=90, critical_chains=critical_chains)
    print(report.summary())
    container.close()
    return 0


async def cmd_seed_info(container, args) -> int:
    from renzero_brain.domain.seed import ALL_ENTITY_SPECS, ALL_RELATION_SPECS
    from collections import Counter
    concepts = Counter(s.concept for s in ALL_ENTITY_SPECS)
    total_aliases = sum(len(s.aliases) for s in ALL_ENTITY_SPECS)
    print(f"\nDomain seed statistics:")
    print(f"  Entities:  {len(ALL_ENTITY_SPECS)}")
    print(f"  Relations: {len(ALL_RELATION_SPECS)}")
    print(f"  Aliases:   {total_aliases}")
    print(f"\n  By concept:")
    for c, n in sorted(concepts.items(), key=lambda x: -x[1]):
        print(f"    {c:25s} {n}")
    reg_stats = container.registry.stats()
    print(f"\n  Registry (live):")
    print(f"    Registered IRIs:    {reg_stats['registered_iris']}")
    print(f"    Registered aliases: {reg_stats['registered_aliases']}")
    engine_stats = container.engine.stats()
    print(f"\n  Engine (live):")
    print(f"    Concepts:    {engine_stats['concepts']}")
    print(f"    Individuals: {engine_stats['individuals']}")
    print(f"    Triples:     {engine_stats['triples']}")
    container.close()
    return 0


async def main_async(args) -> int:
    from renzero_brain.run.config    import Config
    from renzero_brain.run.container import AppContainer

    cfg = Config.load(args.config if Path(args.config).exists() else None)

    # For non-run commands we don't need feeds / API keys
    if args.command != "run":
        cfg.feeds = cfg.feeds or []

    try:
        container = AppContainer(cfg)
    except Exception as exc:
        _log.error("Failed to initialise container: %s", exc)
        return 1

    dispatch = {
        "run":             cmd_run,
        "health":          cmd_health,
        "cascade":         cmd_cascade,
        "seed-info":       cmd_seed_info,
        "gradient":        cmd_gradient,
        "serve":           cmd_serve,
        "annotate":        cmd_annotate,
        "verify":          cmd_verify,
        "maturity":        cmd_maturity,
        "domain-template": cmd_domain_template,
        "load-domain":     cmd_load_domain,
    }
    return await dispatch[args.command](container, args)


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
