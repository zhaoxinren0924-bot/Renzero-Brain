"""
Maturity Assessment for Renzero Brain.

Reads real data from the SQLite database and reports
where the system is on five maturity dimensions:

  1. Track Record Depth    (how many verified predictions)
  2. Prediction Accuracy   (fraction confirmed)
  3. Consensus Lead Time   (median days ahead of market)
  4. Causal Calibration    (are edge weights learning?)
  5. Failure Understanding (do we know how we fail?)

Also computes three milestone thresholds:
  - SHOWABLE: can demonstrate to potential users
  - SELLABLE: can charge money
  - SCALABLE: can expand to new domains

Usage:
    python -m renzero_brain maturity
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class MaturitySignal:
    name:        str
    level:       int           # 0-4
    value:       str           # human-readable current value
    threshold_2: str           # what Level 2 requires
    threshold_3: str           # what Level 3 requires (commercial ready)
    threshold_4: str           # what Level 4 requires (mature)
    note:        str = ""


@dataclass
class MaturityReport:
    signals:          list[MaturitySignal]
    overall_level:    int       # min of all signal levels
    showable:         bool
    sellable:         bool
    scalable:         bool
    total_predictions: int
    verified:         int
    north_star:       Optional[float]   # median lead days


def assess_maturity(db_path: str) -> MaturityReport:
    """
    Run maturity assessment against the live SQLite database.
    Returns a MaturityReport with level scores and milestone flags.
    """
    db_path = str(db_path)
    if not Path(db_path).exists():
        return _empty_report()

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    signals = [
        _assess_track_record_depth(conn),
        _assess_accuracy(conn),
        _assess_lead_time(conn),
        _assess_calibration(conn),
        _assess_failure_understanding(conn),
    ]

    conn.close()

    overall = min(s.level for s in signals)
    showable = all(s.level >= 1 for s in signals[:2])           # depth + accuracy started
    sellable = (signals[0].level >= 3                            # 30+ predictions
                and signals[1].level >= 3                        # 65%+ accuracy
                and signals[2].level >= 2)                       # 7+ days lead
    scalable = all(s.level >= 4 for s in signals)

    # North star: median lead time
    lead_sig = signals[2]
    try:
        ns = float(lead_sig.value.split()[0])
    except Exception:
        ns = None

    # Stats for header
    dep = signals[0]
    try:
        total = int(dep.value.split("/")[1]) if "/" in dep.value else 0
        verified = int(dep.value.split("/")[0]) if "/" in dep.value else 0
    except Exception:
        total = verified = 0

    return MaturityReport(
        signals=signals, overall_level=overall,
        showable=showable, sellable=sellable, scalable=scalable,
        total_predictions=total, verified=verified, north_star=ns,
    )


def _empty_report() -> MaturityReport:
    signals = [
        MaturitySignal("Track Record Depth",0,"0 predictions","10+ verified","30+ verified","100+ verified"),
        MaturitySignal("Prediction Accuracy",0,"no data","60%","65%","75%"),
        MaturitySignal("Consensus Lead Time",0,"no data","7 days","14 days","21 days"),
        MaturitySignal("Causal Calibration",0,"no data","3+ verifications","25% edges calibrated","calibration error <15%"),
        MaturitySignal("Failure Understanding",0,"no data","failures recorded","dominant type found","patterns drive improvements"),
    ]
    return MaturityReport(signals=signals, overall_level=0,
        showable=False, sellable=False, scalable=False,
        total_predictions=0, verified=0, north_star=None)


def _assess_track_record_depth(conn) -> MaturitySignal:
    try:
        total = conn.execute("SELECT COUNT(*) FROM verification_results").fetchone()[0]
        verified = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE outcome IN ('CONFIRMED','REFUTED')"
        ).fetchone()[0]
        confirmed = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE outcome='CONFIRMED'"
        ).fetchone()[0]
    except Exception:
        total = verified = confirmed = 0

    level = 0
    if verified >= 1:  level = 1
    if verified >= 10: level = 2
    if verified >= 30: level = 3
    if verified >= 100: level = 4

    return MaturitySignal(
        name="Track Record Depth",
        level=level,
        value=f"{verified}/{total} verified",
        threshold_2="10+ verified predictions",
        threshold_3="30+ verified predictions (statistical significance)",
        threshold_4="100+ verified predictions (stable calibration)",
        note="Run 'python -m renzero_brain verify' after each prediction resolves" if verified == 0 else "",
    )


def _assess_accuracy(conn) -> MaturitySignal:
    try:
        confirmed = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE outcome='CONFIRMED'"
        ).fetchone()[0]
        refuted = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE outcome='REFUTED'"
        ).fetchone()[0]
        total = confirmed + refuted
    except Exception:
        confirmed = refuted = total = 0

    if total == 0:
        return MaturitySignal("Prediction Accuracy", 0, "no data yet",
            "60%+ (10+ predictions needed)","65%+ (30+ predictions needed)","75%+",
            note="Need verified predictions before accuracy can be calculated")

    acc = confirmed / total
    level = 0
    if acc >= 0.55: level = 1
    if acc >= 0.60: level = 2
    if acc >= 0.65: level = 3
    if acc >= 0.75: level = 4

    # Wilson confidence interval (n>0)
    z = 1.645  # 90% CI
    ci_low = max(0, (acc + z*z/(2*total) - z*math.sqrt(acc*(1-acc)/total + z*z/(4*total*total))) / (1 + z*z/total))
    ci_hi  = min(1, (acc + z*z/(2*total) + z*math.sqrt(acc*(1-acc)/total + z*z/(4*total*total))) / (1 + z*z/total))

    return MaturitySignal(
        name="Prediction Accuracy",
        level=level,
        value=f"{acc:.0%} ({confirmed}/{total}, 90% CI: {ci_low:.0%}-{ci_hi:.0%})",
        threshold_2="60% accuracy (10+ predictions)",
        threshold_3="65% accuracy (30+ predictions, p<0.05 vs random)",
        threshold_4="75%+ accuracy",
        note=f"Need {max(0, 30-total)} more verified predictions for statistical significance" if total < 30 else "",
    )


def _assess_lead_time(conn) -> MaturitySignal:
    try:
        rows = conn.execute(
            "SELECT lead_days FROM source_timing_records WHERE lead_days IS NOT NULL ORDER BY lead_days"
        ).fetchall()
        lead_days = [r[0] for r in rows if r[0] is not None]
    except Exception:
        lead_days = []

    if not lead_days:
        return MaturitySignal(
            "Consensus Lead Time", 0, "no data yet",
            "Median ≥ 7 days", "Median ≥ 14 days", "Median ≥ 21 days",
            note="Set market_consensus_ts in source_timing_records when predictions are verified",
        )

    n = len(lead_days)
    median = sorted(lead_days)[n // 2]
    p25 = sorted(lead_days)[n // 4]
    p75 = sorted(lead_days)[3 * n // 4]

    level = 0
    if n >= 5:  level = 1
    if median >= 7:  level = 2
    if median >= 14: level = 3
    if median >= 21: level = 4

    return MaturitySignal(
        name="Consensus Lead Time",
        level=level,
        value=f"{median:.1f} days median (p25={p25:.1f}, p75={p75:.1f}, n={n})",
        threshold_2="Median ≥ 7 days (meaningful non-consensus)",
        threshold_3="Median ≥ 14 days (clear alpha)",
        threshold_4="Median ≥ 21 days (SemiAnalysis-class)",
        note="This is the north star metric: if it's <7 days, the system is predicting consensus, not discovering it" if median < 7 else "",
    )


def _assess_calibration(conn) -> MaturitySignal:
    try:
        total_updates = conn.execute("SELECT COUNT(*) FROM edge_confidence_log").fetchone()[0]
        edges_with_3plus = conn.execute(
            "SELECT COUNT(*) FROM ("
            "  SELECT edge_subject||edge_object, COUNT(*) as n FROM edge_confidence_log GROUP BY edge_subject,edge_object HAVING n>=3"
            ")"
        ).fetchone()[0]
        total_edges = conn.execute(
            "SELECT COUNT(DISTINCT edge_subject||edge_object) FROM edge_confidence_log"
        ).fetchone()[0]
    except Exception:
        total_updates = edges_with_3plus = total_edges = 0

    if total_updates == 0:
        return MaturitySignal(
            "Causal Model Calibration", 0, "no edge updates yet",
            "First real verification updates an edge", "25%+ edges have 3+ verifications", "Calibration error <15%",
            note="Every 'verify' command updates causal edge weights via natural gradient",
        )

    pct_calibrated = edges_with_3plus / max(total_edges, 1)
    level = 0
    if total_updates >= 1:   level = 1
    if pct_calibrated >= 0.10: level = 2
    if pct_calibrated >= 0.25: level = 3
    if pct_calibrated >= 0.50: level = 4   # rough proxy for calibration error <15%

    return MaturitySignal(
        name="Causal Model Calibration",
        level=level,
        value=f"{total_updates} edge updates, {edges_with_3plus}/{total_edges} edges with 3+ verifications ({pct_calibrated:.0%})",
        threshold_2="Any edge updated by real verification",
        threshold_3="25%+ of edges have ≥3 real verifications",
        threshold_4="50%+ edges calibrated (proxy for calibration error <15%)",
        note="",
    )


def _assess_failure_understanding(conn) -> MaturitySignal:
    try:
        total_failures = conn.execute("SELECT COUNT(*) FROM prediction_failure_records").fetchone()[0]
        annotated = conn.execute(
            "SELECT COUNT(*) FROM prediction_failure_records WHERE human_annotation IS NOT NULL"
        ).fetchone()[0]
        # Dominant failure type
        rows = conn.execute(
            "SELECT failure_type, COUNT(*) as n FROM prediction_failure_records GROUP BY failure_type ORDER BY n DESC LIMIT 1"
        ).fetchone()
        dominant = rows[0] if rows else None
        dominant_count = rows[1] if rows else 0
    except Exception:
        total_failures = annotated = dominant_count = 0
        dominant = None

    if total_failures == 0:
        return MaturitySignal(
            "Failure Understanding", 0, "no failures recorded yet",
            "First failure recorded and classified", "Dominant failure type identified (10+ failures)", "Failure patterns driving parameter improvements",
            note="Failures are data, not setbacks — record them via 'verify' → REFUTED",
        )

    annotation_rate = annotated / max(total_failures, 1)
    level = 0
    if total_failures >= 1:    level = 1
    if total_failures >= 5 and annotation_rate >= 0.6:  level = 2
    if total_failures >= 10 and dominant and dominant_count >= 3: level = 3
    if level == 3 and annotation_rate >= 0.9: level = 4

    dominant_str = f"dominant={dominant}({dominant_count})" if dominant else "no pattern yet"

    return MaturitySignal(
        name="Failure Understanding",
        level=level,
        value=f"{total_failures} failures, {annotated} annotated ({annotation_rate:.0%}), {dominant_str}",
        threshold_2="5+ failures with 60%+ annotation rate",
        threshold_3="10+ failures, dominant type identified",
        threshold_4="90%+ annotation rate, patterns driving improvements",
        note="Run 'python -m renzero_brain annotate' to keep annotation backlog clear" if annotation_rate < 0.8 and total_failures > 0 else "",
    )


# ── Renderer ────────────────────────────────────────────────────────

LEVEL_BAR  = ["○○○○", "●○○○", "●●○○", "●●●○", "●●●●"]
LEVEL_LABEL = ["Not started", "Beginning", "Developing", "Commercial ready", "Mature"]


def render_report(report: MaturityReport) -> str:
    lines = [
        "═══════════════════════════════════════════════════════",
        "  RENZERO BRAIN — MATURITY ASSESSMENT",
        "═══════════════════════════════════════════════════════",
        "",
    ]

    # Milestones
    milestones = [
        ("SHOWABLE", report.showable,  "Can demonstrate to potential users"),
        ("SELLABLE", report.sellable,  "Can charge money (30+ predictions, 65%+, 7+ day lead)"),
        ("SCALABLE", report.scalable,  "Can expand to new domains"),
    ]
    lines.append("  Milestone status:")
    for label, achieved, desc in milestones:
        mark = "✓" if achieved else "○"
        lines.append(f"  {mark} {label:<10} {desc}")
    lines.append("")

    # North star
    if report.north_star is not None:
        lines.append(f"  North star: {report.north_star:.1f} days consensus lead time")
    else:
        lines.append("  North star: — (no lead time data yet)")
    lines.append("")

    # Five signals
    lines.append("  Five maturity signals:")
    lines.append("")
    for sig in report.signals:
        bar   = LEVEL_BAR[sig.level]
        label = LEVEL_LABEL[sig.level]
        lines.append(f"  {bar}  {sig.name}")
        lines.append(f"          Level {sig.level}/4 — {label}")
        lines.append(f"          Now: {sig.value}")
        if sig.level < 4:
            next_threshold = [sig.threshold_2, sig.threshold_3, sig.threshold_4][min(sig.level, 2)]
            lines.append(f"          Next: {next_threshold}")
        if sig.note:
            lines.append(f"          → {sig.note}")
        lines.append("")

    # What to do next
    lines.append("  What to do next:")
    min_sig = min(report.signals, key=lambda s: s.level)
    if min_sig.level == 0:
        lines.append(f"  The weakest signal is '{min_sig.name}' (Level 0).")
        lines.append(f"  Start there: {min_sig.threshold_2}")
    elif not report.sellable:
        gaps = [(s.name, s.threshold_3) for s in report.signals if s.level < 3]
        for name, thr in gaps[:2]:
            lines.append(f"  {name}: {thr}")
    else:
        lines.append("  System is commercially ready. Focus on customer acquisition, not development.")

    lines.append("")
    lines.append("═══════════════════════════════════════════════════════")
    return "\n".join(lines)
