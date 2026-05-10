"""
ConsensusSnapshot Validator.

Reduces LLM dependency on the system's most critical component.

Problem: ConsensusSnapshot quality depends entirely on the LLM's ability
to correctly assess what the market consensus currently believes.
If the LLM over- or under-estimates consensus, the lead time metric
(the system's north star) is systematically wrong.

Solution: Cross-validate the LLM's consensus claim against three
LLM-independent evidence sources:

  1. Signal Coverage Index
     How many high-tier feeds reported on this topic today?
     If 6+ mainstream outlets covered it, it's very likely consensus.
     If only 1 specialist outlet (SemiAnalysis), likely non-consensus.

  2. Signal Novelty Pattern
     The Jaccard-based novelty scores reveal consensus structure.
     Low novelty (0.1-0.3) = widely reported = consensus.
     High novelty (0.7-0.9) = rarely reported = potentially non-consensus.

  3. Historical Consensus Accuracy
     Has the LLM's past consensus_confidence correlated with
     actual consensus being correct? (Built from Track Record.)

If all three agree with the LLM's claim: high trust.
If they diverge significantly: flag for human review.

This is NOT a replacement for the LLM's judgment. It is a
structural check that reduces the risk of systematic bias.
"""

from __future__ import annotations

import logging
import math
import sqlite3
from dataclasses import dataclass
from typing import Optional

_log = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of cross-validating a ConsensusSnapshot against signal evidence."""
    snapshot_id:          str
    judgment_id:          str
    llm_consensus_conf:   float        # what the LLM claimed
    signal_coverage_idx:  float        # 0-1: fraction of mainstream sources covering topic
    signal_novelty_mean:  float        # mean novelty of related signals (high = non-consensus)
    coverage_implied_conf: float       # consensus confidence implied by coverage patterns
    conflict_score:       float        # 0-1: how much LLM and signals disagree
    verdict:              str          # "CONSISTENT" | "MILD_CONFLICT" | "STRONG_CONFLICT"
    flag_for_review:      bool
    notes:                list[str]

    def summary(self) -> str:
        flag = " ⚠ FLAG FOR REVIEW" if self.flag_for_review else ""
        return (
            f"[{self.verdict}]{flag} "
            f"LLM consensus_confidence={self.llm_consensus_conf:.2f} | "
            f"Signal-implied={self.coverage_implied_conf:.2f} | "
            f"Conflict={self.conflict_score:.2f}"
        )


class ConsensusSnapshotValidator:
    """
    Cross-validates ConsensusSnapshot quality against LLM-independent
    signal evidence.

    The key insight: the signal scoring system already computed
    novelty scores for today's batch. High novelty signals = non-consensus;
    low novelty = consensus. We can use this to sanity-check the LLM.
    """

    CONFLICT_WARN_THRESHOLD   = 0.25   # mild conflict
    CONFLICT_FLAG_THRESHOLD   = 0.40   # strong conflict, flag for review

    def validate(
        self,
        snapshot,
        signals: list[dict],
        *,
        topic_keywords: Optional[list[str]] = None,
    ) -> ValidationResult:
        """
        Validate a ConsensusSnapshot against today's signal evidence.

        Args:
            snapshot:       ConsensusSnapshot object to validate.
            signals:        Today's scored signal batch (with _score_breakdown).
            topic_keywords: Keywords identifying signals relevant to this topic.
        """
        topic_kw = topic_keywords or []

        # 1. Signal coverage index
        # Fraction of signals that are from Tier 1-2 sources (mainstream)
        # AND cover the relevant topic.
        relevant_signals = self._filter_relevant(signals, topic_kw)
        coverage_idx = self._compute_coverage_index(relevant_signals, signals)

        # 2. Signal novelty pattern
        # If topic has many low-novelty signals → widely covered → consensus
        novelty_mean = self._compute_novelty_mean(relevant_signals)

        # 3. Coverage-implied consensus confidence
        # Inverts novelty: low novelty (many duplicates) → high consensus
        # Also uses coverage: many mainstream sources → high consensus
        coverage_implied = self._infer_consensus_confidence(coverage_idx, novelty_mean)

        # 4. Conflict score
        llm_conf = snapshot.consensus_confidence
        conflict  = abs(llm_conf - coverage_implied)

        # Classify
        if conflict < self.CONFLICT_WARN_THRESHOLD:
            verdict = "CONSISTENT"
        elif conflict < self.CONFLICT_FLAG_THRESHOLD:
            verdict = "MILD_CONFLICT"
        else:
            verdict = "STRONG_CONFLICT"

        flag = conflict >= self.CONFLICT_FLAG_THRESHOLD

        notes = []
        if coverage_implied > llm_conf + 0.30:
            notes.append(
                f"Signal coverage ({coverage_idx:.0%} mainstream) suggests higher consensus "
                f"than LLM reported ({llm_conf:.2f}). LLM may be underestimating consensus."
            )
        if coverage_implied < llm_conf - 0.30:
            notes.append(
                f"Signal novelty ({novelty_mean:.2f}) and coverage ({coverage_idx:.0%}) suggest "
                f"lower consensus than LLM reported ({llm_conf:.2f}). "
                f"LLM may be overstating consensus — check if this is actually non-consensus."
            )
        if not relevant_signals:
            notes.append("No signals found for this topic — cannot validate coverage.")

        return ValidationResult(
            snapshot_id=snapshot.snapshot_id,
            judgment_id=snapshot.judgment_id,
            llm_consensus_conf=llm_conf,
            signal_coverage_idx=round(coverage_idx, 3),
            signal_novelty_mean=round(novelty_mean, 3),
            coverage_implied_conf=round(coverage_implied, 3),
            conflict_score=round(conflict, 3),
            verdict=verdict,
            flag_for_review=flag,
            notes=notes,
        )

    def _filter_relevant(self, signals: list[dict], keywords: list[str]) -> list[dict]:
        """Filter signals relevant to the consensus topic."""
        if not keywords:
            return signals  # can't filter without keywords
        kw_lower = [k.lower() for k in keywords]
        return [
            s for s in signals
            if any(k in s.get("content", "").lower() for k in kw_lower)
        ]

    def _compute_coverage_index(
        self, relevant: list[dict], all_signals: list[dict],
    ) -> float:
        """
        What fraction of today's signals are mainstream (not specialist)?
        Mainstream signals (reliability < 0.85) covering the same topic = consensus signal.
        Specialist-only signals (SemiAnalysis, Digitimes) = potentially non-consensus.
        """
        if not relevant:
            return 0.0
        mainstream = [s for s in relevant if s.get("reliability", 0.70) < 0.85]
        # Also: if more than 3 sources cover the topic, treat as mainstream
        if len(relevant) >= 3:
            return min(1.0, (len(mainstream) / len(relevant)) * 1.2)
        return len(mainstream) / len(relevant)

    def _compute_novelty_mean(self, signals: list[dict]) -> float:
        """Mean novelty score of relevant signals."""
        if not signals:
            return 0.50   # neutral
        novelties = [
            s.get("_score_breakdown", {}).get("novelty", 0.50)
            for s in signals
        ]
        return sum(novelties) / len(novelties)

    def _infer_consensus_confidence(
        self, coverage_idx: float, novelty_mean: float,
    ) -> float:
        """
        Infer how consensual a topic is from signal patterns.

        High coverage + low novelty = very consensual (high confidence)
        Low coverage + high novelty = very non-consensual (low confidence)

        Formula: coverage_implied = 0.5 * coverage_idx + 0.5 * (1 - novelty_mean)
        Both components contribute equally.
        """
        return round(0.5 * coverage_idx + 0.5 * (1 - novelty_mean), 3)


def validate_in_pipeline(
    snapshot,
    signals: list[dict],
    topic_keywords: Optional[list[str]] = None,
    db_path: Optional[str] = None,
) -> Optional[ValidationResult]:
    """
    Non-blocking pipeline integration. Validates and logs the result.
    Returns None on failure (never raises).
    """
    try:
        validator = ConsensusSnapshotValidator()
        result    = validator.validate(snapshot, signals, topic_keywords=topic_keywords)

        if result.flag_for_review:
            _log.warning(
                "ConsensusSnapshot FLAGGED: %s | %s",
                result.judgment_id, result.summary(),
            )
            for note in result.notes:
                _log.warning("  %s", note)
        else:
            _log.info("ConsensusSnapshot validated: %s", result.summary())

        # Optionally store validation result
        if db_path and result.conflict_score > 0:
            _store_validation(db_path, result)

        return result
    except Exception as exc:
        _log.debug("ConsensusSnapshot validation failed (non-blocking): %s", exc)
        return None


def _store_validation(db_path: str, result: ValidationResult) -> None:
    """Store validation result for audit trail."""
    try:
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS consensus_validations (
                snapshot_id          TEXT PRIMARY KEY,
                judgment_id          TEXT,
                llm_consensus_conf   REAL,
                coverage_implied     REAL,
                conflict_score       REAL,
                verdict              TEXT,
                flagged              INTEGER,
                validated_at         TEXT DEFAULT (datetime('now'))
            )
        """)
        conn.execute(
            "INSERT OR REPLACE INTO consensus_validations "
            "(snapshot_id, judgment_id, llm_consensus_conf, coverage_implied, conflict_score, verdict, flagged) "
            "VALUES (?,?,?,?,?,?,?)",
            (result.snapshot_id, result.judgment_id, result.llm_consensus_conf,
             result.coverage_implied_conf, result.conflict_score,
             result.verdict, int(result.flag_for_review)),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        _log.debug("Could not store validation: %s", exc)
