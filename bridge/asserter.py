"""
Asserter -- high-level helpers for typical Renzero Brain assertion patterns.

The raw OntologyEngine API works with IRIs and individual triples. This is
correct but verbose. The Asserter wraps common workflows in one-line calls:

    asserter.signal(
        signal_id="rss-2026-04-15-001",
        kind="market",
        content="TSMC Q1 capex revised down 8%",
        reliability=0.85,
        mentions=[tsmc_iri, cowos_iri],
    )

    asserter.layer_state(layer_id="L2", state="ACCELERATING")

    asserter.judgment(
        statement="CoWoS shortage will pressure H200 supply through Q3",
        alpha_low=0.31, alpha_mid=0.52, alpha_high=0.67,
        disagreement=0.14,
        evidence=[signal1_iri, signal2_iri],
        aggregate_entailment=0.79,
    )
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

from rdflib import URIRef

from renzero_brain.core.exceptions import ValidationError
from renzero_brain.core.graph_store import Provenance
from renzero_brain.core.namespace   import (
    concept_iri, relation_iri, property_iri,
)

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


# -- concept lookups -----------------------------------------------

_SIGNAL_KIND_MAP: dict[str, URIRef] = {
    "market":    concept_iri("MarketSignal"),
    "policy":    concept_iri("PolicySignal"),
    "technical": concept_iri("TechnicalSignal"),
}

_LAYER_MAP: dict[str, URIRef] = {
    "L0": concept_iri("L0EnergySupply"),
    "L1": concept_iri("L1GridConstraint"),
    "L2": concept_iri("L2ComputeCapacity"),
    "L3": concept_iri("L3ModelEfficiency"),
    "L4": concept_iri("L4AppMonetization"),
    "L5": concept_iri("L5MacroRegime"),
}

_TREND_MAP: dict[str, URIRef] = {
    "ACCELERATING": concept_iri("AcceleratingTrend"),
    "STABLE":       concept_iri("StableTrend"),
    "DECELERATING": concept_iri("DeceleratingTrend"),
    "REVERSING":    concept_iri("ReversingTrend"),
}


class Asserter:
    """
    Convenience wrapper around OntologyEngine for typical assertion patterns.

    Every method returns the IRI of the created/updated individual so callers
    can chain assertions without re-querying.
    """

    def __init__(self, engine: "OntologyEngine") -> None:
        self._engine = engine

    # ============================================================
    # Signal assertions
    # ============================================================

    def signal(
        self,
        *,
        signal_id: str,
        kind: str = "market",
        content: str,
        reliability: float,
        timestamp: Optional[datetime] = None,
        mentions: Optional[list[URIRef]] = None,
        affects: Optional[list[URIRef]] = None,
        asserted_by: str = "ingest_agent",
    ) -> URIRef:
        """Assert a Signal with content, reliability, mentions/affects relations."""
        if kind not in _SIGNAL_KIND_MAP:
            raise ValidationError(
                f"Unknown signal kind: {kind!r}. Valid: {list(_SIGNAL_KIND_MAP)}"
            )
        if not (0.0 <= reliability <= 1.0):
            raise ValidationError(f"reliability must be in [0,1], got {reliability}")

        prov = Provenance(asserted_by=asserted_by, confidence=reliability)
        signal_iri = self._engine.create_individual(
            kind="signal",
            concept=_SIGNAL_KIND_MAP[kind],
            identifier=signal_id,
            also_typed_as=[concept_iri("Signal")],
            provenance=prov,
        )
        self._engine.assert_data_property(
            signal_iri, property_iri("hasContent"), content, provenance=prov,
        )
        self._engine.assert_data_property(
            signal_iri, property_iri("hasReliability"), float(reliability), provenance=prov,
        )
        self._engine.assert_data_property(
            signal_iri, property_iri("hasTimestamp"),
            timestamp or datetime.now(timezone.utc), provenance=prov,
        )

        for ent in (mentions or []):
            self._engine.assert_relation(
                signal_iri, relation_iri("mentions"), ent, provenance=prov,
            )
        for ent in (affects or []):
            self._engine.assert_relation(
                signal_iri, relation_iri("affects"), ent, provenance=prov,
            )
        return signal_iri

    # ============================================================
    # Entity assertions (companies, hardware, etc.)
    # ============================================================

    def entity(
        self,
        *,
        kind: str,
        concept: URIRef,
        identifier: str,
        also_typed_as: Optional[list[URIRef]] = None,
        asserted_by: str = "domain_loader",
    ) -> URIRef:
        """Generic entity creation. Use this for one-off domain entities."""
        return self._engine.create_individual(
            kind=kind, concept=concept, identifier=identifier,
            also_typed_as=also_typed_as,
            provenance=Provenance(asserted_by=asserted_by),
        )

    def causal_link(
        self,
        cause: URIRef,
        effect: URIRef,
        *,
        evidence: Optional[list[URIRef]] = None,
        confidence: float = 1.0,
        asserted_by: str = "synthesis_agent",
    ) -> None:
        """Assert that cause causes effect (transitive relation)."""
        prov = Provenance(
            asserted_by=asserted_by,
            confidence=confidence,
            evidence_iris=evidence or [],
        )
        self._engine.assert_relation(
            cause, relation_iri("causes"), effect, provenance=prov,
        )

    # ============================================================
    # Layer state assertions
    # ============================================================

    def layer_state(
        self,
        *,
        layer_id: str,
        state: str,
        layer_iri: Optional[URIRef] = None,
        asserted_by: str = "layer_agent",
    ) -> URIRef:
        """
        Assert that a layer is in a given trend state.
        layer_id resolves to an existing archetype individual unless layer_iri is provided.
        """
        if state not in _TREND_MAP:
            raise ValidationError(f"Unknown state: {state!r}. Valid: {list(_TREND_MAP)}")
        if layer_id not in _LAYER_MAP:
            raise ValidationError(f"Unknown layer: {layer_id!r}. Valid: {list(_LAYER_MAP)}")

        if layer_iri is None:
            # use archetype individual seeded by bootstrap
            from renzero_brain.core.namespace import individual_iri
            layer_iri = individual_iri("layer-archetype", layer_id.lower())

        prov = Provenance(asserted_by=asserted_by)
        self._engine.assert_relation(
            layer_iri, relation_iri("hasState"), _TREND_MAP[state], provenance=prov,
        )
        return layer_iri

    # ============================================================
    # Intelligence assertions
    # ============================================================

    def judgment(
        self,
        *,
        statement: str,
        alpha_low: float, alpha_mid: float, alpha_high: float,
        disagreement: float,
        evidence: list[URIRef],
        aggregate_entailment: float,
        identifier: Optional[str] = None,
        asserted_by: str = "synthesis_agent",
    ) -> URIRef:
        """
        Assert a Judgment with alpha band, disagreement, and evidence chain.

        Validates the v3.0 PRD invariants:
            - alpha_low <= alpha_mid <= alpha_high
            - disagreement <= 0.3 (else this should be a Warning, not a Judgment)
            - aggregate_entailment >= 0.70 (else the judgment must not be published)
        """
        if not (alpha_low <= alpha_mid <= alpha_high):
            raise ValidationError(
                f"alpha band must be ordered: {alpha_low} <= {alpha_mid} <= {alpha_high}"
            )
        if disagreement > 0.3:
            raise ValidationError(
                f"disagreement {disagreement} > 0.3 -- emit a Warning instead of Judgment"
            )
        if aggregate_entailment < 0.70:
            raise ValidationError(
                f"aggregate_entailment {aggregate_entailment} < 0.70 -- judgment must not publish"
            )

        prov = Provenance(
            asserted_by=asserted_by,
            confidence=aggregate_entailment,
            evidence_iris=evidence,
        )
        judgment_iri = self._engine.create_individual(
            kind="judgment", concept=concept_iri("Judgment"),
            identifier=identifier,
            also_typed_as=[concept_iri("Intelligence")],
            provenance=prov,
        )
        self._engine.assert_data_property(
            judgment_iri, property_iri("hasStatement"), statement, provenance=prov,
        )
        self._engine.assert_data_property(
            judgment_iri, property_iri("hasAlphaBandLow"), float(alpha_low), provenance=prov,
        )
        self._engine.assert_data_property(
            judgment_iri, property_iri("hasAlphaBandMid"), float(alpha_mid), provenance=prov,
        )
        self._engine.assert_data_property(
            judgment_iri, property_iri("hasAlphaBandHigh"), float(alpha_high), provenance=prov,
        )
        self._engine.assert_data_property(
            judgment_iri, property_iri("hasDisagreement"), float(disagreement), provenance=prov,
        )
        self._engine.assert_data_property(
            judgment_iri, property_iri("hasAggregateEntailment"),
            float(aggregate_entailment), provenance=prov,
        )
        self._engine.assert_data_property(
            judgment_iri, property_iri("hasConfidence"),
            float(aggregate_entailment), provenance=prov,
        )

        for sig in evidence:
            self._engine.assert_relation(
                judgment_iri, relation_iri("supportedBy"), sig, provenance=prov,
            )
        return judgment_iri

    def warning(
        self,
        *,
        statement: str,
        urgency: str,
        evidence: list[URIRef],
        confidence: float = 0.7,
        identifier: Optional[str] = None,
        asserted_by: str = "warning_synth",
    ) -> URIRef:
        """Assert a Warning packet (P0/P1/P2/P3)."""
        if urgency not in ("P0", "P1", "P2", "P3"):
            raise ValidationError(f"urgency must be P0|P1|P2|P3, got {urgency!r}")

        prov = Provenance(
            asserted_by=asserted_by, confidence=confidence,
            evidence_iris=evidence,
        )
        warning_iri = self._engine.create_individual(
            kind="warning", concept=concept_iri("Warning"),
            identifier=identifier,
            also_typed_as=[concept_iri("Intelligence")],
            provenance=prov,
        )
        self._engine.assert_data_property(
            warning_iri, property_iri("hasStatement"), statement, provenance=prov,
        )
        self._engine.assert_data_property(
            warning_iri, property_iri("hasUrgencyLevel"), urgency, provenance=prov,
        )
        self._engine.assert_data_property(
            warning_iri, property_iri("hasConfidence"), float(confidence), provenance=prov,
        )
        for sig in evidence:
            self._engine.assert_relation(
                warning_iri, relation_iri("supportedBy"), sig, provenance=prov,
            )
        return warning_iri

    def contradicts(
        self, intel_a: URIRef, intel_b: URIRef,
        asserted_by: str = "contradiction_detector",
    ) -> None:
        """Mark two intelligence items as contradicting."""
        self._engine.assert_relation(
            intel_a, relation_iri("contradicts"), intel_b,
            provenance=Provenance(asserted_by=asserted_by),
        )
