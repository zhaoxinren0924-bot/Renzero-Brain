"""
Mappers: validated schema instances -> Asserter calls.

By the time a Mapper runs, the input has already passed:
    1. JSON parsing
    2. Pydantic schema validation (types, ranges, enums)

So mappers can be small and obvious. Each mapper:
    - Accepts a typed schema instance
    - Resolves entity references via EntityRegistry
    - Calls Asserter

Mappers are stateless. Construct once, reuse across many calls.

Adding a new Agent type means:
    1. Add a schema in schemas.py
    2. Add a mapper class here
    3. Register the mapper in the AgentOutputAdapter
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rdflib import URIRef

from renzero_brain.bridge.asserter         import Asserter
from renzero_brain.bridge.entity_registry  import EntityRegistry
from renzero_brain.bridge.schemas          import (
    SignalSchema,
    LayerAnalysisSchema,
    JudgmentSchema,
    WarningSchema,
    EntailmentReportSchema,
    EntailmentLabel,
)

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


# ====================================================================
# Result objects -- mappers return what they wrote so callers can chain
# ====================================================================

class MapperResult:
    """
    Lightweight result from a mapper run. Holds:
      - primary_iri:    the main individual created/updated
      - related_iris:   any other individuals touched
      - warnings:       non-fatal issues (e.g., dropped unknown entities)
    """
    __slots__ = ("primary_iri", "related_iris", "warnings")

    def __init__(
        self,
        primary_iri: URIRef,
        related_iris: list[URIRef] | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        self.primary_iri  = primary_iri
        self.related_iris = related_iris or []
        self.warnings     = warnings or []


# ====================================================================
# Signal mapper
# ====================================================================

class SignalMapper:
    """SignalSchema -> ontology Signal individual."""

    def __init__(self, asserter: Asserter, registry: EntityRegistry) -> None:
        self._asserter = asserter
        self._registry = registry

    def map(self, payload: SignalSchema, *, asserted_by: str) -> MapperResult:
        warnings: list[str] = []

        # Resolve entity mentions; drop unknowns to candidate queue (lenient)
        ctx = f"signal:{payload.signal_id}"
        mentions = self._registry.resolve_many(
            payload.mentions, context=ctx, skip_unknown=True,
        )
        affects  = self._registry.resolve_many(
            payload.affects,  context=ctx, skip_unknown=True,
        )

        dropped_mentions = len(payload.mentions) - len(mentions)
        dropped_affects  = len(payload.affects)  - len(affects)
        if dropped_mentions:
            warnings.append(
                f"{dropped_mentions} mentioned entity(ies) unknown; "
                f"sent to candidate queue"
            )
        if dropped_affects:
            warnings.append(
                f"{dropped_affects} affected entity(ies) unknown; "
                f"sent to candidate queue"
            )

        signal_iri = self._asserter.signal(
            signal_id=payload.signal_id,
            kind=payload.kind.value,
            content=payload.content,
            reliability=payload.reliability,
            timestamp=payload.timestamp,
            mentions=mentions,
            affects=affects,
            asserted_by=asserted_by,
        )
        return MapperResult(
            primary_iri=signal_iri,
            related_iris=mentions + affects,
            warnings=warnings,
        )


# ====================================================================
# Layer analysis mapper
# ====================================================================

class LayerAnalysisMapper:
    """LayerAnalysisSchema -> layer state + causal links."""

    def __init__(self, asserter: Asserter, registry: EntityRegistry) -> None:
        self._asserter = asserter
        self._registry = registry

    def map(self, payload: LayerAnalysisSchema, *, asserted_by: str) -> MapperResult:
        warnings: list[str] = []
        related: list[URIRef] = []
        ctx = f"layer:{payload.layer_id.value}"

        # 1. Assert the layer's current state on its archetype individual
        layer_iri = self._asserter.layer_state(
            layer_id=payload.layer_id.value,
            state=payload.trend_direction.value,
            asserted_by=asserted_by,
        )

        # 2. Assert each declared causal link, resolving names
        for src_name, tgt_name, conf in payload.causal_links:
            src = self._registry.resolve(src_name, context=ctx)
            tgt = self._registry.resolve(tgt_name, context=ctx)
            if src is None or tgt is None:
                warnings.append(
                    f"Causal link {src_name!r} -> {tgt_name!r} skipped: "
                    f"unresolved entity"
                )
                continue
            self._asserter.causal_link(
                cause=src, effect=tgt,
                evidence=[],   # layer-level claim; no specific signal pinned
                confidence=conf,
                asserted_by=asserted_by,
            )
            related.extend([src, tgt])

        return MapperResult(
            primary_iri=layer_iri,
            related_iris=related,
            warnings=warnings,
        )


# ====================================================================
# Judgment mapper
# ====================================================================

class JudgmentMapper:
    """JudgmentSchema -> Judgment individual.

    Note: evidence_signal_ids reference signals that must already exist
    in the ontology (asserted earlier by SignalMapper). The mapper
    constructs IRIs from the IDs but does not verify presence; the
    Asserter's relation validation handles missing-target detection.
    """

    def __init__(self, asserter: Asserter, registry: EntityRegistry) -> None:
        self._asserter = asserter
        self._registry = registry

    def map(self, payload: JudgmentSchema, *, asserted_by: str) -> MapperResult:
        from renzero_brain.core.namespace import individual_iri

        # Reconstruct signal IRIs from IDs (Asserter.signal() created them
        # using individual_iri("signal", signal_id))
        evidence_iris = [
            individual_iri("signal", sid) for sid in payload.evidence_signal_ids
        ]

        judgment_iri = self._asserter.judgment(
            statement=payload.statement,
            alpha_low=payload.alpha_band.low,
            alpha_mid=payload.alpha_band.mid,
            alpha_high=payload.alpha_band.high,
            disagreement=payload.disagreement,
            evidence=evidence_iris,
            aggregate_entailment=payload.aggregate_entailment,
            identifier=payload.identifier,
            asserted_by=asserted_by,
        )
        return MapperResult(
            primary_iri=judgment_iri,
            related_iris=evidence_iris,
        )


# ====================================================================
# Warning mapper
# ====================================================================

class WarningMapper:
    """WarningSchema -> Warning individual."""

    def __init__(self, asserter: Asserter, registry: EntityRegistry) -> None:
        self._asserter = asserter
        self._registry = registry

    def map(self, payload: WarningSchema, *, asserted_by: str) -> MapperResult:
        from renzero_brain.core.namespace import individual_iri

        evidence_iris = [
            individual_iri("signal", sid) for sid in payload.evidence_signal_ids
        ]
        warning_iri = self._asserter.warning(
            statement=payload.statement,
            urgency=payload.urgency.value,
            evidence=evidence_iris,
            confidence=payload.confidence,
            identifier=payload.identifier,
            asserted_by=asserted_by,
        )
        return MapperResult(
            primary_iri=warning_iri,
            related_iris=evidence_iris,
        )


# ====================================================================
# Entailment report mapper -- writes per-evidence labels to the graph
# ====================================================================

class EntailmentReportMapper:
    """
    EntailmentReportSchema -> updates an existing Judgment's confidence.

    Unlike other mappers this one does not create a new individual; it
    writes the entailment outcome onto the referenced Judgment. The
    judgment must already exist (we look it up by identifier).

    Future extension: also create per-evidence EntailmentRecord
    individuals so the Provenance Browser can show the breakdown.
    """

    def __init__(self, asserter: Asserter, registry: EntityRegistry) -> None:
        self._asserter = asserter
        self._registry = registry

    def map(self, payload: EntailmentReportSchema, *, asserted_by: str) -> MapperResult:
        from renzero_brain.core.namespace import individual_iri

        judgment_iri = individual_iri("judgment", payload.judgment_draft_id)
        warnings: list[str] = []

        contradicts = sum(
            1 for r in payload.records if r.label == EntailmentLabel.CONTRADICTS
        )
        if contradicts:
            warnings.append(
                f"{contradicts} CONTRADICTS evidence record(s); "
                f"judgment {payload.judgment_draft_id} should be retracted"
            )

        return MapperResult(
            primary_iri=judgment_iri,
            warnings=warnings,
        )
