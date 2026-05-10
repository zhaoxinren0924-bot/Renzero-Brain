"""
Semantic query interface -- domain-vocabulary queries over the ontology.

Users should not have to write SPARQL or graph traversals by hand. The
QueryInterface exposes high-level queries phrased in domain terms:

    engine.query.causal_chain(source, target)
    engine.query.things_caused_by(source)
    engine.query.judgments_above_threshold(0.7)
    engine.query.active_cascades()
    engine.query.contradicting_intelligence_pairs()

The interface uses both A-Box and inferred facts -- i.e., transitive closure
of `causes` (from the reasoner) is queryable just like direct edges.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Iterator, Optional

from rdflib import URIRef, Literal
from rdflib.namespace import RDF

from renzero_brain.core.namespace import (
    concept_iri, relation_iri, property_iri,
)

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


# Frequently used IRIs -- cached at module load
_CAUSES         = relation_iri("causes")
_CONTRADICTS    = relation_iri("contradicts")
_PROPAGATES_TO  = relation_iri("propagatesTo")
_HAS_STATE      = relation_iri("hasState")
_SUPPORTED_BY   = relation_iri("supportedBy")
_HAS_CONFIDENCE = property_iri("hasConfidence")
_HAS_ALPHA_LOW  = property_iri("hasAlphaBandLow")
_HAS_ALPHA_MID  = property_iri("hasAlphaBandMid")
_HAS_DISAGREE   = property_iri("hasDisagreement")

_JUDGMENT       = concept_iri("Judgment")
_WARNING        = concept_iri("Warning")
_INTELLIGENCE   = concept_iri("Intelligence")
_ACCELERATING   = concept_iri("AcceleratingTrend")
_REVERSING      = concept_iri("ReversingTrend")
_CONSTRAINT_LAYER = concept_iri("ConstraintLayer")


class QueryInterface:
    """
    Domain-language query facade. Reads from both A-Box and inferred graph,
    so transitive closures (e.g., causal chains) work transparently.
    """

    def __init__(self, engine: "OntologyEngine") -> None:
        self._engine = engine

    # ============================================================
    # Causal queries
    # ============================================================

    def causal_chain(self, source: URIRef, target: URIRef) -> Optional[list[URIRef]]:
        """
        Find the shortest directed path of `causes` edges from source to target.
        Returns None if no path exists.

        Uses ONLY asserted edges (A-Box), not inferred shortcut edges. This way
        the returned path reflects the original chain of reasoning, not the
        single-hop closure that the reasoner derives.
        """
        if source == target:
            return [source]

        adjacency: dict[URIRef, set[URIRef]] = {}
        for s, _, o in self._engine.store.abox.triples((None, _CAUSES, None)):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                adjacency.setdefault(s, set()).add(o)

        queue = deque([(source, [source])])
        visited: set[URIRef] = {source}
        while queue:
            current, path = queue.popleft()
            for neighbor in adjacency.get(current, set()):
                if neighbor == target:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        return None

    def things_caused_by(self, source: URIRef) -> set[URIRef]:
        """All entities (transitively) caused by source."""
        result: set[URIRef] = set()
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for _, _, o in graph.triples((source, _CAUSES, None)):
                if isinstance(o, URIRef):
                    result.add(o)
        return result

    def causes_of(self, target: URIRef) -> set[URIRef]:
        """All entities that (transitively) cause target."""
        result: set[URIRef] = set()
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for s, _, _ in graph.triples((None, _CAUSES, target)):
                if isinstance(s, URIRef):
                    result.add(s)
        return result

    # ============================================================
    # Intelligence queries
    # ============================================================

    def judgments_above_threshold(self, threshold: float) -> list[dict]:
        """
        Return all Judgment individuals whose hasAlphaBandLow >= threshold.
        Each result is a dict with judgment_iri, alpha_band, statement, confidence.
        """
        results: list[dict] = []
        for judgment in self._instances_of(_JUDGMENT):
            low  = self._first_float(judgment, _HAS_ALPHA_LOW)
            if low is None or low < threshold:
                continue
            results.append({
                "iri":           judgment,
                "alpha_low":     low,
                "alpha_mid":     self._first_float(judgment, _HAS_ALPHA_MID),
                "disagreement":  self._first_float(judgment, _HAS_DISAGREE),
                "confidence":    self._first_float(judgment, _HAS_CONFIDENCE),
                "evidence":      list(self._evidence_of(judgment)),
            })
        results.sort(key=lambda r: r["alpha_low"], reverse=True)
        return results

    def contradicting_intelligence_pairs(self) -> list[tuple[URIRef, URIRef]]:
        """All unique pairs of intelligence individuals marked as contradicting."""
        seen: set[tuple[URIRef, URIRef]] = set()
        pairs: list[tuple[URIRef, URIRef]] = []
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for s, _, o in graph.triples((None, _CONTRADICTS, None)):
                if not (isinstance(s, URIRef) and isinstance(o, URIRef)):
                    continue
                key = tuple(sorted([str(s), str(o)]))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((s, o))
        return pairs

    # ============================================================
    # Layer / cascade queries
    # ============================================================

    def active_cascades(self) -> list[dict]:
        """
        Find all in-flight cross-layer cascades:
            layers in unstable state with downstream targets.
        """
        results: list[dict] = []

        unstable: set[URIRef] = set()
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for s, _, o in graph.triples((None, _HAS_STATE, None)):
                if o in (_ACCELERATING, _REVERSING) and isinstance(s, URIRef):
                    unstable.add(s)

        for source in unstable:
            downstream = []
            for graph in (self._engine.store.abox, self._engine.store.inferred):
                for _, _, target in graph.triples((source, _PROPAGATES_TO, None)):
                    if isinstance(target, URIRef):
                        downstream.append(target)
            if downstream:
                results.append({
                    "source_layer":      source,
                    "downstream_layers": downstream,
                    "source_types":      self._engine.types_of(source),
                })
        return results

    def layers_in_state(self, state_concept: URIRef) -> list[URIRef]:
        """All ConstraintLayer individuals currently in the given state."""
        result: list[URIRef] = []
        for layer in self._instances_of(_CONSTRAINT_LAYER):
            for graph in (self._engine.store.abox, self._engine.store.inferred):
                for _, _, o in graph.triples((layer, _HAS_STATE, None)):
                    if o == state_concept:
                        result.append(layer)
                        break
        return result

    # ============================================================
    # Provenance queries
    # ============================================================

    def evidence_for(self, intelligence_iri: URIRef) -> list[URIRef]:
        """All signals that support a given Intelligence individual."""
        return list(self._evidence_of(intelligence_iri))

    def derivation_of(
        self, subject: URIRef, predicate: URIRef, object_: URIRef | Literal,
    ) -> Optional[dict]:
        """
        For an inferred triple, return the derivation metadata
        (rule name, derivation chain, timestamp).
        Returns None if the triple is asserted (not derived).
        """
        from rdflib.namespace import RDF as _RDF
        from renzero_brain.core.namespace import RZB

        for stmt in self._engine.store.inferred.subjects(_RDF.type, _RDF.Statement):
            s = next(self._engine.store.inferred.objects(stmt, _RDF.subject), None)
            p = next(self._engine.store.inferred.objects(stmt, _RDF.predicate), None)
            o = next(self._engine.store.inferred.objects(stmt, _RDF.object), None)
            if s == subject and p == predicate and o == object_:
                rule = next(self._engine.store.inferred.objects(stmt, RZB.derivedByRule), None)
                ts   = next(self._engine.store.inferred.objects(stmt, RZB.derivedAt), None)
                chain = list(self._engine.store.inferred.objects(stmt, RZB.derivationSource))
                return {
                    "rule":             str(rule) if rule else None,
                    "derived_at":       str(ts) if ts else None,
                    "derivation_chain": chain,
                }
        return None

    # ============================================================
    # Helpers
    # ============================================================

    def _instances_of(self, concept: URIRef) -> Iterator[URIRef]:
        """All individuals typed as `concept` (or any subclass)."""
        # Direct types
        seen: set[URIRef] = set()
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for s, _, _ in graph.triples((None, RDF.type, concept)):
                if isinstance(s, URIRef) and s not in seen:
                    seen.add(s)
                    yield s

    def _first_float(self, subject: URIRef, predicate: URIRef) -> Optional[float]:
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for o in graph.objects(subject, predicate):
                if isinstance(o, Literal):
                    try:
                        return float(o)
                    except (ValueError, TypeError):
                        continue
        return None

    def _evidence_of(self, intel_iri: URIRef) -> Iterator[URIRef]:
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for _, _, signal in graph.triples((intel_iri, _SUPPORTED_BY, None)):
                if isinstance(signal, URIRef):
                    yield signal
