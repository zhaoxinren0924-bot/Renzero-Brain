"""
OntologyEngine -- the main public facade of the Renzero Brain ontology system.

Responsibilities:
    - Manage the GraphStore (T-Box, A-Box, inferred)
    - Provide validated assertion APIs (assert_concept_instance, assert_relation, etc.)
    - Coordinate inference rule execution
    - Expose query interface via .query
    - Persist/restore state

Usage:
    engine = OntologyEngine()
    engine.register_concept(RZB_CONCEPT.Signal, label="Signal")
    engine.register_relation(RZB_REL.causes, domain=..., range=..., transitive=True)

    sig_iri = engine.create_individual("signal", concept=RZB_CONCEPT.Signal)
    engine.assert_data_property(sig_iri, RZB_PROP.hasReliability, 0.85)

    engine.run_inference()
    causal_chain = engine.query.causal_chain(source, target)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

from rdflib import Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from renzero_brain.core.exceptions import OntologyError, ValidationError
from renzero_brain.core.graph_store import GraphStore, Provenance
from renzero_brain.core.namespace   import (
    RZB, concept_iri, relation_iri, property_iri, individual_iri, short_form,
)
from renzero_brain.core.validator   import TBoxValidator


class OntologyEngine:
    """
    The single entry point for all ontology operations.

    The engine lazily builds a TBoxValidator on first A-Box write, and rebuilds
    it whenever the T-Box changes. This keeps validation fast for bulk writes
    while remaining correct after schema evolution.
    """

    def __init__(self) -> None:
        self.store = GraphStore()
        self._validator: TBoxValidator | None = None
        self._tbox_dirty = True

        # Lazy-loaded subsystems (set in attach_query / attach_reasoner)
        self._query    = None
        self._reasoner = None

    # ============================================================
    # T-Box: schema construction
    # ============================================================

    def register_concept(
        self,
        iri: URIRef,
        label: str | None = None,
        parent: URIRef | None = None,
        comment: str | None = None,
    ) -> URIRef:
        """
        Register a concept (OWL class).
        Idempotent: re-registering an existing concept is a no-op.
        """
        with self.store.transaction():
            self.store.add_tbox(iri, RDF.type, OWL.Class)
            if label:
                self.store.add_tbox(iri, RDFS.label, Literal(label))
            if parent:
                if (parent, RDF.type, OWL.Class) not in self.store.tbox:
                    raise OntologyError(
                        f"Parent concept {short_form(parent)} not registered"
                    )
                self.store.add_tbox(iri, RDFS.subClassOf, parent)
            if comment:
                self.store.add_tbox(iri, RDFS.comment, Literal(comment))
        self._tbox_dirty = True
        return iri

    def register_relation(
        self,
        iri: URIRef,
        domain: URIRef,
        range_: URIRef,
        label: str | None = None,
        transitive: bool = False,
        symmetric: bool = False,
        functional: bool = False,
        inverse_of: URIRef | None = None,
        comment: str | None = None,
    ) -> URIRef:
        """Register an object property (relation between individuals)."""
        with self.store.transaction():
            self.store.add_tbox(iri, RDF.type, OWL.ObjectProperty)
            self.store.add_tbox(iri, RDFS.domain, domain)
            self.store.add_tbox(iri, RDFS.range,  range_)
            if label:
                self.store.add_tbox(iri, RDFS.label, Literal(label))
            if transitive:
                self.store.add_tbox(iri, RDF.type, OWL.TransitiveProperty)
            if symmetric:
                self.store.add_tbox(iri, RDF.type, OWL.SymmetricProperty)
            if functional:
                self.store.add_tbox(iri, RDF.type, OWL.FunctionalProperty)
            if inverse_of:
                self.store.add_tbox(iri, OWL.inverseOf, inverse_of)
            if comment:
                self.store.add_tbox(iri, RDFS.comment, Literal(comment))
        self._tbox_dirty = True
        return iri

    def register_data_property(
        self,
        iri: URIRef,
        domain: URIRef,
        datatype: URIRef,
        label: str | None = None,
        functional: bool = False,
        comment: str | None = None,
    ) -> URIRef:
        """Register a data property (concept -> literal value)."""
        with self.store.transaction():
            self.store.add_tbox(iri, RDF.type, OWL.DatatypeProperty)
            self.store.add_tbox(iri, RDFS.domain, domain)
            self.store.add_tbox(iri, RDFS.range,  datatype)
            if label:
                self.store.add_tbox(iri, RDFS.label, Literal(label))
            if functional:
                self.store.add_tbox(iri, RDF.type, OWL.FunctionalProperty)
            if comment:
                self.store.add_tbox(iri, RDFS.comment, Literal(comment))
        self._tbox_dirty = True
        return iri

    # ============================================================
    # A-Box: fact assertion
    # ============================================================

    def create_individual(
        self,
        kind: str,
        concept: URIRef,
        identifier: str | None = None,
        provenance: Provenance | None = None,
        also_typed_as: list[URIRef] | None = None,
    ) -> URIRef:
        """
        Create a new individual and assert its primary type.

        kind:        used in the IRI (e.g., 'signal' -> rzb:individual/signal/...)
        concept:     primary concept the individual instantiates
        also_typed_as: additional types (multi-typing, common in ontologies)
        """
        self._ensure_validator()
        if concept not in self._validator.known_concepts():
            raise ValidationError(f"Concept {short_form(concept)} not registered")
        for extra in (also_typed_as or []):
            if extra not in self._validator.known_concepts():
                raise ValidationError(f"Type {short_form(extra)} not registered")

        ind_iri = individual_iri(kind, identifier)
        with self.store.transaction():
            self.store.add_abox(ind_iri, RDF.type, concept, provenance=provenance)
            for extra in (also_typed_as or []):
                self.store.add_abox(ind_iri, RDF.type, extra, provenance=provenance)
        return ind_iri

    def assert_relation(
        self,
        subject: URIRef,
        predicate: URIRef,
        object_: URIRef,
        provenance: Provenance | None = None,
    ) -> None:
        """
        Assert (subject, predicate, object) where predicate is an object property.
        Validates against T-Box; raises ValidationError on violation.
        """
        self._ensure_validator()

        subject_types = self._types_of(subject)
        object_types  = self._types_of(object_)
        if not subject_types:
            raise ValidationError(f"Subject {short_form(subject)} has no asserted type")
        if not object_types:
            raise ValidationError(f"Object {short_form(object_)} has no asserted type")

        existing = sum(1 for _ in self.store.abox.objects(subject, predicate))
        self._validator.validate_object_assertion(
            subject_types, predicate, object_types, existing
        )

        self.store.add_abox(subject, predicate, object_, provenance=provenance)

    def assert_data_property(
        self,
        subject: URIRef,
        predicate: URIRef,
        value: int | float | str | bool | datetime,
        datatype: URIRef | None = None,
        provenance: Provenance | None = None,
    ) -> None:
        """Assert a data property value (subject hasX value)."""
        self._ensure_validator()

        subject_types = self._types_of(subject)
        if not subject_types:
            raise ValidationError(f"Subject {short_form(subject)} has no asserted type")

        existing = sum(1 for _ in self.store.abox.objects(subject, predicate))
        literal = self._to_literal(value, datatype)
        self._validator.validate_data_assertion(
            subject_types, predicate, literal, existing
        )

        self.store.add_abox(subject, predicate, literal, provenance=provenance)

    # ============================================================
    # Inference
    # ============================================================

    def run_inference(self, *, clear_previous: bool = True) -> dict:
        """
        Run all registered inference rules to a fixed point.
        Returns statistics on derived facts.
        """
        if self._reasoner is None:
            raise OntologyError(
                "No reasoner attached. Call engine.attach_reasoner(reasoner) first."
            )
        if clear_previous:
            self.store.clear_inferred()
        return self._reasoner.run(self)

    def attach_reasoner(self, reasoner) -> None:
        """Inject a reasoner. See renzero_brain.reasoning."""
        self._reasoner = reasoner

    def attach_query(self, query) -> None:
        """Inject a query interface. See renzero_brain.query."""
        self._query = query

    @property
    def query(self):
        if self._query is None:
            raise OntologyError(
                "No query interface attached. Call engine.attach_query(q) first."
            )
        return self._query

    # ============================================================
    # Introspection
    # ============================================================

    def types_of(self, individual: URIRef) -> set[URIRef]:
        return self._types_of(individual)

    def _types_of(self, individual: URIRef) -> set[URIRef]:
        """All asserted + inferred types of an individual."""
        types: set[URIRef] = set()
        for g in (self.store.abox, self.store.inferred):
            for t in g.objects(individual, RDF.type):
                if isinstance(t, URIRef):
                    types.add(t)
        return types

    def relations_of(
        self,
        individual: URIRef,
        relation: URIRef | None = None,
    ) -> Iterator[tuple[URIRef, URIRef]]:
        """
        Iterate over (predicate, object) relations of an individual.
        Includes inferred facts.
        """
        for g in (self.store.abox, self.store.inferred):
            for p, o in g.predicate_objects(individual):
                if isinstance(o, URIRef) and (relation is None or p == relation):
                    if p != RDF.type:
                        yield (p, o)

    def stats(self) -> dict:
        """Summary statistics for monitoring and debugging."""
        return {
            "triples":     self.store.triple_count(),
            "concepts":    sum(1 for _ in self.store.tbox.subjects(RDF.type, OWL.Class)),
            "relations":   sum(1 for _ in self.store.tbox.subjects(RDF.type, OWL.ObjectProperty)),
            "properties":  sum(1 for _ in self.store.tbox.subjects(RDF.type, OWL.DatatypeProperty)),
            "individuals": len(set(self.store.abox.subjects(RDF.type, None))),
        }

    # ============================================================
    # Persistence
    # ============================================================

    def save(self, path: str, fmt: str = "turtle") -> None:
        self.store.serialize(path, fmt=fmt)

    def load(self, path: str, fmt: str = "turtle", *, into: str = "abox") -> None:
        self.store.load(path, fmt=fmt, into=into)
        self._tbox_dirty = True

    # ============================================================
    # Internal
    # ============================================================

    def _ensure_validator(self) -> None:
        if self._validator is None or self._tbox_dirty:
            self._validator = TBoxValidator(self.store.tbox)
            self._tbox_dirty = False

    @staticmethod
    def _to_literal(value, datatype: URIRef | None) -> Literal:
        if isinstance(value, Literal):
            return value
        if isinstance(value, datetime):
            return Literal(value, datatype=XSD.dateTime)
        if datatype is not None:
            return Literal(value, datatype=datatype)
        # auto-detect
        if isinstance(value, bool):
            return Literal(value, datatype=XSD.boolean)
        if isinstance(value, int):
            return Literal(value, datatype=XSD.integer)
        if isinstance(value, float):
            return Literal(value, datatype=XSD.float)
        return Literal(value, datatype=XSD.string)
