"""
T-Box validator -- enforces ontology axioms on every A-Box assertion.

Why a separate validator?
    rdflib will happily accept any triple. We want to enforce:
    1. Predicate must be a registered relation or property.
    2. Subject must be an instance of the relation's domain.
    3. Object must be an instance of the relation's range (for object props),
       or match the property's datatype (for data props).
    4. Functional properties must not have multiple values.

This module is the gatekeeper -- every Engine.assert_*() call passes through it.
"""

from __future__ import annotations

from typing import Iterable

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from renzero_brain.core.exceptions import ValidationError
from renzero_brain.core.namespace  import RZB, short_form

# rdflib datatype -> Python type expectations
from datetime import date, datetime as _datetime

_DATATYPE_PYTHON_TYPES: dict[URIRef, tuple] = {
    XSD.string:   (str,),
    XSD.integer:  (int,),
    XSD.float:    (float, int),
    XSD.double:   (float, int),
    XSD.boolean:  (bool,),
    XSD.dateTime: (_datetime, str),
    XSD.date:     (date, str),
}


class TBoxValidator:
    """
    Validates that A-Box triples conform to T-Box axioms.

    Construct once with a frozen T-Box graph, then call validate_assertion()
    before every write. Caches concept ancestry for performance.
    """

    def __init__(self, tbox: Graph) -> None:
        self._tbox = tbox
        # cache: concept -> set of all ancestors (including self)
        self._ancestor_cache: dict[URIRef, frozenset[URIRef]] = {}
        # cache: relation -> (domain, range, is_functional)
        self._relation_cache: dict[URIRef, tuple[URIRef | None, URIRef | None, bool]] = {}
        # cache: data property -> (domain, range_datatype, is_functional)
        self._datatype_cache: dict[URIRef, tuple[URIRef | None, URIRef | None, bool]] = {}

        self._build_caches()

    # -- cache construction ----------------------------------------

    def _build_caches(self) -> None:
        for s in self._tbox.subjects(RDF.type, OWL.Class):
            self._ancestor_cache[s] = self._compute_ancestors(s)

        for s in self._tbox.subjects(RDF.type, OWL.ObjectProperty):
            self._relation_cache[s] = (
                self._first_object(s, RDFS.domain),
                self._first_object(s, RDFS.range),
                (s, RDF.type, OWL.FunctionalProperty) in self._tbox,
            )

        for s in self._tbox.subjects(RDF.type, OWL.DatatypeProperty):
            self._datatype_cache[s] = (
                self._first_object(s, RDFS.domain),
                self._first_object(s, RDFS.range),
                (s, RDF.type, OWL.FunctionalProperty) in self._tbox,
            )

    def _compute_ancestors(self, concept: URIRef) -> frozenset[URIRef]:
        ancestors: set[URIRef] = {concept}
        frontier = [concept]
        while frontier:
            current = frontier.pop()
            for parent in self._tbox.objects(current, RDFS.subClassOf):
                if isinstance(parent, URIRef) and parent not in ancestors:
                    ancestors.add(parent)
                    frontier.append(parent)
        return frozenset(ancestors)

    def _first_object(self, s: URIRef, p: URIRef) -> URIRef | None:
        for o in self._tbox.objects(s, p):
            if isinstance(o, URIRef):
                return o
        return None

    # -- public API ------------------------------------------------

    def is_subclass_of(self, child: URIRef, ancestor: URIRef) -> bool:
        """True if child is a subclass of ancestor (reflexive)."""
        return ancestor in self._ancestor_cache.get(child, frozenset({child}))

    def known_concepts(self) -> Iterable[URIRef]:
        return self._ancestor_cache.keys()

    def is_object_property(self, p: URIRef) -> bool:
        return p in self._relation_cache

    def is_data_property(self, p: URIRef) -> bool:
        return p in self._datatype_cache

    def validate_object_assertion(
        self,
        subject_types: set[URIRef],
        predicate: URIRef,
        object_types: set[URIRef],
        existing_count: int = 0,
    ) -> None:
        """
        Validate that (subject, predicate, object) conforms to relation axioms.

        Raises ValidationError on any violation.
        """
        if predicate not in self._relation_cache:
            raise ValidationError(
                f"Predicate {short_form(predicate)} is not a registered object property"
            )

        domain, rng, functional = self._relation_cache[predicate]

        if domain is not None:
            if not any(self.is_subclass_of(t, domain) for t in subject_types):
                raise ValidationError(
                    f"Relation {short_form(predicate)} requires subject of type "
                    f"{short_form(domain)}, got {[short_form(t) for t in subject_types]}"
                )

        if rng is not None and object_types:
            if not any(self.is_subclass_of(t, rng) for t in object_types):
                raise ValidationError(
                    f"Relation {short_form(predicate)} requires object of type "
                    f"{short_form(rng)}, got {[short_form(t) for t in object_types]}"
                )

        if functional and existing_count >= 1:
            raise ValidationError(
                f"Relation {short_form(predicate)} is functional; "
                f"subject already has {existing_count} value(s)"
            )

    def validate_data_assertion(
        self,
        subject_types: set[URIRef],
        predicate: URIRef,
        value: object,
        existing_count: int = 0,
    ) -> None:
        if predicate not in self._datatype_cache:
            raise ValidationError(
                f"Predicate {short_form(predicate)} is not a registered data property"
            )

        domain, datatype, functional = self._datatype_cache[predicate]

        if domain is not None:
            if not any(self.is_subclass_of(t, domain) for t in subject_types):
                raise ValidationError(
                    f"Property {short_form(predicate)} requires subject of type "
                    f"{short_form(domain)}, got {[short_form(t) for t in subject_types]}"
                )

        if datatype is not None and datatype in _DATATYPE_PYTHON_TYPES:
            expected_types = _DATATYPE_PYTHON_TYPES[datatype]
            # Literal already wraps the value -- check raw python value
            raw = value.toPython() if isinstance(value, Literal) else value
            if not isinstance(raw, expected_types):
                raise ValidationError(
                    f"Property {short_form(predicate)} requires {datatype}, "
                    f"got Python type {type(raw).__name__}"
                )

        if functional and existing_count >= 1:
            raise ValidationError(
                f"Property {short_form(predicate)} is functional; "
                f"subject already has {existing_count} value(s)"
            )
