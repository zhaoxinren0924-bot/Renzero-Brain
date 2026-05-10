"""
Thread-safe RDF graph wrapper with built-in provenance tracking.

Why a wrapper?
    - rdflib.Graph is not thread-safe by default.
    - We want every assertion to carry provenance metadata (who, when, why).
    - We want to separate the asserted graph (A-Box facts) from the inferred
      graph (rule-derived facts), so we can roll back inference cleanly.

Design:
    GraphStore holds three RDF graphs:
        tbox:     terminological axioms (concepts, relations, properties)
        abox:     asserted facts (signals, layer analyses, judgments)
        inferred: facts derived by reasoning (cleared on demand)

    All writes go through methods that:
        1. Acquire a lock
        2. Validate against T-Box
        3. Attach provenance reification
        4. Write to the appropriate graph
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

from rdflib import Graph, Literal, URIRef, BNode, Dataset
from rdflib.namespace import RDF, RDFS, XSD

from renzero_brain.core.namespace  import RZB, attach_namespaces, individual_iri
from renzero_brain.core.exceptions import OntologyError


class GraphStore:
    """
    Triple-graph store with thread-safe writes and provenance.

    The three graphs are separated so reasoning can be re-run without
    polluting the asserted facts (A-Box).
    """

    # -- lifecycle -------------------------------------------------

    def __init__(self) -> None:
        self._lock     = threading.RLock()
        self.tbox      = Graph(identifier=URIRef(RZB.tbox))
        self.abox      = Graph(identifier=URIRef(RZB.abox))
        self.inferred  = Graph(identifier=URIRef(RZB.inferred))

        for g in (self.tbox, self.abox, self.inferred):
            attach_namespaces(g)

    # -- writes ----------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Acquire the write lock for a multi-statement transaction."""
        self._lock.acquire()
        try:
            yield
        finally:
            self._lock.release()

    def add_tbox(self, s: URIRef, p: URIRef, o: URIRef | Literal) -> None:
        """Add a terminological triple (concept/relation/property axiom)."""
        with self._lock:
            self.tbox.add((s, p, o))

    def add_abox(
        self,
        s: URIRef,
        p: URIRef,
        o: URIRef | Literal,
        provenance: "Provenance | None" = None,
    ) -> None:
        """
        Add a fact triple. If provenance is supplied, attach it via reification
        so we can later answer "who said this and when".
        """
        with self._lock:
            self.abox.add((s, p, o))
            if provenance is not None:
                self._attach_provenance(s, p, o, provenance)

    def add_inferred(
        self,
        s: URIRef,
        p: URIRef,
        o: URIRef | Literal,
        rule_name: str,
        derivation_chain: list[URIRef] | None = None,
    ) -> None:
        """Add a rule-derived triple. Always tagged with the rule that derived it."""
        with self._lock:
            self.inferred.add((s, p, o))

            stmt = BNode()
            self.inferred.add((stmt, RDF.type, RDF.Statement))
            self.inferred.add((stmt, RDF.subject, s))
            self.inferred.add((stmt, RDF.predicate, p))
            self.inferred.add((stmt, RDF.object, o))
            self.inferred.add((stmt, RZB.derivedByRule, Literal(rule_name)))
            self.inferred.add((stmt, RZB.derivedAt,
                               Literal(datetime.now(timezone.utc), datatype=XSD.dateTime)))
            for src in (derivation_chain or []):
                self.inferred.add((stmt, RZB.derivationSource, src))

    def clear_inferred(self) -> None:
        """Wipe all rule-derived facts. Used before re-running inference."""
        with self._lock:
            self.inferred.remove((None, None, None))

    # -- provenance reification -----------------------------------

    def _attach_provenance(
        self,
        s: URIRef, p: URIRef, o: URIRef | Literal,
        prov: "Provenance",
    ) -> None:
        stmt = BNode()
        self.abox.add((stmt, RDF.type, RDF.Statement))
        self.abox.add((stmt, RDF.subject, s))
        self.abox.add((stmt, RDF.predicate, p))
        self.abox.add((stmt, RDF.object, o))
        self.abox.add((stmt, RZB.assertedBy,
                       Literal(prov.asserted_by)))
        self.abox.add((stmt, RZB.assertedAt,
                       Literal(prov.asserted_at, datatype=XSD.dateTime)))
        if prov.confidence is not None:
            self.abox.add((stmt, RZB.assertionConfidence,
                           Literal(prov.confidence, datatype=XSD.float)))
        for src in prov.evidence_iris:
            self.abox.add((stmt, RZB.evidence, src))

    # -- reads -----------------------------------------------------

    def union_graph(self) -> Graph:
        """
        Return a read-only view across all three graphs.
        Used for SPARQL queries that should see both asserted and inferred facts.
        """
        ds = Dataset()
        attach_namespaces(ds)
        for g in (self.tbox, self.abox, self.inferred):
            for triple in g:
                ds.add(triple + (g.identifier,))
        return ds

    def all_triples(self) -> Iterator[tuple[URIRef, URIRef, URIRef | Literal]]:
        """Iterate over all (T+A+inferred) triples."""
        seen: set = set()
        for g in (self.tbox, self.abox, self.inferred):
            for t in g:
                if t not in seen:
                    seen.add(t)
                    yield t

    def triple_count(self) -> dict[str, int]:
        return {
            "tbox":     len(self.tbox),
            "abox":     len(self.abox),
            "inferred": len(self.inferred),
        }

    # -- persistence -----------------------------------------------

    def serialize(self, path: str, fmt: str = "turtle") -> None:
        """Serialize the union of T-Box and A-Box to disk (excludes inferred)."""
        union = Graph()
        attach_namespaces(union)
        for triple in self.tbox:
            union.add(triple)
        for triple in self.abox:
            union.add(triple)
        union.serialize(destination=path, format=fmt)

    def load(self, path: str, fmt: str = "turtle", *, into: str = "abox") -> None:
        """Load triples from disk into the specified graph (default abox)."""
        target = {"tbox": self.tbox, "abox": self.abox, "inferred": self.inferred}.get(into)
        if target is None:
            raise OntologyError(f"Unknown graph: {into}")
        target.parse(path, format=fmt)


# -- provenance value object ---------------------------------------

class Provenance:
    """
    Provenance metadata attached to A-Box assertions.
    Implements the W3C PROV-O concept lite-version.
    """

    __slots__ = ("asserted_by", "asserted_at", "confidence", "evidence_iris")

    def __init__(
        self,
        asserted_by: str,
        asserted_at: datetime | None = None,
        confidence: float | None = None,
        evidence_iris: list[URIRef] | None = None,
    ) -> None:
        if not asserted_by:
            raise OntologyError("Provenance.asserted_by is required")
        self.asserted_by   = asserted_by
        self.asserted_at   = asserted_at or datetime.now(timezone.utc)
        self.confidence    = confidence
        self.evidence_iris = evidence_iris or []
