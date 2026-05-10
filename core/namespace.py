"""
Namespace management for Renzero Brain ontology.

We define a single primary namespace (RZB) and helper functions to construct
typed IRIs with consistent naming conventions.

Naming convention:
    Concept     ->  rzb:concept/CamelCase           (e.g., rzb:concept/Signal)
    Relation    ->  rzb:relation/lowerCamelCase     (e.g., rzb:relation/causes)
    Property    ->  rzb:property/lowerCamelCase     (e.g., rzb:property/hasConfidence)
    Individual  ->  rzb:{kind}/{id}                 (e.g., rzb:signal/abc-123)
"""

from __future__ import annotations

from typing import Final
from uuid import uuid4

from rdflib import Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD, NamespaceManager
from rdflib import Graph

# -- Primary namespace ----------------------------------------------
RZB_URI: Final[str] = "https://renzero.brain/ontology#"
RZB: Final[Namespace] = Namespace(RZB_URI)

# Sub-namespaces for clarity
RZB_CONCEPT  = Namespace(RZB_URI + "concept/")
RZB_REL      = Namespace(RZB_URI + "relation/")
RZB_PROP     = Namespace(RZB_URI + "property/")
RZB_IND      = Namespace(RZB_URI + "individual/")


def attach_namespaces(graph: Graph) -> None:
    """Bind all standard namespaces to a graph so serialized output is readable."""
    graph.bind("rzb",      RZB)
    graph.bind("rzb-c",    RZB_CONCEPT)
    graph.bind("rzb-r",    RZB_REL)
    graph.bind("rzb-p",    RZB_PROP)
    graph.bind("rzb-i",    RZB_IND)
    graph.bind("owl",      OWL)
    graph.bind("rdf",      RDF)
    graph.bind("rdfs",     RDFS)
    graph.bind("xsd",      XSD)


# -- IRI builders ---------------------------------------------------

def concept_iri(name: str) -> URIRef:
    """Build a concept IRI: concept_iri('Signal') -> rzb:concept/Signal"""
    return URIRef(RZB_CONCEPT + name)


def relation_iri(name: str) -> URIRef:
    """Build a relation IRI: relation_iri('causes') -> rzb:relation/causes"""
    return URIRef(RZB_REL + name)


def property_iri(name: str) -> URIRef:
    """Build a property IRI: property_iri('hasConfidence') -> rzb:property/hasConfidence"""
    return URIRef(RZB_PROP + name)


def individual_iri(kind: str, identifier: str | None = None) -> URIRef:
    """
    Build an individual IRI.
    individual_iri('signal', 'abc-123') -> rzb:individual/signal/abc-123
    individual_iri('judgment')          -> rzb:individual/judgment/{auto-uuid}
    """
    ident = identifier or uuid4().hex[:12]
    return URIRef(RZB_IND + f"{kind}/{ident}")


def short_form(uri: URIRef, namespace_manager: NamespaceManager | None = None) -> str:
    """
    Produce a human-readable short form of a URIRef using a namespace manager.
    Useful for logs and error messages.
    """
    if namespace_manager is None:
        s = str(uri)
        if s.startswith(RZB_URI):
            return "rzb:" + s[len(RZB_URI):]
        return s
    try:
        return namespace_manager.normalizeUri(uri)
    except Exception:
        return str(uri)
