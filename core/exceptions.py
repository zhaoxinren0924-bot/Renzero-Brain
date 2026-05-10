"""
Exception hierarchy for the ontology engine.

All ontology-related errors derive from OntologyError, allowing callers to
catch broad categories or specific subtypes.
"""


class OntologyError(Exception):
    """Base class for all ontology engine errors."""


class ValidationError(OntologyError):
    """Raised when an assertion violates T-Box constraints (domain/range/cardinality)."""


class ReasoningError(OntologyError):
    """Raised when inference fails due to inconsistency or rule conflicts."""


class IRIError(OntologyError):
    """Raised when an IRI is malformed or refers to an unregistered entity."""


class ProvenanceError(OntologyError):
    """Raised when required provenance information is missing."""
