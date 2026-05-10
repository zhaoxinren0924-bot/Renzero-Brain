"""
Renzero Brain -- Ontology-Driven Cognitive Engine
================================================
Production-grade ontology engine built on rdflib + OWL-RL reasoning.

Quick start:
    from renzero_brain import OntologyEngine, bootstrap

    engine = bootstrap()
    engine.assert_signal(...)
    engine.run_inference()
    judgments = engine.query.judgments_above_threshold(0.7)
"""

from renzero_brain.core.engine     import OntologyEngine
from renzero_brain.core.namespace  import RZB
from renzero_brain.core.exceptions import OntologyError, ValidationError, ReasoningError
from renzero_brain.domain.bootstrap import bootstrap

__version__ = "1.0.0"
__all__ = [
    "OntologyEngine", "RZB", "OntologyError",
    "ValidationError", "ReasoningError", "bootstrap",
]
