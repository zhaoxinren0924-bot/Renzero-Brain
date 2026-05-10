"""
Inference rule abstraction.

A rule takes a snapshot of the engine, computes new triples, and returns them
along with a derivation chain. The reasoner is responsible for adding them
to the inferred graph and tracking provenance.

We deliberately separate "compute new triples" from "write triples" so rules
remain pure (and easily testable in isolation).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rdflib import URIRef, Literal

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


@dataclass(frozen=True)
class DerivedTriple:
    """A single triple derived by a rule, with derivation context."""
    subject:    URIRef
    predicate:  URIRef
    object:     URIRef | Literal
    rule_name:  str
    derivation: tuple[URIRef, ...] = field(default_factory=tuple)


class InferenceRule(abc.ABC):
    """
    Base class for all custom inference rules.

    Contract:
        - apply() must be deterministic given the engine state
        - apply() must NOT modify the engine -- only return triples
        - apply() should be idempotent: re-running with the same state
          should produce the same triples (the reasoner deduplicates)
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        ...

    @abc.abstractmethod
    def apply(self, engine: "OntologyEngine") -> list[DerivedTriple]:
        ...
