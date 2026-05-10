"""
Concrete inference rules for Renzero Brain.

These rules express domain-specific reasoning that goes beyond standard OWL-RL:
    - CausalChainTransitivityRule:  closure of `causes` (handled by OWL-RL too,
                                    but we surface explicit derivation chains)
    - SymmetricContradictionRule:   ensure contradicts(A,B) -> contradicts(B,A)
    - InverseRelationRule:          dependsOn(A,B) <-> enables(B,A)
    - CrossLayerCascadeRule:        L_n in unstable state + propagatesTo -> L_m
                                    receives a Warning seed
    - EvidenceWeakeningRule:        when a Signal's reliability drops, weaken
                                    confidence of all Intelligence supportedBy it
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rdflib import URIRef, Literal
from rdflib.namespace import RDF, XSD

from renzero_brain.core.namespace        import (
    concept_iri, relation_iri, property_iri, individual_iri, RZB,
)
from renzero_brain.reasoning.rule        import InferenceRule, DerivedTriple

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


# -- Helpers -------------------------------------------------------

CAUSES         = relation_iri("causes")
CONTRADICTS    = relation_iri("contradicts")
DEPENDS_ON     = relation_iri("dependsOn")
ENABLES        = relation_iri("enables")
PROPAGATES_TO  = relation_iri("propagatesTo")
HAS_STATE      = relation_iri("hasState")
SUPPORTED_BY   = relation_iri("supportedBy")

ACCELERATING   = concept_iri("AcceleratingTrend")
REVERSING      = concept_iri("ReversingTrend")
WARNING        = concept_iri("Warning")
INTELLIGENCE   = concept_iri("Intelligence")

HAS_RELIABILITY = property_iri("hasReliability")
HAS_CONFIDENCE  = property_iri("hasConfidence")


# -- Rule 1: causes transitivity -----------------------------------

class CausalChainTransitivityRule(InferenceRule):
    """
    If A causes B and B causes C, then A causes C.

    OWL-RL handles this for us, but this rule produces explicit DerivedTriples
    with derivation chains, which OWL-RL does not. Use this rule when you want
    auditable causal closures (recommended for production).
    """

    @property
    def name(self) -> str:
        return "CausalChainTransitivity"

    def apply(self, engine):
        new: list[DerivedTriple] = []
        # collect direct causes edges
        direct: dict[URIRef, set[URIRef]] = {}
        for s, _, o in engine.store.abox.triples((None, CAUSES, None)):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                direct.setdefault(s, set()).add(o)

        # BFS closure for each subject
        for source, immediate_targets in direct.items():
            visited: set[URIRef] = set()
            frontier: list[tuple[URIRef, tuple[URIRef, ...]]] = [
                (t, (source, t)) for t in immediate_targets
            ]
            while frontier:
                current, path = frontier.pop()
                if current in visited:
                    continue
                visited.add(current)

                # add (source, causes, current) only if not already direct
                if current not in immediate_targets:
                    new.append(DerivedTriple(
                        subject=source, predicate=CAUSES, object=current,
                        rule_name=self.name, derivation=path,
                    ))

                for next_target in direct.get(current, set()):
                    if next_target != source and next_target not in visited:
                        frontier.append((next_target, path + (next_target,)))

        return new


# -- Rule 2: contradicts is symmetric ------------------------------

class SymmetricContradictionRule(InferenceRule):
    """If A contradicts B, then B contradicts A."""

    @property
    def name(self) -> str:
        return "SymmetricContradiction"

    def apply(self, engine):
        new = []
        existing = set()
        for s, _, o in engine.store.abox.triples((None, CONTRADICTS, None)):
            existing.add((s, o))

        for s, o in existing:
            if (o, s) not in existing:
                new.append(DerivedTriple(
                    subject=o, predicate=CONTRADICTS, object=s,
                    rule_name=self.name, derivation=(s, o),
                ))
        return new


# -- Rule 3: dependsOn <-> enables (inverse) -------------------------

class InverseRelationRule(InferenceRule):
    """If A dependsOn B, then B enables A. (And vice versa.)"""

    @property
    def name(self) -> str:
        return "InverseRelation"

    def apply(self, engine):
        new = []

        # forward: dependsOn -> enables
        existing_enables = set(engine.store.abox.triples((None, ENABLES, None)))
        for s, _, o in engine.store.abox.triples((None, DEPENDS_ON, None)):
            if (o, ENABLES, s) not in existing_enables:
                new.append(DerivedTriple(
                    subject=o, predicate=ENABLES, object=s,
                    rule_name=self.name, derivation=(s, o),
                ))

        # backward: enables -> dependsOn
        existing_depends = set(engine.store.abox.triples((None, DEPENDS_ON, None)))
        for s, _, o in engine.store.abox.triples((None, ENABLES, None)):
            if (o, DEPENDS_ON, s) not in existing_depends:
                new.append(DerivedTriple(
                    subject=o, predicate=DEPENDS_ON, object=s,
                    rule_name=self.name, derivation=(s, o),
                ))

        return new


# -- Rule 4: cross-layer cascade -----------------------------------

class CrossLayerCascadeRule(InferenceRule):
    """
    If a layer L_n is in an unstable state (ACCELERATING or REVERSING) and
    propagatesTo L_m, emit a Warning that the cascade is in flight.

    The Warning is a derived individual, not a real assertion -- it lives only
    in the inferred graph and disappears on clear_inferred().
    """

    @property
    def name(self) -> str:
        return "CrossLayerCascade"

    def apply(self, engine):
        new = []

        # find layers in unstable state
        unstable_layers: set[URIRef] = set()
        for s, _, o in engine.store.abox.triples((None, HAS_STATE, None)):
            if o in (ACCELERATING, REVERSING) and isinstance(s, URIRef):
                unstable_layers.add(s)

        # for each unstable layer, find its propagation targets
        for source in unstable_layers:
            for _, _, target in engine.store.abox.triples((source, PROPAGATES_TO, None)):
                if not isinstance(target, URIRef):
                    continue

                warning_iri = individual_iri(
                    "warning",
                    f"cascade-{source.split('/')[-1]}-{target.split('/')[-1]}",
                )
                new.extend([
                    DerivedTriple(warning_iri, RDF.type, WARNING,
                                  self.name, (source, target)),
                    DerivedTriple(warning_iri, RDF.type, INTELLIGENCE,
                                  self.name, (source, target)),
                    DerivedTriple(warning_iri, SUPPORTED_BY, source,
                                  self.name, (source,)),
                    DerivedTriple(warning_iri, HAS_CONFIDENCE,
                                  Literal(0.7, datatype=XSD.float),
                                  self.name, (source, target)),
                ])

        return new


# -- Rule 5: evidence weakening ------------------------------------

class EvidenceWeakeningRule(InferenceRule):
    """
    If a Signal's hasReliability drops below 0.3, weaken every Intelligence
    that is supportedBy that signal -- emit a derived hasConfidence triple
    that reflects the diminished evidence base.

    Note: this does not overwrite the original confidence; it adds a competing
    derived value that downstream consumers can use or ignore.
    """

    LOW_RELIABILITY_THRESHOLD = 0.30
    PENALTY_FACTOR = 0.5  # halve confidence

    @property
    def name(self) -> str:
        return "EvidenceWeakening"

    def apply(self, engine):
        new = []

        weak_signals: set[URIRef] = set()
        for s, _, o in engine.store.abox.triples((None, HAS_RELIABILITY, None)):
            if isinstance(o, Literal) and float(o) < self.LOW_RELIABILITY_THRESHOLD:
                weak_signals.add(s)

        if not weak_signals:
            return new

        # find Intelligence individuals supported by weak signals
        for intel, _, signal in engine.store.abox.triples((None, SUPPORTED_BY, None)):
            if signal not in weak_signals:
                continue

            # find current confidence
            current = None
            for _, _, c in engine.store.abox.triples((intel, HAS_CONFIDENCE, None)):
                if isinstance(c, Literal):
                    current = float(c)
                    break
            if current is None:
                continue

            new_conf = current * self.PENALTY_FACTOR
            new.append(DerivedTriple(
                subject=intel, predicate=HAS_CONFIDENCE,
                object=Literal(new_conf, datatype=XSD.float),
                rule_name=self.name,
                derivation=(signal, intel),
            ))

        return new


# -- default rule set ----------------------------------------------

def default_rules() -> list[InferenceRule]:
    """The standard rule set used by bootstrap()."""
    return [
        CausalChainTransitivityRule(),
        SymmetricContradictionRule(),
        InverseRelationRule(),
        CrossLayerCascadeRule(),
        EvidenceWeakeningRule(),
    ]
