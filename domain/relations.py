"""
Domain relations and properties for the AI infrastructure ontology.

Relations are object properties (IRI -> IRI).
Properties are data properties (IRI -> Literal).

Key transitive relations:
    causes      -- A causes B; if B causes C, A causes C (closure)
    partOf      -- structural containment
    locatedIn   -- geographical containment
    dependsOn   -- A depends on B (inverse: enables)

Key axioms (will be enforced by reasoner):
    contradicts is symmetric
    causes is transitive
    dependsOn <-> enables (inverse)
"""

from __future__ import annotations

from typing import NamedTuple

from rdflib import URIRef
from rdflib.namespace import XSD

from renzero_brain.core.namespace import concept_iri, relation_iri, property_iri


class RelationDef(NamedTuple):
    iri:        URIRef
    label_zh:   str
    domain:     URIRef
    range:      URIRef
    transitive: bool
    symmetric:  bool
    functional: bool
    inverse_of: URIRef | None
    comment:    str


class PropertyDef(NamedTuple):
    iri:        URIRef
    label_zh:   str
    domain:     URIRef
    datatype:   URIRef
    functional: bool
    comment:    str


# -- Object properties (relations) ---------------------------------

DOMAIN_RELATIONS: tuple[RelationDef, ...] = (
    # -- Structural ------------------------------------------------
    RelationDef(relation_iri("partOf"),             "属于",
                concept_iri("Entity"), concept_iri("Entity"),
                transitive=True, symmetric=False, functional=False,
                inverse_of=None,
                comment="A is part of B (transitive)"),

    RelationDef(relation_iri("locatedIn"),          "位于",
                concept_iri("Entity"), concept_iri("Entity"),
                transitive=True, symmetric=False, functional=False,
                inverse_of=None, comment=""),

    RelationDef(relation_iri("ownedBy"),            "归属于",
                concept_iri("Entity"), concept_iri("Organization"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None, comment=""),

    RelationDef(relation_iri("manufactures"),       "制造",
                concept_iri("Company"), concept_iri("Hardware"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None, comment=""),

    RelationDef(relation_iri("regulates"),          "监管",
                concept_iri("GovernmentBody"), concept_iri("Entity"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None, comment=""),

    # -- Causal (the most important) -------------------------------
    RelationDef(relation_iri("causes"),             "导致",
                concept_iri("Entity"), concept_iri("Entity"),
                transitive=True, symmetric=False, functional=False,
                inverse_of=None,
                comment="A causes B (transitive -- fundamental for cascade reasoning)"),

    RelationDef(relation_iri("constrains"),         "约束",
                concept_iri("ConstraintLayer"), concept_iri("ConstraintLayer"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None,
                comment="L0 constrains L1: energy supply constrains grid capacity"),

    RelationDef(relation_iri("dependsOn"),          "依赖",
                concept_iri("Entity"), concept_iri("Entity"),
                transitive=True, symmetric=False, functional=False,
                inverse_of=relation_iri("enables"),
                comment="A depends on B (inverse of enables)"),

    RelationDef(relation_iri("enables"),            "支持",
                concept_iri("Entity"), concept_iri("Entity"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=relation_iri("dependsOn"),
                comment="A enables B (inverse of dependsOn)"),

    # -- Signals <-> Entities ----------------------------------------
    RelationDef(relation_iri("mentions"),           "提及",
                concept_iri("Signal"), concept_iri("Entity"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None, comment=""),

    RelationDef(relation_iri("affects"),            "影响",
                concept_iri("Signal"), concept_iri("Entity"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None,
                comment="Signal asserts that the entity is affected"),

    # -- Layer assignment & cascade --------------------------------
    RelationDef(relation_iri("belongsToLayer"),     "归属于层",
                concept_iri("Entity"), concept_iri("ConstraintLayer"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None, comment=""),

    RelationDef(relation_iri("propagatesTo"),       "传导至",
                concept_iri("ConstraintLayer"), concept_iri("ConstraintLayer"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None,
                comment="Changes in L_n propagate to L_m with some lag"),

    RelationDef(relation_iri("hasState"),           "处于状态",
                concept_iri("ConstraintLayer"), concept_iri("TrendState"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None,
                comment="Current trend state of the layer"),

    # -- Intelligence relations ------------------------------------
    RelationDef(relation_iri("supportedBy"),        "由...支持",
                concept_iri("Intelligence"), concept_iri("Signal"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None,
                comment="Intelligence is grounded in these signals (evidence)"),

    RelationDef(relation_iri("contradicts"),        "矛盾于",
                concept_iri("Intelligence"), concept_iri("Intelligence"),
                transitive=False, symmetric=True, functional=False,
                inverse_of=None,
                comment="Two pieces of intelligence make incompatible claims"),

    RelationDef(relation_iri("derivedFrom"),        "推导自",
                concept_iri("Intelligence"), concept_iri("Intelligence"),
                transitive=True, symmetric=False, functional=False,
                inverse_of=None,
                comment="Action derives from Thesis derives from Judgment"),

    RelationDef(relation_iri("verifiedBy"),         "由...验证",
                concept_iri("Prediction"), concept_iri("VerificationOutcome"),
                transitive=False, symmetric=False, functional=True,
                inverse_of=None,
                comment="Each prediction has at most one verification outcome"),

    RelationDef(relation_iri("invalidates"),        "使...失效",
                concept_iri("Signal"), concept_iri("Intelligence"),
                transitive=False, symmetric=False, functional=False,
                inverse_of=None,
                comment="Signal triggers intelligence's invalidation condition"),
)


# -- Data properties -----------------------------------------------

DOMAIN_PROPERTIES: tuple[PropertyDef, ...] = (
    PropertyDef(property_iri("hasReliability"),     "可靠性分数",
                concept_iri("Signal"), XSD.float, True,
                "Source reliability EMA, 0.0-1.0"),

    PropertyDef(property_iri("hasConfidence"),      "置信度",
                concept_iri("Intelligence"), XSD.float, True,
                "Confidence score, 0.0-1.0"),

    PropertyDef(property_iri("hasAlphaBandLow"),    "Alpha 区间下界",
                concept_iri("Judgment"), XSD.float, True, ""),
    PropertyDef(property_iri("hasAlphaBandMid"),    "Alpha 区间中值",
                concept_iri("Judgment"), XSD.float, True, ""),
    PropertyDef(property_iri("hasAlphaBandHigh"),   "Alpha 区间上界",
                concept_iri("Judgment"), XSD.float, True, ""),

    PropertyDef(property_iri("hasDisagreement"),    "引擎分歧度",
                concept_iri("Judgment"), XSD.float, True,
                "If > 0.3, signal_clarity becomes AMBIGUOUS"),

    PropertyDef(property_iri("hasPropagationLag"),  "传导延迟天数",
                concept_iri("Entity"), XSD.integer, False,
                "Expected lag (in days) for cascade propagation"),

    PropertyDef(property_iri("hasTimestamp"),       "时间戳",
                concept_iri("Signal"), XSD.dateTime, True, ""),

    PropertyDef(property_iri("hasContent"),         "内容",
                concept_iri("Signal"), XSD.string, True, ""),

    PropertyDef(property_iri("hasStatement"),       "陈述",
                concept_iri("Intelligence"), XSD.string, True,
                "The natural-language judgment/warning/thesis statement"),

    PropertyDef(property_iri("hasUrgencyLevel"),    "紧急级别",
                concept_iri("Warning"), XSD.string, True,
                "P0 | P1 | P2 | P3"),

    PropertyDef(property_iri("hasAggregateEntailment"), "证据蕴含分",
                concept_iri("Judgment"), XSD.float, True,
                "Aggregate entailment score; must be >= 0.70 to publish"),
)
