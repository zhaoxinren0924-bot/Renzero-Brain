"""
Bootstrap -- assembles a fully configured OntologyEngine.

This is the only place in the codebase that knows about ALL the moving parts:
    - registers the entire T-Box (concepts + relations + properties)
    - attaches the reasoner with all standard rules
    - attaches the query interface

Call once at startup. Subsequent code uses the returned engine.
"""

from __future__ import annotations

from renzero_brain.core.engine          import OntologyEngine
from renzero_brain.core.namespace       import concept_iri, relation_iri
from renzero_brain.domain.concepts      import DOMAIN_CONCEPTS
from renzero_brain.domain.relations     import DOMAIN_RELATIONS, DOMAIN_PROPERTIES


def bootstrap(
    *,
    with_layer_archetypes: bool = True,
    registry: "EntityRegistry | None" = None,
) -> OntologyEngine:
    """
    Build a fully configured OntologyEngine.

    with_layer_archetypes:
        If True (default), creates one Individual per ConstraintLayer concept
        and asserts the propagatesTo chain L0->L1->L2->L3->L4.

    registry:
        If an EntityRegistry is supplied, seed() is called automatically,
        populating the ontology with 100+ domain entities and registering
        all aliases. Pass EntityRegistry() to get a ready-to-use registry
        alongside the engine:

            from renzero_brain.bridge.entity_registry import EntityRegistry
            reg = EntityRegistry(strict=False)
            engine = bootstrap(registry=reg)
            # engine has all domain entities; reg has all aliases
    """
    from typing import TYPE_CHECKING
    if TYPE_CHECKING:
        from renzero_brain.bridge.entity_registry import EntityRegistry
    engine = OntologyEngine()

    # T-Box: concepts
    for cd in DOMAIN_CONCEPTS:
        engine.register_concept(cd.iri, label=cd.label_en, parent=cd.parent, comment=cd.comment)

    # T-Box: relations
    for rd in DOMAIN_RELATIONS:
        engine.register_relation(
            rd.iri, domain=rd.domain, range_=rd.range,
            label=rd.label_zh, transitive=rd.transitive,
            symmetric=rd.symmetric, functional=rd.functional,
            inverse_of=rd.inverse_of, comment=rd.comment,
        )

    # T-Box: data properties
    for pd in DOMAIN_PROPERTIES:
        engine.register_data_property(
            pd.iri, domain=pd.domain, datatype=pd.datatype,
            label=pd.label_zh, functional=pd.functional, comment=pd.comment,
        )

    # Attach reasoner & query interface (lazy import to avoid circular deps)
    from renzero_brain.reasoning.reasoner import RuleReasoner
    from renzero_brain.reasoning.rules    import default_rules
    from renzero_brain.query.interface    import QueryInterface

    engine.attach_reasoner(RuleReasoner(rules=default_rules()))
    engine.attach_query(QueryInterface(engine))

    # A-Box archetypes for the constraint layers + propagation chain
    if with_layer_archetypes:
        _seed_layer_archetypes(engine)

    # Optional: seed 100+ domain entities + register all aliases
    if registry is not None:
        from renzero_brain.domain.seed import seed as _seed
        _seed(engine, registry)

    # Attach causal mechanism annotations
    from renzero_brain.domain.mechanisms import seed_mechanisms
    seed_mechanisms(engine)

    # Attach CausalReasoner to engine for convenient access
    from renzero_brain.query.causal_reasoning import CausalReasoner
    engine.causal = CausalReasoner(engine)

    return engine


def _seed_layer_archetypes(engine: OntologyEngine) -> None:
    """Create the L0-L5 archetype individuals and the L_n->L_{n+1} chain."""
    layer_concepts = [
        ("l0", concept_iri("L0EnergySupply")),
        ("l1", concept_iri("L1GridConstraint")),
        ("l2", concept_iri("L2ComputeCapacity")),
        ("l3", concept_iri("L3ModelEfficiency")),
        ("l4", concept_iri("L4AppMonetization")),
        ("l5", concept_iri("L5MacroRegime")),
    ]

    archetypes = []
    for kind, ci in layer_concepts:
        iri = engine.create_individual(
            kind=f"layer-archetype",
            concept=ci,
            identifier=kind,
            also_typed_as=[concept_iri("ConstraintLayer")],
        )
        archetypes.append(iri)

    propagates_to = relation_iri("propagatesTo")
    for src, tgt in zip(archetypes, archetypes[1:]):
        engine.assert_relation(src, propagates_to, tgt)

    # Trend states are used as values of `hasState`. They live as individuals
    # in addition to being concepts (OWL "punning"). We create one canonical
    # individual per trend state and reuse it.
    _seed_trend_state_individuals(engine)


def _seed_trend_state_individuals(engine: OntologyEngine) -> None:
    """
    Create one individual per trend state so they can be the object of `hasState`.

    Note: we deliberately use the same IRI as the concept (rzb:concept/AcceleratingTrend)
    and additionally type it as the concept itself. This is valid OWL "punning".
    """
    from rdflib import URIRef
    from rdflib.namespace import RDF
    from renzero_brain.core.graph_store import Provenance

    states = [
        "AcceleratingTrend", "StableTrend",
        "DeceleratingTrend", "ReversingTrend",
    ]
    prov = Provenance(asserted_by="bootstrap")
    for state_name in states:
        state_iri = concept_iri(state_name)
        # Type it as itself (so it counts as an instance of TrendState)
        engine.store.add_abox(state_iri, RDF.type, state_iri, provenance=prov)
