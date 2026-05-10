"""
DomainConfig — the universal interface that makes the causal intelligence
engine domain-agnostic.

The engine (OntologyEngine, CausalReasoner, SignalScorer, ActiveLearningPlanner,
GradientEvolution, IrreversibleValueVectors) is domain-independent.

The domain is a configuration object that provides:
    1. Layer taxonomy       — how the domain is stratified
    2. Entity catalog       — what actors and concepts exist
    3. Causal graph         — how they connect
    4. Signal sources       — where to find signals
    5. Agent context        — domain-specific LLM prompting
    6. Prediction templates — active learning targets

To add a new domain:
    1. Subclass DomainConfig
    2. Implement the six required methods
    3. Pass the config to load_domain()

Example:
    from renzero_brain.domain.base import load_domain
    from renzero_brain.domain.pharma import PharmaSupplyChainDomain

    engine, registry = load_domain(PharmaSupplyChainDomain())
    # Same engine, same pipeline, different causal world
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from renzero_brain.core.engine            import OntologyEngine
    from renzero_brain.bridge.entity_registry import EntityRegistry

_log = logging.getLogger(__name__)


# ── Data types ────────────────────────────────────────────────────────

@dataclass
class LayerSpec:
    """One layer in the domain's constraint hierarchy."""
    layer_id:    str     # e.g. "L0", "L1", "raw_material"
    label:       str     # e.g. "Energy & Power", "API Raw Material"
    description: str     # used in Layer Agent prompts
    color:       str     # hex for UI
    keywords:    list[str]  # for signal routing


@dataclass
class EntitySpec:
    """One named entity in the domain."""
    kind:        str            # e.g. "company", "hardware", "regulation"
    identifier:  str            # e.g. "tsmc", "hbm3e", "us-ear"
    canonical:   str            # display name
    aliases:     list[str]      # all known names for this entity
    layer_id:    str            # which layer this entity belongs to
    description: str = ""       # optional description


@dataclass
class CausalEdgeSpec:
    """One causal relationship."""
    source_kind:     str
    source_id:       str
    target_kind:     str
    target_id:       str
    confidence:      float          # initial prior (will be calibrated by verifications)
    mechanism:       str            # WHY A causes B
    lag_min_days:    int = 0
    lag_max_days:    int = 30
    conditions:      list[str] = field(default_factory=list)   # when link holds
    invalidation:    list[str] = field(default_factory=list)   # when link breaks


@dataclass
class SignalSourceSpec:
    """One signal source."""
    url:         str
    name:        str
    reliability: float          # 0-1
    tier:        int            # 1=specialist, 2=general, 3=financial, 4=regional
    layers:      list[str]      # which layers this source covers
    gap_types:   list[str]      # MECHANISM, INVALIDATION, CAUSE, etc.
    description: str = ""


@dataclass
class PredictionTemplateSpec:
    """One prediction template for active learning."""
    source_key:      str            # e.g. "hbm3e"
    target_key:      str            # e.g. "nvidia-h200"
    node_type:       str            # CAPACITY, PRICING, QUALIFICATION, etc.
    horizon_days:    int
    statement_tpl:   str            # template with {source}, {target}, {date}
    metric_tpl:      str            # falsification metric template
    source:          str            # where to verify


# ── Abstract base ─────────────────────────────────────────────────────

class DomainConfig(ABC):
    """
    Abstract base class for any causal intelligence domain.

    Subclass this to define a new domain. The engine will call these
    methods during bootstrap to populate the ontology and registry.
    """

    @property
    @abstractmethod
    def domain_id(self) -> str:
        """Short identifier, e.g. 'ai_infrastructure', 'pharma_supply_chain'."""

    @property
    @abstractmethod
    def domain_name(self) -> str:
        """Human-readable name."""

    @property
    @abstractmethod
    def domain_description(self) -> str:
        """One paragraph description of what this domain covers."""

    @abstractmethod
    def layers(self) -> list[LayerSpec]:
        """Ordered list of constraint layers, from physical to macro."""

    @abstractmethod
    def entities(self) -> list[EntitySpec]:
        """All named entities in the domain."""

    @abstractmethod
    def causal_edges(self) -> list[CausalEdgeSpec]:
        """All causal relationships with mechanisms."""

    @abstractmethod
    def signal_sources(self) -> list[SignalSourceSpec]:
        """RSS feeds and other signal sources."""

    @abstractmethod
    def prediction_templates(self) -> list[PredictionTemplateSpec]:
        """Active learning prediction templates."""

    def synthesis_context(self) -> str:
        """
        Domain-specific context injected into SynthesisAgent prompt.
        Default: generated from domain_description + layers.
        """
        layer_names = " → ".join(l.label for l in self.layers())
        return (
            f"Domain: {self.domain_name}. "
            f"Constraint hierarchy: {layer_names}. "
            f"{self.domain_description}"
        )

    def layer_agent_context(self, layer_id: str) -> str:
        """Domain context for a specific layer's agent prompt."""
        layer = next((l for l in self.layers() if l.layer_id == layer_id), None)
        if layer is None:
            return ""
        return (
            f"You are analyzing the {layer.label} layer in the {self.domain_name} domain. "
            f"{layer.description}"
        )

    def critical_chains(self) -> list[tuple[tuple[str, str], tuple[str, str]]]:
        """
        List of (source, target) entity pairs that form the most critical
        causal chains for active learning and gap analysis.

        Default: all edges with confidence < 0.90.
        Override to specify exactly which chains to track.
        """
        return [
            ((e.source_kind, e.source_id), (e.target_kind, e.target_id))
            for e in self.causal_edges()
            if e.confidence < 0.90
        ]

    def gap_type_sources(self) -> dict[str, list[str]]:
        """
        Map from CausalNodeType → list of source names for gap reports.
        """
        result: dict[str, list[str]] = {}
        for src in self.signal_sources():
            for gap_type in src.gap_types:
                result.setdefault(gap_type, []).append(src.name)
        return result

    def stats(self) -> dict:
        return {
            "domain_id":       self.domain_id,
            "domain_name":     self.domain_name,
            "layers":          len(self.layers()),
            "entities":        len(self.entities()),
            "causal_edges":    len(self.causal_edges()),
            "signal_sources":  len(self.signal_sources()),
            "prediction_templates": len(self.prediction_templates()),
        }


# ── Domain loader ─────────────────────────────────────────────────────

def load_domain(
    config: DomainConfig,
) -> tuple["OntologyEngine", "EntityRegistry"]:
    """
    Bootstrap the engine with a domain configuration.

    Usage:
        from renzero_brain.domain.base import load_domain
        from renzero_brain.domain.ai_infrastructure import AIInfrastructureDomain

        engine, registry = load_domain(AIInfrastructureDomain())

    Returns:
        (engine, registry) ready for use with any pipeline component.
    """
    from renzero_brain import bootstrap as _bootstrap
    from renzero_brain.bridge.entity_registry import EntityRegistry
    from renzero_brain.core.namespace         import individual_iri, concept_iri, property_iri
    from renzero_brain.query.causal_reasoning import CausalReasoner, attach_mechanism
    from rdflib import Literal, URIRef
    from rdflib.namespace import RDF, RDFS, XSD

    _log.info("Loading domain: %s", config.domain_name)

    # 1. Boot bare engine (no domain seed)
    engine   = _bootstrap(registry=None)
    registry = EntityRegistry(strict=False)

    # 2. Register entities in T-Box and seed A-Box
    for spec in config.entities():
        # T-Box: declare concept
        kind_concept = concept_iri(spec.kind)
        engine.store.tbox.add((kind_concept, RDF.type, RDFS.Class))

        # A-Box: assert individual
        ind = individual_iri(spec.kind, spec.identifier)
        engine.store.abox.add((ind, RDF.type, kind_concept))
        engine.store.abox.add((ind, RDFS.label, Literal(spec.canonical)))
        if spec.description:
            from rdflib.namespace import DCTERMS
            engine.store.abox.add((ind, RDFS.comment, Literal(spec.description)))

        # Registry: all aliases → IRI
        registry.register(ind, spec.canonical, *spec.aliases)

    # 3. Assert causal edges with mechanisms
    from renzero_brain.core.namespace import relation_iri
    causes = relation_iri("causes")
    from renzero_brain.bridge.asserter import Provenance

    for edge in config.causal_edges():
        src = individual_iri(edge.source_kind, edge.source_id)
        tgt = individual_iri(edge.target_kind, edge.target_id)

        from renzero_brain.core.graph_store import Provenance as Prov
        engine.store.add_abox(src, causes, tgt,
            provenance=Prov(asserted_by="DomainLoader", confidence=edge.confidence))

        if edge.mechanism:
            try:
                attach_mechanism(engine, src, tgt,
                    mechanism=edge.mechanism,
                    lag_min_days=edge.lag_min_days,
                    lag_max_days=edge.lag_max_days,
                    conditions=edge.conditions)
            except Exception as exc:
                _log.warning("Mechanism attach failed %s→%s: %s",
                             edge.source_id, edge.target_id, exc)

    # 4. Run inference to close causal chains
    engine.run_inference()

    # 5. Attach CausalReasoner
    engine.causal = CausalReasoner(engine)

    # 6. Store domain config on engine for downstream use
    engine.domain_config = config

    stats = config.stats()
    _log.info(
        "Domain loaded: %s | %d entities | %d edges | %d sources",
        stats["domain_name"], stats["entities"],
        stats["causal_edges"], stats["signal_sources"],
    )
    return engine, registry
