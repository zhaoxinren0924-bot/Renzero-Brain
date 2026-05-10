"""
Causal Reasoning Engine for Renzero Brain.

Extends the base ontology query layer to support:

  1. CausalChainAnalyzer
     - Multi-path chain discovery (not just shortest path)
     - Chain strength = product of edge confidences
     - Multi-path combination: P(A->C) via parallel paths
     - Binding constraint identification (weakest link)
     - Transmission lag accumulation across hops

  2. CausalMechanism
     - Mechanism text attached to every causal edge
     - Transmission lag range (min_days, max_days)
     - Conditions for link to hold
     - These become searchable and explainable

  3. CausalInterventionSimulator
     - Qualitative "what if" queries
     - Propagates directional change through causal graph
     - Respects edge confidence as transmission coefficient
     - Returns ordered list of downstream effects with strength estimates

Why this matters:
  Most intelligence systems do correlation analysis.
  The ontology lets us do causal analysis -- but only if we exploit it fully.

  "CoWoS is correlated with H200 lead times" = any Bloomberg terminal.
  "CoWoS constrains H200 via packaging interposer dependency;
   a 30% capacity increase translates to 6-8 week lead time reduction
   within 4-6 weeks, with 0.71 confidence" = genuine causal insight.

Pearl hierarchy coverage:
  Level 1 (association):    Already done by ontology + LLM agents.
  Level 2 (intervention):   This module: CausalInterventionSimulator.
  Level 3 (counterfactual): Groundwork laid here; full implementation
                            requires historical state snapshots (future).
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from rdflib import Literal, URIRef, BNode
from rdflib.namespace import RDF, RDFS, XSD

from renzero_brain.core.namespace import (
    RZB, concept_iri, individual_iri, property_iri, relation_iri,
)

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine

_log = logging.getLogger(__name__)

_CAUSES = relation_iri("causes")


# ====================================================================
# Data classes
# ====================================================================

@dataclass
class CausalEdge:
    """A single step in a causal chain, enriched with mechanism data."""
    subject:      URIRef
    object:       URIRef
    confidence:   float
    mechanism:    Optional[str]  = None   # "CoWoS is required for H200 HBM integration"
    lag_min_days: int            = 0      # minimum transmission lag
    lag_max_days: int            = 30     # maximum transmission lag
    conditions:   list[str]      = field(default_factory=list)

    def label(self) -> str:
        s = str(self.subject).split("/")[-1]
        o = str(self.object).split("/")[-1]
        return f"{s} --[{self.confidence:.2f}]--> {o}"


@dataclass
class CausalPath:
    """One complete path from source to target."""
    nodes:         list[URIRef]
    edges:         list[CausalEdge]
    path_strength: float          # product of edge confidences
    lag_min_days:  int            # sum of minimum lags
    lag_max_days:  int            # sum of maximum lags

    def binding_edge(self) -> CausalEdge:
        """The weakest link -- the edge that limits the chain."""
        return min(self.edges, key=lambda e: e.confidence)

    def summary(self) -> str:
        labels = [str(n).split("/")[-1] for n in self.nodes]
        return " -> ".join(labels) + f" (strength={self.path_strength:.3f}, lag={self.lag_min_days}-{self.lag_max_days}d)"


@dataclass
class CausalChainAnalysis:
    """
    Rich analysis of the causal relationship between two entities.
    Includes all paths, not just the shortest.
    """
    source:            URIRef
    target:            URIRef
    all_paths:         list[CausalPath]
    strongest_path:    Optional[CausalPath]
    combined_strength: float         # P = 1 - prod(1 - P_i) across parallel paths
    binding_edge:      Optional[CausalEdge]
    total_lag_min:     int
    total_lag_max:     int

    def is_direct(self) -> bool:
        return any(len(p.nodes) == 2 for p in self.all_paths)

    def parallel_paths_count(self) -> int:
        return len(self.all_paths)

    def human_readable(self) -> str:
        lines = [
            f"Causal analysis: {str(self.source).split('/')[-1]} -> {str(self.target).split('/')[-1]}",
            f"  Combined causal strength: {self.combined_strength:.3f}",
            f"  Parallel paths: {len(self.all_paths)}",
            f"  Expected transmission lag: {self.total_lag_min}-{self.total_lag_max} days",
        ]
        if self.binding_edge:
            lines.append(
                f"  Binding constraint: {self.binding_edge.label()} "
                f"(confidence {self.binding_edge.confidence:.2f})"
            )
            if self.binding_edge.mechanism:
                lines.append(f"  Mechanism: {self.binding_edge.mechanism}")
        if self.strongest_path:
            lines.append(f"  Strongest path: {self.strongest_path.summary()}")
        return "\n".join(lines)


@dataclass
class InterventionEffect:
    """One downstream effect of a causal intervention."""
    entity:         URIRef
    direction:      str     # "INCREASE" | "DECREASE" | "DESTABILIZE"
    strength:       float   # 0.0-1.0; product of edge confidences along propagation path
    hop_distance:   int     # how many causal steps from the intervention point
    via_entity:     Optional[URIRef]   # the intermediate entity that transmits this effect
    lag_min_days:   int
    lag_max_days:   int

    def label(self) -> str:
        name = str(self.entity).split("/")[-1]
        return (
            f"{name}: {self.direction} "
            f"(strength={self.strength:.3f}, "
            f"lag={self.lag_min_days}-{self.lag_max_days}d, "
            f"hops={self.hop_distance})"
        )


@dataclass
class InterventionResult:
    """Result of a 'what if' intervention query."""
    intervention_entity:  URIRef
    intervention_direction: str    # "INCREASE" | "DECREASE"
    intervention_magnitude: str    # "SMALL" | "MEDIUM" | "LARGE"
    effects:              list[InterventionEffect]   # sorted by strength desc
    max_propagation_depth: int

    def human_readable(self) -> str:
        entity_name = str(self.intervention_entity).split("/")[-1]
        lines = [
            f"Intervention: {self.intervention_direction} {entity_name} by {self.intervention_magnitude}",
            f"Downstream effects (sorted by causal strength):",
        ]
        for eff in self.effects:
            lines.append(f"  {eff.label()}")
        return "\n".join(lines)


# ====================================================================
# Mechanism storage helpers
# ====================================================================

# IRIs for mechanism metadata stored as reified triples
_MECHANISM_TEXT  = URIRef(str(RZB) + "mechanismText")
_LAG_MIN_DAYS    = URIRef(str(RZB) + "lagMinDays")
_LAG_MAX_DAYS    = URIRef(str(RZB) + "lagMaxDays")
_LINK_CONDITION  = URIRef(str(RZB) + "linkCondition")


def attach_mechanism(
    engine: "OntologyEngine",
    cause: URIRef,
    effect: URIRef,
    *,
    mechanism: str,
    lag_min_days: int = 0,
    lag_max_days: int = 30,
    conditions: Optional[list[str]] = None,
) -> None:
    """
    Annotate an existing causal edge with mechanism metadata.

    The mechanism is stored via reification on the edge triple.
    Multiple mechanisms can be attached to the same edge (additive).

    Usage:
        attach_mechanism(
            engine,
            cause=cowos_iri,
            effect=h200_iri,
            mechanism="CoWoS interposer is required for H200 HBM3e integration; "
                      "TSMC controls 100% of CoWoS-L production",
            lag_min_days=2,
            lag_max_days=8,
            conditions=["NVIDIA has no approved alternative packaging"],
        )
    """
    # Find or create the reification node for this edge
    stmt_node = _find_or_create_stmt_node(engine, cause, _CAUSES, effect)

    engine.store.abox.add((stmt_node, _MECHANISM_TEXT, Literal(mechanism)))
    engine.store.abox.add((stmt_node, _LAG_MIN_DAYS, Literal(lag_min_days, datatype=XSD.integer)))
    engine.store.abox.add((stmt_node, _LAG_MAX_DAYS, Literal(lag_max_days, datatype=XSD.integer)))
    for cond in (conditions or []):
        engine.store.abox.add((stmt_node, _LINK_CONDITION, Literal(cond)))


def _find_or_create_stmt_node(
    engine: "OntologyEngine",
    s: URIRef, p: URIRef, o: URIRef,
) -> BNode:
    """Find the reification node for (s, p, o), creating one if not present."""
    for node in engine.store.abox.subjects(RDF.type, RDF.Statement):
        if (
            (node, RDF.subject,   s) in engine.store.abox
            and (node, RDF.predicate, p) in engine.store.abox
            and (node, RDF.object,   o) in engine.store.abox
        ):
            return node
    # Create new reification
    node = BNode()
    engine.store.abox.add((node, RDF.type,      RDF.Statement))
    engine.store.abox.add((node, RDF.subject,   s))
    engine.store.abox.add((node, RDF.predicate, p))
    engine.store.abox.add((node, RDF.object,    o))
    return node


def _read_edge_metadata(engine: "OntologyEngine", s: URIRef, o: URIRef) -> CausalEdge:
    """Read mechanism metadata for the causes edge (s, causes, o)."""
    confidence = 0.70  # default

    # Read confidence from provenance
    from renzero_brain.core.namespace import RZB as _RZB
    for stmt in engine.store.abox.subjects(RDF.subject, s):
        pred = next(engine.store.abox.objects(stmt, RDF.predicate), None)
        obj  = next(engine.store.abox.objects(stmt, RDF.object),    None)
        if pred == _CAUSES and obj == o:
            conf_lit = next(engine.store.abox.objects(stmt, _RZB.assertionConfidence), None)
            if conf_lit is not None:
                confidence = float(conf_lit)
            break

    # Read mechanism from reification
    mechanism    = None
    lag_min      = 0
    lag_max      = 30
    conditions: list[str] = []

    for stmt in engine.store.abox.subjects(RDF.type, RDF.Statement):
        subj = next(engine.store.abox.objects(stmt, RDF.subject),   None)
        pred = next(engine.store.abox.objects(stmt, RDF.predicate), None)
        obj  = next(engine.store.abox.objects(stmt, RDF.object),    None)
        if subj == s and pred == _CAUSES and obj == o:
            m = next(engine.store.abox.objects(stmt, _MECHANISM_TEXT), None)
            if m:
                mechanism = str(m)
            mn = next(engine.store.abox.objects(stmt, _LAG_MIN_DAYS), None)
            mx = next(engine.store.abox.objects(stmt, _LAG_MAX_DAYS), None)
            if mn:
                lag_min = int(mn)
            if mx:
                lag_max = int(mx)
            for c in engine.store.abox.objects(stmt, _LINK_CONDITION):
                conditions.append(str(c))
            break

    return CausalEdge(
        subject=s, object=o, confidence=confidence,
        mechanism=mechanism, lag_min_days=lag_min, lag_max_days=lag_max,
        conditions=conditions,
    )


# ====================================================================
# Causal Chain Analyzer
# ====================================================================

class CausalChainAnalyzer:
    """
    Rich causal chain analysis between two entities.

    Unlike the base query.causal_chain() which returns only the shortest path,
    this class finds ALL paths up to a configurable depth, computes per-path
    strength (product of edge confidences), and combines parallel paths.

    Key insight: two independent weak causal paths can combine to give a
    stronger combined causal claim than either alone.

    P(combined) = 1 - prod(1 - P_i) for independent parallel paths

    Example:
        CoWoS -> H200 via two paths:
            Path 1: CoWoS -> H200_packaging_capacity -> H200_supply (0.88 * 0.80 = 0.70)
            Path 2: CoWoS -> TSMC_allocation -> H200_supply (0.82 * 0.75 = 0.62)

        Combined P = 1 - (1-0.70) * (1-0.62) = 1 - 0.30 * 0.38 = 1 - 0.114 = 0.886
    """

    MAX_PATH_DEPTH = 6
    MAX_PATHS      = 20    # stop after finding this many paths

    def __init__(self, engine: "OntologyEngine") -> None:
        self._engine = engine

    def analyze(
        self,
        source: URIRef,
        target: URIRef,
        *,
        max_depth: int = MAX_PATH_DEPTH,
    ) -> CausalChainAnalysis:
        """
        Find and analyze all causal paths from source to target.
        """
        all_paths = self._find_all_paths(source, target, max_depth)

        if not all_paths:
            return CausalChainAnalysis(
                source=source, target=target, all_paths=[],
                strongest_path=None, combined_strength=0.0,
                binding_edge=None, total_lag_min=0, total_lag_max=0,
            )

        # Sort by strength
        all_paths.sort(key=lambda p: p.path_strength, reverse=True)
        strongest = all_paths[0]

        # Combined strength via independent paths formula
        combined = self._combine_path_strengths(all_paths)

        # Overall binding edge (weakest across all edges on strongest path)
        binding = strongest.binding_edge()

        # Lag from strongest path
        lag_min = strongest.lag_min_days
        lag_max = strongest.lag_max_days

        return CausalChainAnalysis(
            source=source, target=target,
            all_paths=all_paths,
            strongest_path=strongest,
            combined_strength=combined,
            binding_edge=binding,
            total_lag_min=lag_min,
            total_lag_max=lag_max,
        )

    def chain_strength(self, source: URIRef, target: URIRef) -> float:
        """Quick access to combined causal strength between two entities."""
        return self.analyze(source, target).combined_strength

    def _find_all_paths(
        self, source: URIRef, target: URIRef, max_depth: int,
    ) -> list[CausalPath]:
        """
        BFS / DFS to find all simple paths from source to target
        within max_depth hops.
        """
        # Build adjacency list from abox (asserted edges only, no closure shortcuts)
        adj: dict[URIRef, list[URIRef]] = defaultdict(list)
        for s, _, o in self._engine.store.abox.triples((None, _CAUSES, None)):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                adj[s].append(o)

        paths: list[CausalPath] = []
        # DFS with path tracking
        stack: list[tuple[URIRef, list[URIRef]]] = [(source, [source])]

        while stack and len(paths) < self.MAX_PATHS:
            current, path = stack.pop()
            if current == target and len(path) > 1:
                edges = self._path_to_edges(path)
                if edges:
                    causal_path = CausalPath(
                        nodes=path,
                        edges=edges,
                        path_strength=self._path_strength(edges),
                        lag_min_days=sum(e.lag_min_days for e in edges),
                        lag_max_days=sum(e.lag_max_days for e in edges),
                    )
                    paths.append(causal_path)
                continue

            if len(path) > max_depth:
                continue

            for neighbor in adj.get(current, []):
                if neighbor not in path:  # avoid cycles
                    stack.append((neighbor, path + [neighbor]))

        return paths

    def _path_to_edges(self, nodes: list[URIRef]) -> list[CausalEdge]:
        edges = []
        for s, o in zip(nodes, nodes[1:]):
            edge = _read_edge_metadata(self._engine, s, o)
            edges.append(edge)
        return edges

    @staticmethod
    def _path_strength(edges: list[CausalEdge]) -> float:
        """Product of edge confidences along the path."""
        strength = 1.0
        for e in edges:
            strength *= e.confidence
        return round(strength, 4)

    @staticmethod
    def _combine_path_strengths(paths: list[CausalPath]) -> float:
        """
        Combine independent parallel paths.
        P(combined) = 1 - prod(1 - P_i)

        This is the correct formula when paths are independent --
        i.e., when failure of one path does not affect others.
        In reality paths often share intermediate nodes, making them
        correlated, so this is an upper bound.
        """
        failure_prob = 1.0
        for path in paths:
            failure_prob *= (1.0 - path.path_strength)
        return round(1.0 - failure_prob, 4)


# ====================================================================
# Causal Intervention Simulator
# ====================================================================

class CausalInterventionSimulator:
    """
    Answers "what if" questions by propagating directional changes
    through the causal graph.

    Pearl Level 2: Intervention (do-calculus style, qualitative).

    The simulator models each entity's state as a signed direction
    (INCREASE / DECREASE / DESTABILIZE) and propagates it downstream
    through causal edges, with the edge confidence as the transmission
    coefficient.

    This is a qualitative SEM (Structural Equation Model):
        Effect(B) = f(Cause(A), edge_confidence(A->B))

    For quantitative simulation, edge mechanisms would need numeric
    transfer functions. That requires empirical calibration from
    verification data -- a natural extension once the evidence
    propagation system has run for 12+ months.
    """

    MAX_DEPTH = 5

    def __init__(self, engine: "OntologyEngine") -> None:
        self._engine  = engine
        self._analyzer = CausalChainAnalyzer(engine)

    def simulate(
        self,
        entity: URIRef,
        direction: str,            # "INCREASE" | "DECREASE"
        magnitude: str = "MEDIUM", # "SMALL" | "MEDIUM" | "LARGE"
        *,
        max_depth: int = MAX_DEPTH,
        min_effect_strength: float = 0.10,
    ) -> InterventionResult:
        """
        Propagate a directional change from `entity` through all downstream
        causal links, weighted by edge confidence.

        Returns effects sorted by causal strength (strongest first).

        Example:
            simulator.simulate(cowos_iri, "DECREASE", "LARGE")
            # Returns: H200 supply DECREASE (0.88), B200 supply DECREASE (0.82),
            #          Anthropic compute DECREASE (0.66), ...
        """
        if direction not in ("INCREASE", "DECREASE"):
            raise ValueError(f"direction must be INCREASE or DECREASE, got {direction!r}")

        magnitude_scale = {"SMALL": 0.5, "MEDIUM": 1.0, "LARGE": 1.3}.get(magnitude, 1.0)

        # BFS from entity, collecting (downstream_entity, strength, hops, via)
        effects: dict[URIRef, InterventionEffect] = {}
        queue: deque[tuple[URIRef, float, int, Optional[URIRef], int, int]] = deque()

        # Seed with direct neighbors
        for _, _, neighbor in self._engine.store.abox.triples((entity, _CAUSES, None)):
            if isinstance(neighbor, URIRef) and neighbor != entity:
                edge = _read_edge_metadata(self._engine, entity, neighbor)
                initial_strength = edge.confidence * magnitude_scale
                initial_strength = min(0.99, initial_strength)
                queue.append((neighbor, initial_strength, 1, None, edge.lag_min_days, edge.lag_max_days))
                # Also check inferred edges
        for _, _, neighbor in self._engine.store.inferred.triples((entity, _CAUSES, None)):
            if isinstance(neighbor, URIRef) and neighbor != entity:
                edge = _read_edge_metadata(self._engine, entity, neighbor)
                initial_strength = edge.confidence * magnitude_scale
                queue.append((neighbor, min(0.99, initial_strength), 1, entity,
                              edge.lag_min_days, edge.lag_max_days))

        visited: set[URIRef] = {entity}

        while queue:
            current, strength, hops, via, lag_min, lag_max = queue.popleft()

            if current in visited or hops > max_depth:
                continue
            if strength < min_effect_strength:
                continue

            visited.add(current)

            effect_direction = direction  # simplified: same direction propagates
            effects[current] = InterventionEffect(
                entity=current,
                direction=effect_direction,
                strength=round(strength, 4),
                hop_distance=hops,
                via_entity=via,
                lag_min_days=lag_min,
                lag_max_days=lag_max,
            )

            # Propagate to next level
            for graph in (self._engine.store.abox, self._engine.store.inferred):
                for _, _, neighbor in graph.triples((current, _CAUSES, None)):
                    if isinstance(neighbor, URIRef) and neighbor not in visited:
                        next_edge = _read_edge_metadata(self._engine, current, neighbor)
                        next_strength = strength * next_edge.confidence
                        next_lag_min  = lag_min + next_edge.lag_min_days
                        next_lag_max  = lag_max + next_edge.lag_max_days
                        queue.append((
                            neighbor, next_strength, hops + 1, current,
                            next_lag_min, next_lag_max,
                        ))

        # Sort by strength descending
        sorted_effects = sorted(
            effects.values(), key=lambda e: e.strength, reverse=True,
        )

        return InterventionResult(
            intervention_entity=entity,
            intervention_direction=direction,
            intervention_magnitude=magnitude,
            effects=sorted_effects,
            max_propagation_depth=max(e.hop_distance for e in sorted_effects) if sorted_effects else 0,
        )

    def compare_interventions(
        self,
        entity_a: URIRef,
        entity_b: URIRef,
        direction: str,
        target: URIRef,
    ) -> dict:
        """
        Compare two potential interventions: which has greater causal
        impact on the target entity?

        Useful for: "Is it more effective to relieve CoWoS constraints
        or HBM3e constraints to increase H200 supply?"
        """
        result_a = self.simulate(entity_a, direction)
        result_b = self.simulate(entity_b, direction)

        def effect_on_target(result: InterventionResult) -> Optional[InterventionEffect]:
            return next((e for e in result.effects if e.entity == target), None)

        ea = effect_on_target(result_a)
        eb = effect_on_target(result_b)

        strength_a = ea.strength if ea else 0.0
        strength_b = eb.strength if eb else 0.0

        return {
            "entity_a": str(entity_a).split("/")[-1],
            "entity_b": str(entity_b).split("/")[-1],
            "target":   str(target).split("/")[-1],
            "direction": direction,
            "strength_a": strength_a,
            "strength_b": strength_b,
            "winner":     "A" if strength_a >= strength_b else "B",
            "stronger_by": abs(strength_a - strength_b),
        }


# ====================================================================
# High-level CausalReasoner facade
# ====================================================================

class CausalReasoner:
    """
    Single entry point for all causal reasoning queries.

    Attach to the OntologyEngine for convenient access:
        engine.causal = CausalReasoner(engine)
    """

    def __init__(self, engine: "OntologyEngine") -> None:
        self.analyzer     = CausalChainAnalyzer(engine)
        self.simulator    = CausalInterventionSimulator(engine)
        self._engine      = engine

    def explain(
        self,
        cause: URIRef,
        effect: URIRef,
    ) -> str:
        """
        Produce a human-readable causal explanation.
        This is the natural language rendering of the ontology's causal knowledge.
        """
        analysis = self.analyzer.analyze(cause, effect)
        if not analysis.all_paths:
            return (
                f"No causal path found from "
                f"{str(cause).split('/')[-1]} to {str(effect).split('/')[-1]}"
            )
        return analysis.human_readable()

    def binding_constraint(self, target: URIRef) -> Optional[CausalEdge]:
        """
        Find the single causal edge that most constrains the target entity --
        the weakest link in the strongest causal path to the target.

        Usage: "What is the binding constraint on H200 supply right now?"
        """
        # Find all entities that directly cause the target
        direct_causes: list[URIRef] = []
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for s, _, _ in graph.triples((None, _CAUSES, target)):
                if isinstance(s, URIRef):
                    direct_causes.append(s)

        if not direct_causes:
            return None

        # Among direct causes, find the one whose edge to target is weakest
        # (the weakest direct cause is the binding constraint)
        weakest: Optional[CausalEdge] = None
        for cause in direct_causes:
            edge = _read_edge_metadata(self._engine, cause, target)
            if weakest is None or edge.confidence < weakest.confidence:
                weakest = edge
        return weakest

    def what_if(
        self,
        entity: URIRef,
        direction: str,
        magnitude: str = "MEDIUM",
    ) -> InterventionResult:
        """
        Convenience alias for CausalInterventionSimulator.simulate().
        """
        return self.simulator.simulate(entity, direction, magnitude)

    def root_causes_of(
        self,
        target: URIRef,
        max_depth: int = 4,
    ) -> list[dict]:
        """
        Find entities that causally influence `target` with the highest
        combined strength. Useful for:
        "What are the root causes of H200 supply constraints?"
        """
        # BFS backwards through the causal graph
        adj_reverse: dict[URIRef, list[URIRef]] = defaultdict(list)
        for graph in (self._engine.store.abox, self._engine.store.inferred):
            for s, _, o in graph.triples((None, _CAUSES, None)):
                if isinstance(s, URIRef) and isinstance(o, URIRef):
                    adj_reverse[o].append(s)

        results: dict[URIRef, float] = {}
        queue: deque[tuple[URIRef, float, int]] = deque([(target, 1.0, 0)])
        visited: set[URIRef] = {target}

        while queue:
            current, reach_strength, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for cause in adj_reverse.get(current, []):
                if cause in visited:
                    continue
                visited.add(cause)
                edge = _read_edge_metadata(self._engine, cause, current)
                path_strength = reach_strength * edge.confidence
                existing = results.get(cause, 0.0)
                results[cause] = max(existing, path_strength)
                queue.append((cause, path_strength, depth + 1))

        return sorted(
            [
                {
                    "entity":    iri,
                    "label":     str(iri).split("/")[-1],
                    "strength":  round(strength, 4),
                }
                for iri, strength in results.items()
            ],
            key=lambda r: r["strength"],
            reverse=True,
        )
