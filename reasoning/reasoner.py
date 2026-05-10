"""
RuleReasoner -- runs a set of InferenceRules to a fixed point.

A fixed point is reached when an iteration produces zero new triples.
We cap the iteration count to prevent runaway in case of buggy rules.

The reasoner does not modify the asserted graph (A-Box). All derivations
land in the inferred graph and are tagged with the rule name + derivation
chain for full auditability.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from renzero_brain.core.exceptions import ReasoningError
from renzero_brain.reasoning.rule  import InferenceRule

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


_log = logging.getLogger(__name__)


class RuleReasoner:
    """
    Iterative fixed-point reasoner.

    Inference order is significant for provenance:

    1. Custom rules run FIRST to a fixed point. They produce triples with
       explicit derivation chains (rule name + supporting source IRIs), so
       audit queries like derivation_of() return meaningful provenance.

    2. OWL-RL runs SECOND. It deduplicates against asserted AND
       already-inferred triples, so it only contributes standard OWL
       semantics (subClassOf inheritance, type propagation, owl:sameAs,
       etc.) that custom rules did not already cover.

    Without this ordering, OWL-RL claims transitive closures of relations
    like `causes` first and tags them generically as "OWL-RL", and the
    custom CausalChainTransitivity rule has nothing left to derive.
    """

    def __init__(
        self,
        rules: list[InferenceRule],
        *,
        max_iterations: int = 20,
        run_owl_rl: bool = True,
    ) -> None:
        self._rules          = rules
        self._max_iterations = max_iterations
        self._run_owl_rl     = run_owl_rl

    def run(self, engine: "OntologyEngine") -> dict:
        stats = {
            "iterations":         0,
            "rule_triples":       {r.name: 0 for r in self._rules},
            "owl_rl_triples":     0,
            "total_new_triples":  0,
        }

        # Step 1: custom rules first to a fixed point (rich provenance wins)
        for iteration in range(self._max_iterations):
            new_this_iter = 0
            for rule in self._rules:
                triples = rule.apply(engine)
                added   = self._materialize(engine, triples)
                stats["rule_triples"][rule.name] += added
                new_this_iter += added

            stats["iterations"] = iteration + 1
            if new_this_iter == 0:
                break
        else:
            raise ReasoningError(
                f"Reasoner did not converge in {self._max_iterations} iterations -- "
                f"check for non-monotonic or non-deterministic rules"
            )

        # Step 2: OWL-RL fills in remaining standard semantics
        if self._run_owl_rl:
            stats["owl_rl_triples"] = self._run_owl_rl_closure(engine)

        stats["total_new_triples"] = (
            stats["owl_rl_triples"] + sum(stats["rule_triples"].values())
        )
        return stats

    # -- internals -------------------------------------------------

    def _run_owl_rl_closure(self, engine) -> int:
        """
        Apply standard OWL-RL semantics to (T-Box ∪ A-Box).
        Adds inferred triples to the engine's inferred graph.
        """
        try:
            import owlrl
            from rdflib import Graph
        except ImportError:
            _log.warning("owlrl not installed; skipping OWL-RL closure")
            return 0

        # Combine T-Box + A-Box + already-inferred triples for closure.
        # Including already-inferred ensures OWL-RL respects what custom
        # rules have already derived (so it does not re-derive equivalent
        # triples from scratch).
        combined = Graph()
        for t in engine.store.tbox:
            combined.add(t)
        for t in engine.store.abox:
            combined.add(t)
        for t in engine.store.inferred:
            combined.add(t)

        before = len(combined)
        owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(combined)
        after = len(combined)

        # Dedup against asserted AND already-inferred so OWL-RL only
        # contributes triples no one else has produced.
        existing = (
            set(engine.store.tbox)
            | set(engine.store.abox)
            | set(engine.store.inferred)
        )
        added = 0
        for t in combined:
            if t in existing:
                continue
            engine.store.add_inferred(
                t[0], t[1], t[2],
                rule_name="OWL-RL",
            )
            added += 1

        return added

    def _materialize(self, engine, triples) -> int:
        """Write derived triples to the inferred graph; return new count."""
        added = 0
        existing_inferred = set(engine.store.inferred.triples((None, None, None)))
        existing_asserted = set(engine.store.abox.triples((None, None, None)))

        for dt in triples:
            triple = (dt.subject, dt.predicate, dt.object)
            if triple in existing_inferred or triple in existing_asserted:
                continue
            engine.store.add_inferred(
                dt.subject, dt.predicate, dt.object,
                rule_name=dt.rule_name,
                derivation_chain=list(dt.derivation),
            )
            added += 1
        return added
