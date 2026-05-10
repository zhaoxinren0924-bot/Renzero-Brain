"""
Entity Registry -- the strict whitelist for resolving Agent-mentioned
entity names to ontology IRIs.

Why strict?
    LLM Agents will mention entities by free-form name: "TSMC",
    "Taiwan Semiconductor", "tsm", "the foundry". If we let the
    adapter auto-create individuals on first sight, the graph fills
    with duplicates and the ontology becomes useless.

Discipline:
    - At app startup, register every known entity with one or more
      canonical aliases.
    - When an Agent mentions "TSMC", look it up. If found, use the
      registered IRI. If not found, the mention goes to the
      candidate queue (UnknownEntityLog) for human review.
    - No auto-creation. Ever. This is the single most important
      rule for a long-lived knowledge graph.

The candidate queue is what makes this practical: humans review
batches of unknown mentions weekly and either (a) add an alias to
an existing entity, (b) create a new entity, or (c) mark as noise.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from rdflib import URIRef


class UnknownEntityError(Exception):
    """Raised when strict mode is enabled and an unknown name is referenced."""


class EntityRegistry:
    """
    Canonical name -> IRI lookup with alias support.

    Aliases are case-insensitive and whitespace-normalized. Lookup is
    O(1) via a dict; suitable for the tens of thousands of references
    a daily pipeline produces.
    """

    def __init__(self, *, strict: bool = True) -> None:
        # canonical_key -> IRI
        self._iri_by_key: dict[str, URIRef] = {}
        # IRI -> set of registered keys (for diagnostics)
        self._keys_by_iri: dict[URIRef, set[str]] = defaultdict(set)
        self._lock = threading.RLock()
        self._strict = strict

        # Unknown-entity log: key -> count, last_seen, contexts
        self._unknown: dict[str, dict] = {}

    # ----------------------------------------------------------------
    # Registration
    # ----------------------------------------------------------------

    @staticmethod
    def _normalize(name: str) -> str:
        """Case-insensitive, whitespace-normalized lookup key."""
        return " ".join(name.lower().split())

    def register(self, iri: URIRef, *aliases: str) -> None:
        """Register one or more aliases pointing to the same IRI."""
        if not aliases:
            raise ValueError("register() requires at least one alias")
        with self._lock:
            for alias in aliases:
                key = self._normalize(alias)
                if not key:
                    raise ValueError(f"Empty alias after normalization: {alias!r}")
                existing = self._iri_by_key.get(key)
                if existing is not None and existing != iri:
                    raise ValueError(
                        f"Alias collision: {alias!r} (key={key!r}) already maps "
                        f"to {existing}, cannot remap to {iri}"
                    )
                self._iri_by_key[key] = iri
                self._keys_by_iri[iri].add(key)

    # ----------------------------------------------------------------
    # Lookup
    # ----------------------------------------------------------------

    def resolve(
        self, name: str, *, context: Optional[str] = None,
    ) -> Optional[URIRef]:
        """
        Look up an alias. Returns the IRI if known, None if unknown.
        Records unknown lookups for the candidate queue.
        """
        key = self._normalize(name)
        with self._lock:
            iri = self._iri_by_key.get(key)
            if iri is None:
                self._record_unknown(name, key, context)
            return iri

    def resolve_strict(self, name: str, *, context: Optional[str] = None) -> URIRef:
        """Like resolve() but raises UnknownEntityError if not found."""
        iri = self.resolve(name, context=context)
        if iri is None:
            raise UnknownEntityError(
                f"Unknown entity reference: {name!r}. "
                f"Add it via registry.register(IRI, {name!r}) or review the candidate queue."
            )
        return iri

    def resolve_many(
        self,
        names: Iterable[str],
        *,
        context: Optional[str] = None,
        skip_unknown: Optional[bool] = None,
    ) -> list[URIRef]:
        """
        Resolve a batch of names.

        skip_unknown:
            None (default) -> follow the registry's strict setting
            True           -> silently drop unknown names (record to queue)
            False          -> raise UnknownEntityError on the first unknown
        """
        strict = (not skip_unknown) if skip_unknown is not None else self._strict
        out: list[URIRef] = []
        for n in names:
            iri = self.resolve(n, context=context)
            if iri is not None:
                out.append(iri)
            elif strict:
                raise UnknownEntityError(f"Unknown entity reference: {n!r}")
        return out

    # ----------------------------------------------------------------
    # Candidate queue
    # ----------------------------------------------------------------

    def _record_unknown(
        self, original: str, key: str, context: Optional[str],
    ) -> None:
        record = self._unknown.setdefault(key, {
            "original_name": original,
            "key":           key,
            "count":         0,
            "first_seen":    datetime.now(timezone.utc).isoformat(),
            "last_seen":     "",
            "contexts":      [],
        })
        record["count"] += 1
        record["last_seen"] = datetime.now(timezone.utc).isoformat()
        if context and context not in record["contexts"][-5:]:
            # keep last 5 distinct contexts to avoid unbounded growth
            record["contexts"].append(context)
            if len(record["contexts"]) > 20:
                record["contexts"] = record["contexts"][-20:]

    def candidate_queue(self, *, min_count: int = 1) -> list[dict]:
        """
        Return unknown-entity records sorted by frequency (most-mentioned first).
        Use this to drive the human-review UI for adding aliases.
        """
        with self._lock:
            items = [r for r in self._unknown.values() if r["count"] >= min_count]
        return sorted(items, key=lambda r: r["count"], reverse=True)

    def clear_candidate(self, key: str) -> None:
        """Remove a candidate after it has been reviewed."""
        with self._lock:
            self._unknown.pop(self._normalize(key), None)

    # ----------------------------------------------------------------
    # Persistence
    # ----------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist aliases + candidate queue to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "aliases": [
                    {"iri": str(iri), "key": key}
                    for key, iri in sorted(self._iri_by_key.items())
                ],
                "candidates": list(self._unknown.values()),
            }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        with self._lock:
            self._iri_by_key.clear()
            self._keys_by_iri.clear()
            for entry in payload.get("aliases", []):
                iri = URIRef(entry["iri"])
                self._iri_by_key[entry["key"]] = iri
                self._keys_by_iri[iri].add(entry["key"])
            self._unknown = {r["key"]: r for r in payload.get("candidates", [])}

    # ----------------------------------------------------------------
    # Introspection
    # ----------------------------------------------------------------

    def stats(self) -> dict:
        with self._lock:
            return {
                "registered_iris":    len(self._keys_by_iri),
                "registered_aliases": len(self._iri_by_key),
                "candidate_count":    len(self._unknown),
                "candidate_total_mentions": sum(r["count"] for r in self._unknown.values()),
            }
