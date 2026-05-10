"""
YAML Domain Loader — load a DomainConfig from a YAML file.

Replaces the need to write Python code for new domains.
A domain expert writes (or the conversational builder generates)
a domain.yaml file, and this loader produces a DomainConfig.

Usage:
    from renzero_brain.domain.yaml_loader import load_yaml_domain
    from renzero_brain.domain.base import load_domain

    config = load_yaml_domain("my_domain.yaml")
    engine, registry = load_domain(config)

YAML Schema:
    id:           str           -- domain identifier
    name:         str           -- human-readable name
    description:  str           -- one paragraph description

    layers:
      - id:          str
        label:       str
        description: str
        color:       str        -- hex color, default "#1B3A6B"
        keywords:    [str, ...]

    entities:
      - kind:        str        -- e.g. "company", "material", "regulation"
        id:          str        -- e.g. "tsmc", "lithium"
        name:        str        -- canonical display name
        aliases:     [str, ...] -- optional additional names
        layer:       str        -- layer_id
        description: str        -- optional

    causal_edges:
      - source_kind:   str
        source_id:     str
        target_kind:   str
        target_id:     str
        confidence:    float    -- 0.0-1.0
        mechanism:     str      -- WHY A causes B
        lag_min_days:  int      -- default 0
        lag_max_days:  int      -- default 30
        conditions:    [str]    -- optional
        invalidation:  [str]    -- optional

    signal_sources:
      - url:         str
        name:        str
        reliability: float
        tier:        int        -- 1=specialist, 2=general, 3=financial
        layers:      [str]      -- layer IDs
        gap_types:   [str]      -- MECHANISM, INVALIDATION, CAUSE, etc.
        description: str        -- optional

    prediction_templates:       -- optional
      - source_key:    str
        target_key:    str
        node_type:     str      -- CAPACITY, PRICING, QUALIFICATION, etc.
        horizon_days:  int
        statement_tpl: str      -- use {source}, {target}, {date}
        metric_tpl:    str
        source:        str
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from renzero_brain.domain.base import (
    DomainConfig, LayerSpec, EntitySpec, CausalEdgeSpec,
    SignalSourceSpec, PredictionTemplateSpec,
)

_log = logging.getLogger(__name__)


class YAMLDomain(DomainConfig):
    """A DomainConfig backed by a YAML configuration dict."""

    def __init__(self, data: dict) -> None:
        self._data = data
        self._validate()

    def _validate(self) -> None:
        required = ("id", "name", "description", "layers", "entities", "causal_edges")
        missing  = [k for k in required if k not in self._data]
        if missing:
            raise ValueError(f"Domain YAML missing required keys: {missing}")
        if not self._data["layers"]:
            raise ValueError("Domain must have at least one layer")
        if not self._data["entities"]:
            raise ValueError("Domain must have at least one entity")
        if not self._data["causal_edges"]:
            raise ValueError("Domain must have at least one causal edge")

    @property
    def domain_id(self) -> str:
        return self._data["id"]

    @property
    def domain_name(self) -> str:
        return self._data["name"]

    @property
    def domain_description(self) -> str:
        return self._data["description"]

    def layers(self) -> list[LayerSpec]:
        return [
            LayerSpec(
                layer_id=   l["id"],
                label=      l["label"],
                description=l.get("description", ""),
                color=      l.get("color", "#1B3A6B"),
                keywords=   l.get("keywords", []),
            )
            for l in self._data["layers"]
        ]

    def entities(self) -> list[EntitySpec]:
        return [
            EntitySpec(
                kind=       e["kind"],
                identifier= e["id"],
                canonical=  e["name"],
                aliases=    e.get("aliases", []),
                layer_id=   e.get("layer", self._data["layers"][0]["id"]),
                description=e.get("description", ""),
            )
            for e in self._data["entities"]
        ]

    def causal_edges(self) -> list[CausalEdgeSpec]:
        return [
            CausalEdgeSpec(
                source_kind= e["source_kind"],
                source_id=   e["source_id"],
                target_kind= e["target_kind"],
                target_id=   e["target_id"],
                confidence=  float(e.get("confidence", 0.70)),
                mechanism=   e.get("mechanism", ""),
                lag_min_days=int(e.get("lag_min_days", 0)),
                lag_max_days=int(e.get("lag_max_days", 30)),
                conditions=  e.get("conditions", []),
                invalidation=e.get("invalidation", []),
            )
            for e in self._data["causal_edges"]
        ]

    def signal_sources(self) -> list[SignalSourceSpec]:
        return [
            SignalSourceSpec(
                url=        s["url"],
                name=       s["name"],
                reliability=float(s.get("reliability", 0.70)),
                tier=       int(s.get("tier", 2)),
                layers=     s.get("layers", []),
                gap_types=  s.get("gap_types", ["INDEPENDENT_EFFECT"]),
                description=s.get("description", ""),
            )
            for s in self._data.get("signal_sources", [])
        ]

    def prediction_templates(self) -> list[PredictionTemplateSpec]:
        return [
            PredictionTemplateSpec(
                source_key=   t["source_key"],
                target_key=   t["target_key"],
                node_type=    t.get("node_type", "CONSTRAINT_HOLD"),
                horizon_days= int(t.get("horizon_days", 30)),
                statement_tpl=t["statement_tpl"],
                metric_tpl=   t["metric_tpl"],
                source=       t.get("source", ""),
            )
            for t in self._data.get("prediction_templates", [])
        ]

    def to_yaml(self) -> str:
        """Serialize back to YAML string."""
        try:
            import yaml
            return yaml.dump(self._data, allow_unicode=True, sort_keys=False, width=100)
        except ImportError:
            import json
            return json.dumps(self._data, ensure_ascii=False, indent=2)

    def to_dict(self) -> dict:
        return self._data


def load_yaml_domain(path: str | Path) -> YAMLDomain:
    """Load a domain from a YAML file."""
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except ImportError:
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

    _log.info("Loaded domain '%s' from %s", data.get("name", "?"), path)
    return YAMLDomain(data)


def load_yaml_string(yaml_text: str) -> YAMLDomain:
    """Load a domain from a YAML string (e.g., from conversational builder)."""
    try:
        import yaml
        data = yaml.safe_load(yaml_text)
    except ImportError:
        import json
        data = json.loads(yaml_text)
    return YAMLDomain(data)


def domain_to_yaml_template() -> str:
    """Return an empty domain YAML template with comments."""
    return """\
# Renzero Brain — Domain Configuration
# Fill in this template to create a new domain.
# Then load with: load_yaml_domain("your_domain.yaml")

id: "your_domain_id"              # e.g. "energy_transition"
name: "Your Domain Name"
description: |
  One paragraph description of what this domain covers
  and what kinds of non-consensus signals you want to track.

# How is your domain stratified? List layers from physical/upstream to macro/downstream.
layers:
  - id: L0
    label: "Physical Layer"
    description: "Raw materials, physical infrastructure"
    color: "#1B3A6B"
    keywords: [material, physical, resource]
  - id: L1
    label: "Production Layer"
    description: "Manufacturing, processing"
    color: "#0E6B8C"
    keywords: [production, manufacturing, output]
  - id: L2
    label: "Market Layer"
    description: "Buyers, sellers, pricing"
    color: "#1A7A4A"
    keywords: [market, price, supply, demand]
  - id: L3
    label: "Regulatory Layer"
    description: "Policy, regulation, geopolitics"
    color: "#B22020"
    keywords: [regulation, policy, law, sanction]

# Key entities: companies, materials, regulations, countries, etc.
entities:
  - kind: material         # or: company, regulation, country, drug, commodity...
    id: lithium            # unique slug, no spaces
    name: Lithium
    aliases: [lithium carbonate, LiCO3]
    layer: L0
    description: "Key battery material"
  - kind: company
    id: catl
    name: CATL
    aliases: [contemporary amperex, 宁德时代]
    layer: L1
    description: "World's largest EV battery manufacturer"

# Causal relationships: what causes what, how, and when
causal_edges:
  - source_kind: material
    source_id: lithium
    target_kind: company
    target_id: catl
    confidence: 0.70        # 0.0-1.0, will be calibrated by verifications
    mechanism: |
      Lithium is the primary cathode material for CATL's LFP and NCM batteries.
      Lithium price spikes directly increase CATL's input costs.
    lag_min_days: 30
    lag_max_days: 90
    conditions:
      - "No significant lithium recycling or substitution at scale"
    invalidation:
      - "Sodium-ion batteries reach cost parity with lithium at scale"

# Signal sources: where to find information about this domain
signal_sources:
  - url: "https://www.mining.com/feed/"
    name: Mining.com
    reliability: 0.75
    tier: 1               # 1=specialist, 2=general, 3=financial
    layers: [L0]
    gap_types: [CAUSE, MECHANISM]
    description: "Primary source for lithium/cobalt supply news"
  - url: "https://feeds.reuters.com/reuters/businessNews"
    name: Reuters Business
    reliability: 0.75
    tier: 2
    layers: [L2, L3]
    gap_types: [INDEPENDENT_EFFECT]

# Prediction templates for active learning (optional but recommended)
prediction_templates:
  - source_key: lithium
    target_key: catl
    node_type: PRICING          # CAPACITY, PRICING, QUALIFICATION, TIMELINE, REGULATORY
    horizon_days: 30
    statement_tpl: >
      Lithium carbonate spot prices will remain above $X/ton through {date},
      sustaining cost pressure on CATL battery production.
    metric_tpl: "LME or Fastmarkets lithium carbonate spot price index"
    source: "LME, Fastmarkets, Shanghai Metal Market"
"""
