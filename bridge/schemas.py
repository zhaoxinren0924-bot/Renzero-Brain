"""
Pydantic schemas for Agent outputs.

Why a schema layer?
    LLM output is unstructured text. Before we can map it to ontology
    assertions, we need to:
        1. Parse the JSON
        2. Verify required fields are present
        3. Coerce types (e.g., "0.85" string -> 0.85 float)
        4. Validate enum values
        5. Bound numeric ranges

    Doing all this implicitly inside Asserter would mean every failure
    mode looks like the same exception. Schemas separate "the LLM
    produced malformed output" from "the assertion violates ontology
    constraints" -- two very different bugs requiring different fixes.

    Pydantic v2 is the standard tool for this in the Python ecosystem.

Each Agent in the OOP refactor has a corresponding schema here. When we
add a new Agent type, the discipline is: schema first, then mapper, then
register in the adapter.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ====================================================================
# Common enums (must match the ontology TrendState concepts exactly)
# ====================================================================

class TrendDirection(str, Enum):
    ACCELERATING = "ACCELERATING"
    STABLE       = "STABLE"
    DECELERATING = "DECELERATING"
    REVERSING    = "REVERSING"


class SignalKind(str, Enum):
    MARKET    = "market"
    POLICY    = "policy"
    TECHNICAL = "technical"


class LayerID(str, Enum):
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"


class UrgencyLevel(str, Enum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


# ====================================================================
# Strict base
# ====================================================================

class _StrictBase(BaseModel):
    """All schemas reject extra fields and freeze after construction."""
    model_config = ConfigDict(
        extra="forbid",         # unknown fields -> ValidationError
        frozen=True,            # immutable after construction
        str_strip_whitespace=True,
    )


# ====================================================================
# 1. IngestAgent / Scout output
# ====================================================================

class SignalSchema(_StrictBase):
    """
    A single signal as ingested from a Scout.
    Maps to: asserter.signal(...)
    """
    signal_id:    str = Field(min_length=1, max_length=128)
    kind:         SignalKind
    content:      str = Field(min_length=1, max_length=8192)
    reliability:  float = Field(ge=0.0, le=1.0)
    timestamp:    Optional[datetime] = None

    # Entity references by canonical name. The adapter resolves these to IRIs.
    mentions:     tuple[str, ...] = Field(default_factory=tuple)
    affects:      tuple[str, ...] = Field(default_factory=tuple)


# ====================================================================
# 2. LayerAgent output (L0..L5)
# ====================================================================

class LayerAnalysisSchema(_StrictBase):
    """
    Output from L0EnergyAgent / L1ElectricAgent / ... / L5MacroAgent.
    Maps to:
      - asserter.layer_state(layer_id=..., state=...)
      - data property assertions (delta_7d, etc) on the layer archetype
    """
    layer_id:            LayerID
    trend_direction:     TrendDirection
    trend_confidence:    float = Field(ge=0.0, le=1.0)
    constraint_pressure: float = Field(ge=0.0, le=1.0)
    delta_7d:            float = 0.0
    delta_30d:           float = 0.0
    delta_90d:           float = 0.0
    summary:             str = Field(min_length=1, max_length=2000)

    # Entities the layer agent detected as relevant to this layer
    key_entities:        tuple[str, ...] = Field(default_factory=tuple)

    # Outbound cascade hints: which downstream layers might feel the impact
    cascade_outbound:    tuple[LayerID, ...] = Field(default_factory=tuple)

    # Causal links the agent observed in this layer's signals
    # Format: ("source_canonical_name", "target_canonical_name", confidence)
    causal_links:        tuple[tuple[str, str, float], ...] = Field(default_factory=tuple)

    # Set by LayerCritic if quality check failed (still may be partially useful)
    degraded:            bool = False


# ====================================================================
# 3. ConsensusAgent output (intermediate, not directly asserted)
# ====================================================================

class ConsensusSchema(_StrictBase):
    """
    Output from ConsensusAgent. Not asserted directly; consumed by
    SynthesisAgent. Stored for audit only.
    """
    stage:               Literal["partial_l0l2", "partial_l3l5", "merge"]
    summary:             str = Field(min_length=1, max_length=4000)
    consensus_strength:  float = Field(ge=0.0, le=1.0)
    contributing_layers: tuple[LayerID, ...]


# ====================================================================
# 4. SynthesisAgent output -> Judgment
# ====================================================================

class AlphaBandSchema(_StrictBase):
    low:  float = Field(ge=-1.0, le=1.0)
    mid:  float = Field(ge=-1.0, le=1.0)
    high: float = Field(ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def check_ordered(self) -> "AlphaBandSchema":
        if not (self.low <= self.mid <= self.high):
            raise ValueError(
                f"Alpha band must be ordered: low <= mid <= high, "
                f"got {self.low} / {self.mid} / {self.high}"
            )
        return self


class JudgmentSchema(_StrictBase):
    """
    Output from SynthesisAgent. Maps to: asserter.judgment(...)

    Includes the v3.0 PRD invariants enforced at the schema layer
    (a second line of defense; the Asserter enforces them again).
    """
    statement:            str = Field(min_length=10, max_length=4000)
    alpha_band:           AlphaBandSchema
    disagreement:         float = Field(ge=0.0, le=1.0)
    aggregate_entailment: float = Field(ge=0.0, le=1.0)

    # Required: at least one supporting signal_id
    evidence_signal_ids:  tuple[str, ...] = Field(min_length=1)

    identifier:           Optional[str] = None

    @model_validator(mode="after")
    def check_judgment_invariants(self) -> "JudgmentSchema":
        # If disagreement is high, this should NOT be emitted as a Judgment
        # (the Synthesis Agent should have produced a Warning instead).
        if self.disagreement > 0.30:
            raise ValueError(
                f"disagreement={self.disagreement} > 0.30 -- "
                f"SynthesisAgent must emit a Warning, not a Judgment"
            )
        if self.aggregate_entailment < 0.70:
            raise ValueError(
                f"aggregate_entailment={self.aggregate_entailment} < 0.70 -- "
                f"judgment fails evidence threshold and must not publish"
            )
        return self


# ====================================================================
# 5. WarningSynth output
# ====================================================================

class WarningSchema(_StrictBase):
    """Output from WarningSynth Cognition module. Maps to: asserter.warning(...)"""
    statement:            str = Field(min_length=10, max_length=2000)
    urgency:              UrgencyLevel
    confidence:           float = Field(ge=0.0, le=1.0, default=0.7)
    evidence_signal_ids:  tuple[str, ...] = Field(min_length=1)
    affected_layer:       Optional[LayerID] = None
    cascade_source_layer: Optional[LayerID] = None
    identifier:           Optional[str] = None


# ====================================================================
# 6. EvidenceEntailmentAgent output
# ====================================================================

class EntailmentLabel(str, Enum):
    SUPPORTS    = "SUPPORTS"
    NEUTRAL     = "NEUTRAL"
    CONTRADICTS = "CONTRADICTS"


class EntailmentRecordSchema(_StrictBase):
    """One evidence record from EvidenceEntailmentAgent."""
    signal_id:        str
    label:            EntailmentLabel
    score:            float = Field(ge=0.0, le=1.0)
    confidence:       float = Field(ge=0.0, le=1.0)
    rejection_reason: Optional[str] = Field(default=None, max_length=1000)


class EntailmentReportSchema(_StrictBase):
    """Aggregated entailment report for one judgment draft."""
    judgment_draft_id: str
    records:           tuple[EntailmentRecordSchema, ...] = Field(min_length=1)
    aggregate_score:   float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_aggregate_consistency(self) -> "EntailmentReportSchema":
        # If any CONTRADICTS, aggregate must be 0 (single-veto rule from PRD)
        if any(r.label == EntailmentLabel.CONTRADICTS for r in self.records):
            if self.aggregate_score != 0.0:
                raise ValueError(
                    "Entailment contains CONTRADICTS -- "
                    "aggregate_score must be 0.0 (single-veto rule)"
                )
        return self


# ====================================================================
# 7. RouterAgent output (for completeness; minimal schema)
# ====================================================================

class RouterOutputSchema(_StrictBase):
    """RouterAgent output: per-signal layer tags + cascade relevance."""
    signal_id:         str
    layer_tags:        tuple[LayerID, ...] = Field(min_length=1)
    cascade_relevance: float = Field(ge=0.0, le=1.0)
