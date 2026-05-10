"""
AgentOutputAdapter -- the top-level entry point for the Agent -> Asserter pipeline.

Four stages per conversion:
    PARSE    raw LLM text -> JSON dict (or already-dict from tests)
    SCHEMA   JSON dict    -> typed Pydantic model
    RESOLVE  model        -> entity IRIs resolved (UnknownEntityError = hard stop)
    ASSERT   model        -> ontology triples via Asserter + Mapper

Every stage is timed and logged to FailureLog so we can query
per-Agent failure rates from the health dashboard.

Usage:
    adapter = AgentOutputAdapter.build(engine, registry, failure_log)

    result = adapter.ingest_signal(raw_llm_output, agent_name="IngestAgent")
    result = adapter.layer_analysis(raw_llm_output, agent_name="L0EnergyAgent")
    result = adapter.judgment(raw_llm_output, agent_name="SynthesisAgent")
    result = adapter.warning(raw_llm_output, agent_name="WarningSynth")
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from renzero_brain.bridge.asserter        import Asserter
from renzero_brain.bridge.entity_registry import EntityRegistry, UnknownEntityError
from renzero_brain.bridge.failure_log     import ConversionStage, FailureLog
from renzero_brain.bridge.mappers         import (
    EntailmentReportMapper,
    JudgmentMapper,
    LayerAnalysisMapper,
    MapperResult,
    SignalMapper,
    WarningMapper,
)
from renzero_brain.bridge.schemas         import (
    EntailmentReportSchema,
    JudgmentSchema,
    LayerAnalysisSchema,
    SignalSchema,
    WarningSchema,
)
from renzero_brain.core.engine            import OntologyEngine
from renzero_brain.core.exceptions        import OntologyError, ValidationError as OntologyValidationError


# ====================================================================
# Exceptions specific to this pipeline
# ====================================================================

class ParseError(Exception):
    """LLM output could not be parsed as JSON."""

class SchemaError(Exception):
    """Parsed JSON does not conform to the expected Pydantic schema."""
    def __init__(self, message: str, pydantic_error: Optional[ValidationError] = None):
        super().__init__(message)
        self.pydantic_error = pydantic_error

class ResolveError(Exception):
    """Entity name could not be resolved to a known IRI."""

class AssertError(Exception):
    """Ontology constraint prevented the assertion."""


# ====================================================================
# Conversion result
# ====================================================================

class ConversionResult:
    """
    Outcome of one adapter call. Always returned (never raises), so
    callers can decide how to handle failures without try/except everywhere.
    """
    __slots__ = ("success", "stage_failed", "error", "mapper_result", "agent_name")

    def __init__(
        self,
        *,
        success: bool,
        agent_name: str,
        mapper_result: Optional[MapperResult] = None,
        stage_failed: Optional[ConversionStage] = None,
        error: Optional[Exception] = None,
    ) -> None:
        self.success       = success
        self.agent_name    = agent_name
        self.mapper_result = mapper_result
        self.stage_failed  = stage_failed
        self.error         = error

    def unwrap(self) -> MapperResult:
        """Return the MapperResult or raise the conversion error."""
        if not self.success:
            raise self.error or RuntimeError("Conversion failed")
        return self.mapper_result  # type: ignore[return-value]

    def __repr__(self) -> str:
        if self.success:
            return (
                f"ConversionResult(success=True, "
                f"agent={self.agent_name!r}, "
                f"iri={self.mapper_result.primary_iri})"
            )
        return (
            f"ConversionResult(success=False, "
            f"agent={self.agent_name!r}, "
            f"stage={self.stage_failed}, "
            f"error={self.error!r})"
        )


# ====================================================================
# Main adapter
# ====================================================================

class AgentOutputAdapter:
    """
    Bridges Agent LLM output -> validated ontology assertions.

    Build with build() classmethod; inject into your AppContainer.
    """

    def __init__(
        self,
        asserter: Asserter,
        registry: EntityRegistry,
        failure_log: FailureLog,
    ) -> None:
        self._asserter    = asserter
        self._registry    = registry
        self._log         = failure_log
        self._sig_mapper  = SignalMapper(asserter, registry)
        self._layer_mapper = LayerAnalysisMapper(asserter, registry)
        self._judg_mapper = JudgmentMapper(asserter, registry)
        self._warn_mapper = WarningMapper(asserter, registry)
        self._ent_mapper  = EntailmentReportMapper(asserter, registry)

    @classmethod
    def build(
        cls,
        engine: OntologyEngine,
        registry: EntityRegistry,
        failure_log: FailureLog,
    ) -> "AgentOutputAdapter":
        """Convenience factory: wires up an Asserter from an engine."""
        asserter = Asserter(engine)
        return cls(asserter, registry, failure_log)

    # ----------------------------------------------------------------
    # Public per-Agent methods
    # ----------------------------------------------------------------

    def ingest_signal(
        self, raw: str | dict, *, agent_name: str = "IngestAgent",
    ) -> ConversionResult:
        """Convert IngestAgent / Scout output into a Signal individual."""
        return self._run(
            raw=raw,
            agent_name=agent_name,
            schema_cls=SignalSchema,
            mapper_fn=lambda model: self._sig_mapper.map(
                model, asserted_by=agent_name,
            ),
        )

    def layer_analysis(
        self, raw: str | dict, *, agent_name: str,
    ) -> ConversionResult:
        """Convert a LayerAgent output into layer state + causal link assertions."""
        return self._run(
            raw=raw,
            agent_name=agent_name,
            schema_cls=LayerAnalysisSchema,
            mapper_fn=lambda model: self._layer_mapper.map(
                model, asserted_by=agent_name,
            ),
        )

    def judgment(
        self, raw: str | dict, *, agent_name: str = "SynthesisAgent",
    ) -> ConversionResult:
        """Convert SynthesisAgent output into a Judgment individual."""
        return self._run(
            raw=raw,
            agent_name=agent_name,
            schema_cls=JudgmentSchema,
            mapper_fn=lambda model: self._judg_mapper.map(
                model, asserted_by=agent_name,
            ),
        )

    def warning(
        self, raw: str | dict, *, agent_name: str = "WarningSynth",
    ) -> ConversionResult:
        """Convert WarningSynth output into a Warning individual."""
        return self._run(
            raw=raw,
            agent_name=agent_name,
            schema_cls=WarningSchema,
            mapper_fn=lambda model: self._warn_mapper.map(
                model, asserted_by=agent_name,
            ),
        )

    def entailment_report(
        self, raw: str | dict, *, agent_name: str = "EvidenceEntailmentAgent",
    ) -> ConversionResult:
        """Process an entailment report from EvidenceEntailmentAgent."""
        return self._run(
            raw=raw,
            agent_name=agent_name,
            schema_cls=EntailmentReportSchema,
            mapper_fn=lambda model: self._ent_mapper.map(
                model, asserted_by=agent_name,
            ),
        )

    # ----------------------------------------------------------------
    # Health diagnostics
    # ----------------------------------------------------------------

    def health(self, lookback_hours: int = 24) -> dict:
        """
        Return per-Agent failure rates for the last N hours.
        Feeds the Provenance Browser's health panel.
        """
        return {
            "lookback_hours":    lookback_hours,
            "agent_health":      self._log.agent_health_report(lookback_hours),
            "registry_stats":    self._registry.stats(),
            "candidate_queue":   self._registry.candidate_queue(min_count=2),
        }

    # ----------------------------------------------------------------
    # Core pipeline
    # ----------------------------------------------------------------

    def _run(
        self,
        raw: str | dict,
        agent_name: str,
        schema_cls: type[BaseModel],
        mapper_fn: Callable[[Any], MapperResult],
    ) -> ConversionResult:
        """
        Execute parse -> schema -> assert, logging every stage.
        Never raises; failures are returned as ConversionResult.success=False.
        """

        # Stage 1: PARSE
        t0 = time.monotonic()
        try:
            data = self._parse(raw)
        except ParseError as exc:
            ms = (time.monotonic() - t0) * 1000
            self._log.record_failure(
                agent_name, ConversionStage.PARSE,
                type(exc).__name__, str(exc), ms,
            )
            return ConversionResult(
                success=False, agent_name=agent_name,
                stage_failed=ConversionStage.PARSE, error=exc,
            )
        self._log.record_success(agent_name, ConversionStage.PARSE,
                                 (time.monotonic() - t0) * 1000)

        # Stage 2: SCHEMA
        t1 = time.monotonic()
        try:
            model = self._validate_schema(data, schema_cls)
        except (SchemaError, ValidationError) as exc:
            ms = (time.monotonic() - t1) * 1000
            self._log.record_failure(
                agent_name, ConversionStage.SCHEMA,
                type(exc).__name__, str(exc)[:500], ms,
            )
            return ConversionResult(
                success=False, agent_name=agent_name,
                stage_failed=ConversionStage.SCHEMA, error=exc,
            )
        self._log.record_success(agent_name, ConversionStage.SCHEMA,
                                 (time.monotonic() - t1) * 1000)

        # Stages 3+4: RESOLVE inside mapper + ASSERT
        t2 = time.monotonic()
        try:
            result = mapper_fn(model)
        except UnknownEntityError as exc:
            ms = (time.monotonic() - t2) * 1000
            self._log.record_failure(
                agent_name, ConversionStage.RESOLVE,
                "UnknownEntityError", str(exc), ms,
            )
            return ConversionResult(
                success=False, agent_name=agent_name,
                stage_failed=ConversionStage.RESOLVE, error=ResolveError(str(exc)),
            )
        except (OntologyError, OntologyValidationError) as exc:
            ms = (time.monotonic() - t2) * 1000
            self._log.record_failure(
                agent_name, ConversionStage.ASSERT,
                type(exc).__name__, str(exc), ms,
            )
            return ConversionResult(
                success=False, agent_name=agent_name,
                stage_failed=ConversionStage.ASSERT, error=AssertError(str(exc)),
            )
        self._log.record_success(agent_name, ConversionStage.ASSERT,
                                 (time.monotonic() - t2) * 1000)

        return ConversionResult(
            success=True, agent_name=agent_name, mapper_result=result,
        )

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------

    @staticmethod
    def _parse(raw: str | dict) -> dict:
        if isinstance(raw, dict):
            return raw
        text = raw.strip()
        # Strip markdown code fences LLMs often wrap JSON in
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(
                l for l in lines
                if not l.strip().startswith("```")
            ).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParseError(f"JSON parse failed: {exc}") from exc

    @staticmethod
    def _validate_schema(data: dict, schema_cls: type[BaseModel]) -> BaseModel:
        try:
            return schema_cls.model_validate(data)
        except ValidationError as exc:
            # Summarise the first 3 errors for the log
            errors = exc.errors()[:3]
            summary = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                for e in errors
            )
            raise SchemaError(
                f"{schema_cls.__name__} validation failed: {summary}",
                pydantic_error=exc,
            ) from exc
