"""
Config loader.

Priority (highest -> lowest):
    1. Environment variables  (RZB_KIMI_KEY, RZB_FEEDS, ...)
    2. config.toml in cwd
    3. Built-in defaults

Usage:
    cfg = Config.load()          # from cwd/config.toml + env
    cfg = Config.load("path")    # explicit path
    cfg.llm.kimi_api_key         # str
    cfg.feeds                    # list[str]
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class LLMConfig:
    """
    Multi-model configuration. Assign different models to three roles:

      CRITICAL — SynthesisAgent, ConsensusSnapshot
                 Uses the highest-quality model. This is where judgment
                 accuracy and consensus baseline quality matter most.

      STANDARD — Layer Agents (L0-L5), ConsensusAgent
                 Balanced quality/cost. 6 calls per pipeline run.

      FAST     — QualityCritic, signal classification tasks
                 Speed-optimized. Lower stakes, more frequent calls.

    Any OpenAI-compatible endpoint is supported.
    """
    # ── Per-role model assignment ─────────────────────────────
    critical_provider:  str = "minimax"          # provider name
    critical_model:     str = "MiniMax-Text-01"  # model identifier

    standard_provider:  str = "minimax"
    standard_model:     str = "MiniMax-Text-01"

    fast_provider:      str = "kimi"
    fast_model:         str = "moonshot-v1-8k"

    # ── API keys per provider ────────────────────────────────
    minimax_api_key:    str = ""
    minimax_base_url:   str = "https://api.minimax.chat/v1"

    kimi_api_key:       str = ""
    kimi_base_url:      str = "https://api.moonshot.cn/v1"

    anthropic_api_key:  str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"

    openai_api_key:     str = ""
    openai_base_url:    str = "https://api.openai.com/v1"

    # Custom OpenAI-compatible endpoint
    custom_api_key:     str = ""
    custom_base_url:    str = ""
    custom_model:       str = ""

    timeout_sec:        float = 90.0
    max_retries:        int   = 1

    def provider_config(self, provider: str) -> dict:
        """Return (base_url, api_key) for a given provider name."""
        mapping = {
            "minimax":   (self.minimax_base_url,   self.minimax_api_key),
            "kimi":      (self.kimi_base_url,       self.kimi_api_key),
            "anthropic": (self.anthropic_base_url,  self.anthropic_api_key),
            "openai":    (self.openai_base_url,     self.openai_api_key),
            "custom":    (self.custom_base_url,     self.custom_api_key),
        }
        base, key = mapping.get(provider, ("", ""))
        return {"base_url": base, "api_key": key}

    def model_for_role(self, role: str) -> tuple[str, str, str]:
        """Return (provider, model, api_key) for a given role."""
        if role == "critical":
            cfg = self.provider_config(self.critical_provider)
            return self.critical_provider, self.critical_model, cfg["api_key"], cfg["base_url"]
        elif role == "fast":
            cfg = self.provider_config(self.fast_provider)
            return self.fast_provider, self.fast_model, cfg["api_key"], cfg["base_url"]
        else:  # standard
            cfg = self.provider_config(self.standard_provider)
            return self.standard_provider, self.standard_model, cfg["api_key"], cfg["base_url"]


@dataclass
class PipelineConfig:
    output_dir:        str   = "brain"
    db_path:           str   = "brain/renzero.db"
    registry_path:     str   = "brain/registry.json"
    min_signals:       int   = 5      # below this -> low-signal brief
    max_layer_failures:int   = 2      # more than this -> degraded mode
    parallel_layers:   bool  = True


@dataclass
class Config:
    llm:      LLMConfig      = field(default_factory=LLMConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    feeds:    list[str]      = field(default_factory=list)

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        cfg = cls()

        # 1. Try config file
        config_path = Path(path) if path else Path("config.toml")
        if config_path.exists():
            cfg._load_toml(config_path)

        # 2. Environment variables override file values
        cfg._load_env()

        return cfg

    def _load_toml(self, path: Path) -> None:
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib  # type: ignore
            except ImportError:
                # Fall back to manual parsing for simple cases
                self._load_toml_manual(path)
                return

        with open(path, "rb") as f:
            data = tomllib.load(f)
        self._apply_dict(data)

    def _load_toml_manual(self, path: Path) -> None:
        """Minimal TOML parser for simple key=value files (no arrays of tables)."""
        section = None
        with open(path) as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    section = line[1:-1].strip()
                    continue
                if "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k = k.strip(); v = v.strip().strip('"').strip("'")
                self._set_value(section, k, v)

    def _load_env(self) -> None:
        env = os.environ
        if k := env.get("RZB_MINIMAX_KEY"):
            self.llm.minimax_api_key = k
        if k := env.get("RZB_MINIMAX_MODEL"):
            self.llm.minimax_model = k
        if k := env.get("RZB_KIMI_KEY"):
            self.llm.kimi_api_key = k
        if k := env.get("RZB_KIMI_MODEL"):
            self.llm.kimi_model = k
        if k := env.get("RZB_DB_PATH"):
            self.pipeline.db_path = k
        if k := env.get("RZB_OUTPUT_DIR"):
            self.pipeline.output_dir = k
        if k := env.get("RZB_FEEDS"):
            self.feeds = [u.strip() for u in k.split(",") if u.strip()]

    def validate(self) -> list[str]:
        """Return a list of config problems. Empty = all good."""
        problems = []
        if not self.llm.minimax_api_key and not self.llm.kimi_api_key:
            problems.append(
                "No LLM API key configured.\n"
                "  Set RZB_MINIMAX_KEY=<key>  (MiniMax 2.7, primary)\n"
                "  or  RZB_KIMI_KEY=<key>     (Kimi, backup)\n"
                "  or  minimax_api_key in [llm] section of config.toml"
            )
        if not self.feeds:
            problems.append("feeds list is empty -- no signals will be ingested")
        return problems
