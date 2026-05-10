"""
AppContainer -- the composition root.

This is the only place that knows which concrete class goes where.
Everything else depends on interfaces / passed-in objects.

Usage:
    cfg       = Config.load()
    container = AppContainer(cfg)
    runner    = DailyRunner(container)
    result    = await runner.run()
"""

from __future__ import annotations

import logging

from renzero_brain                          import bootstrap
from renzero_brain.bridge.adapter           import AgentOutputAdapter
from renzero_brain.bridge.asserter          import Asserter
from renzero_brain.bridge.entity_registry   import EntityRegistry
from renzero_brain.bridge.failure_log       import FailureLog
from renzero_brain.domain.seed              import seed
from renzero_brain.persistence.sqlite_store import SqliteStore
from renzero_brain.run.agents               import (
    ConsensusAgent,
    LayerAgent,
    QualityCritic,
    SynthesisAgent,
)
from renzero_brain.run.config               import Config
from renzero_brain.run.llm                  import LLMCaller

_log = logging.getLogger(__name__)


class AppContainer:
    """
    Builds and holds all runtime components.
    Call once at startup; pass to DailyRunner.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

        # Validate config
        problems = cfg.validate()
        for p in problems:
            _log.warning("Config problem: %s", p)

        # LLM
        self.llm = LLMCaller(cfg.llm)

        # Ontology engine + entity registry
        _log.info("Bootstrapping ontology engine...")
        self.registry = EntityRegistry(strict=False)
        self.engine   = bootstrap(registry=self.registry)
        _log.info("Ontology seeded: %d aliases registered", self.registry.stats()["registered_aliases"])

        # Try to restore persisted A-Box from previous runs
        self.db = SqliteStore(cfg.pipeline.db_path)
        self._try_restore()

        # Adapter layer
        self.failure_log = FailureLog(cfg.pipeline.db_path)
        self.adapter     = AgentOutputAdapter.build(
            engine=self.engine,
            registry=self.registry,
            failure_log=self.failure_log,
        )

        # Scouts -- use FeedSpec list when available, fall back to plain URLs
        from renzero_brain.run.feeds import ALL_FEEDS, FeedSpec, urls_for_config
        if cfg.feeds:
            # User provided explicit URLs in config -- wrap as plain FeedSpecs
            url_set  = set(cfg.feeds)
            feed_list: list[FeedSpec] = [
                f for f in ALL_FEEDS if f.url in url_set
            ]
            # Add any URLs not found in our curated list
            known_urls = {f.url for f in feed_list}
            for url in cfg.feeds:
                if url not in known_urls:
                    feed_list.append(FeedSpec(
                        url=url, name=url.split("/")[2],
                        layers=("L2",), reliability=0.55,
                    ))
        else:
            # No config -- use the full curated starter pack
            from renzero_brain.run.feeds import STARTER_FEEDS
            feed_list = STARTER_FEEDS
            _log.info(
                "No feeds in config. Using %d curated starter feeds.",
                len(feed_list),
            )

        from renzero_brain.run.scouts import RssScout
        self.scout = RssScout(feed_list, timeout_sec=20.0)

        # Agents
        self.layer_agents = {
            lid: LayerAgent(self.llm, lid)
            for lid in ["L0", "L1", "L2", "L3", "L4", "L5"]
        }
        self.consensus_agent  = ConsensusAgent(self.llm)
        self.synthesis_agent  = SynthesisAgent(self.llm)
        self.critic           = QualityCritic(self.llm)

    def _try_restore(self) -> None:
        """Load persisted A-Box from SQLite (previous runs' asserted facts)."""
        try:
            counts = self.db.load_engine(self.engine)
            if counts.get("abox", 0) > 0:
                _log.info(
                    "Restored %d abox triples from previous runs",
                    counts["abox"],
                )
        except Exception:
            _log.info("No previous state to restore (fresh start)")

    def persist(self) -> None:
        """Persist current engine state to SQLite."""
        counts = self.db.save_engine(self.engine)
        _log.info("Persisted: %s", counts)

    def close(self) -> None:
        self.db.close()
        self.failure_log.close()
