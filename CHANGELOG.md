# Changelog

## 1.0.1 - 2026-05-07

Code review fixes from external review.

### Bug fixes

- **Inference order / provenance consistency.** The reasoner previously
  ran OWL-RL closure before custom rules. OWL-RL handled `causes`
  transitivity natively and tagged the resulting triples generically
  as "OWL-RL", leaving the custom `CausalChainTransitivityRule` with
  nothing new to derive. Audit queries via `derivation_of()` therefore
  returned shallow provenance with no derivation chain.

  Fix: custom rules now run first to a fixed point, claiming derivation
  provenance with rich rule-name-and-source-chain metadata. OWL-RL runs
  second and deduplicates against asserted AND already-inferred triples,
  contributing only standard semantics that custom rules did not cover.

  Regression test: `test_custom_rule_owns_causal_derivation_provenance`.

- **Web UI CLI startup under async dispatcher.** The `serve` command
  previously called `uvicorn.run()` inside an already-running async
  event loop (from `asyncio.run(main_async())`), causing
  `RuntimeError: asyncio.run() cannot be called from a running event loop`.

  Fix: introduced `serve_async()` in `run/server.py` using
  `uvicorn.Config` + `uvicorn.Server` with `await server.serve()`,
  and updated `__main__.py` to await it directly. The synchronous
  `run_server()` wrapper remains for non-async callers.

### Packaging

- Added `pyproject.toml` (PEP 621) declaring runtime + dev dependencies
  and making the package `pip install -e .` ready.
- Added `requirements.txt` for direct pin install.
- Added `.gitignore` covering Python, venv, editor, and runtime artifacts.
- Added `setup.sh` that:
  - Refuses to run inside a parent git repo (prevents the
    `git rev-parse --show-toplevel` ascending into the user's home).
  - Creates a local `.venv`.
  - Installs dependencies.
  - Initializes a fresh local git repo for this project.
  - Runs the test suite as a smoke check.

### Documentation

- Replaced decorative Unicode (em-dash, arrows, box-drawing characters,
  comparison operators) with ASCII equivalents in all source files,
  README, comments, and demo output. Files remain valid UTF-8 but no
  longer rely on multi-byte decorations that mojibake on Windows
  CP936 / GBK-default tooling.
- Chinese content retained as-is.

## 1.0.0 - 2026-05-06

Initial release.

- 42 concepts, 19 object properties, 12 data properties.
- 5 custom inference rules + OWL-RL closure.
- Three-graph store (T-Box / A-Box / Inferred) with provenance reification.
- High-level `Asserter` API enforcing v3.0 PRD invariants at write time.
- 8 semantic queries via `QueryInterface`.
- SQLite persistence with operational tables (telemetry, source EMA,
  critic decisions, verification results).
- 18 unit tests, end-to-end demo.
