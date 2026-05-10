# Renzero Brain -- Ontology Engine

Production-grade ontology engine for the Renzero Brain Cognitive Alpha system.
Built on `rdflib` + `owlrl`. Models the AI infrastructure domain as a formal
RDF/OWL ontology with custom inference rules.

## What it does

This package replaces the implicit "world model" hidden inside agent prompts
and dictionary structures with an **explicit, queryable, validated ontology**.

Key capabilities:
- **T-Box**: 42 concepts, 19 object properties, 12 data properties covering
  AI infrastructure (entities, signals, layers, intelligence, evolution).
- **A-Box validation**: Every assertion is checked against domain/range/
  cardinality axioms before it lands in the graph. Bad LLM output is rejected
  at the boundary, not silently ingested.
- **Inference**: 5 custom rules + standard OWL-RL closure compute causal
  transitive closures, cascade warnings, contradiction symmetry, inverse
  relations, and evidence weakening to a fixed point.
- **Provenance**: Every triple carries metadata (who asserted it, when, with
  what confidence, citing what evidence). Derived triples additionally carry
  the rule name and derivation chain.
- **Semantic queries**: High-level domain queries (`causal_chain`,
  `things_caused_by`, `judgments_above_threshold`, `active_cascades`,
  `contradicting_intelligence_pairs`, `evidence_for`, `derivation_of`).
- **Persistence**: SQLite-backed store with WAL mode, indexed triples,
  separate operational tables for telemetry, source reliability EMA,
  critic decisions, verification results.

## Installation

Python 3.10+ required. Runtime deps are pinned in `requirements.txt` and `pyproject.toml`.

### Linux / macOS (bash)

Quickest path (creates venv, installs deps, inits clean git repo, runs tests):

```bash
bash setup.sh
```

Manual install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# or as a package:
pip install -e .
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# or as a package:
pip install -e .
```

Run the tests:

```powershell
python -m unittest discover -s tests -v
```

## Quick start

```python
from renzero_brain import bootstrap
from renzero_brain.bridge.asserter import Asserter
from renzero_brain.core.namespace import concept_iri

engine = bootstrap()
a = Asserter(engine)

# Assert a signal
sig = a.signal(
    signal_id="rss-001",
    kind="market",
    content="TSMC Q1 capex revised down 8%",
    reliability=0.85,
)

# Build domain entities + causal links
tsmc = a.entity(kind="company", concept=concept_iri("Company"), identifier="tsmc")
cowos = a.entity(kind="hardware", concept=concept_iri("PackagingProcess"), identifier="cowos")
a.causal_link(tsmc, cowos, evidence=[sig])

# Emit a judgment (validates alpha band, disagreement, entailment automatically)
judgment = a.judgment(
    statement="CoWoS shortage will pressure H200 supply",
    alpha_low=0.31, alpha_mid=0.52, alpha_high=0.67,
    disagreement=0.14,
    evidence=[sig],
    aggregate_entailment=0.79,
)

# Run inference
engine.run_inference()

# Query the world model
chain = engine.query.causal_chain(tsmc, some_target)
high_alpha = engine.query.judgments_above_threshold(0.30)
cascades = engine.query.active_cascades()
```

## Architecture

```
renzero_brain/
+-- core/             # Graph store, namespace, validator, engine facade
+-- domain/           # T-Box: AI infrastructure concepts, relations, axioms
+-- reasoning/        # Inference rules + reasoner with OWL-RL closure
+-- bridge/           # Asserter -- high-level domain-language API
+-- query/            # Semantic queries over the inferred world model
+-- persistence/      # SQLite store + Turtle import/export
+-- tests/            # 230 unit tests covering all subsystems
+-- examples/         # Daily workflow end-to-end demo
```

### Three-graph design

The engine maintains three RDF graphs:
- **tbox**: terminological axioms (concepts, relations, properties)
- **abox**: asserted facts (signals, entities, layer states, judgments)
- **inferred**: rule-derived facts (cleared on demand for fresh inference)

This separation lets you re-run inference without polluting the asserted
ground truth, and lets you serialize "facts only" (T-Box ∪ A-Box) for
sharing while keeping inferred triples local.

### Inference rules

| Rule                          | Purpose                                                    |
|-------------------------------|------------------------------------------------------------|
| `CausalChainTransitivity`     | Closure of `causes` with explicit derivation chains        |
| `SymmetricContradiction`      | Ensures `contradicts(A,B) -> contradicts(B,A)`              |
| `InverseRelation`             | `dependsOn <-> enables`                                       |
| `CrossLayerCascade`           | Generates Warning seeds when L_n unstable + propagates_to  |
| `EvidenceWeakening`           | Weakens Intelligence confidence when supporting Signals    |
|                               | drop in reliability                                        |

Plus: standard OWL-RL closure (subClassOf inheritance, type propagation, etc.)

**Order matters.** Custom rules run first to a fixed point; OWL-RL runs
second and deduplicates against asserted AND already-inferred triples.
This way custom rules claim derivation provenance with rich rule-name
and source-chain metadata, and OWL-RL only fills in standard semantics
not already covered. Verified by the regression test
`test_custom_rule_owns_causal_derivation_provenance`.

## Run the tests

```bash
cd /path/containing/renzero_brain
python -m unittest renzero_brain.tests.test_engine -v
```

All 230 tests pass:
- T-Box construction (concepts, relations, properties, archetypes)
- Validation (unknown concepts, domain/range violations, alpha band invariants,
  disagreement gate, entailment threshold)
- Reasoning (causal transitivity, cascade detection, inverse relations,
  symmetric contradiction)
- Query interface (judgments above threshold)
- Persistence (round-trip, telemetry, source reliability EMA)
- Pipeline (full daily pipeline end-to-end with mock LLM)
- Evolution gradient (failure taxonomy, natural gradient, pipeline contribution)
- Active learning (causal signal design, irreversible value)
- Seed (entity coverage, relation coverage, inference correctness)

## CLI commands

```bash
python -m renzero_brain seed-info       # Print domain seed statistics
python -m renzero_brain cascade         # Print active cross-layer cascades
python -m renzero_brain gradient        # Print evolution gradient report
python -m renzero_brain domain-template # Print a blank domain YAML template
python -m renzero_brain health          # Print agent health report
```

## Web UI (Provenance Browser)

Start the browser:

```bash
python -m renzero_brain serve --port 7788
```

Then open `http://localhost:7788`.

Endpoints:
- `GET /` - Single-page UI
- `GET /api/status` - Engine stats
- `GET /api/judgments` - All judgments
- `GET /api/cascades` - Active cascades
- `GET /api/gradient` - Evolution gradient report

Smoke test:
```bash
curl http://localhost:7788
```

## Run the demo

```bash
python -m renzero_brain.examples.daily_workflow
```

Walks through the 8-step daily pipeline: bootstrap -> ingest signals ->
build entities -> assert layer states -> emit judgment -> run inference ->
5 semantic queries -> SQLite roundtrip.

## Key invariants enforced by the engine

The Asserter enforces the v3.0 PRD invariants at write time:

- `alpha_low <= alpha_mid <= alpha_high` (no inverted bands)
- `disagreement <= 0.3` for Judgments (else must be a Warning)
- `aggregate_entailment >= 0.70` for Judgments (else must not publish)

These are not Prompt suggestions -- the engine raises `ValidationError` if
violated. LLMs cannot lie themselves into emitting unsound judgments.

## Where this fits in your system

The OOP refactor (`renzero_engine_oop.py`) defines the **execution skeleton**:
Engine, Agents, Skills, LLM Router, Critic Pipeline. This ontology engine
defines the **semantic substrate** all those agents read from and write to.

Recommended integration:
1. At app startup, call `bootstrap()` once and pass the engine through your
   `AppContainer`.
2. Replace dict-based agent outputs with `Asserter` calls -- every Layer Agent,
   Synthesis Agent, Warning Synth, etc., asserts into the ontology.
3. Replace dict-based queries in your Application layer with
   `engine.query.*` calls.
4. Run `engine.run_inference()` at the end of each daily pipeline.
5. Persist via `SqliteStore.save_engine(engine)` for the operational store.

## Evolution Gradient

The `run/evolution_gradient.py` module provides three evolutionary shortcuts
that replace random search with gradient-directed improvement:

1. **Failure Gradient** -- Maps failure type distribution (TIMING, DIRECTION,
   MAGNITUDE, SCOPE, CONSENSUS, SIGNAL) to concrete parameter adjustment
   directions. Each failure type points at a specific parameter class and
   expected ROI.

2. **Natural Gradient Updater** -- Replaces fixed-step confidence updates with
   variable steps calibrated by Fisher Information. Edges with few verifications
   get larger steps; well-estimated edges get tiny steps. Converges faster than
   fixed-step and respects [FLOOR, CEIL] bounds.

3. **Pipeline Contribution Analyzer** -- Uses telemetry data to estimate which
   Agent has the highest Jacobian contribution to prediction failures. The
   binding-constraint Agent gets evolutionary priority.

4. **Causal Edge Entropy Analyzer** -- Identifies highest-uncertainty causal
   edges on critical paths. High entropy + few verifications + on critical
   path = highest-value target for new measurement investment.

Run the report:
```bash
python -m renzero_brain gradient
```

## Performance notes

The pure-Python implementation handles thousands of triples in milliseconds.
For workloads beyond ~100k triples or sub-second inference requirements,
consider:
- Swap `OntologyEngine.store.abox` for `rdflib.plugins.stores.berkeleydb`
  or `oxrdflib` (Rust-based, 10x faster)
- Replace OWL-RL closure with `Apache Jena` via subprocess for production
- Index hot SPARQL queries

The architecture is designed so the engine facade stays the same;
only the underlying store changes.
