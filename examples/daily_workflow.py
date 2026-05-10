"""
End-to-end demonstration of the Renzero Brain ontology engine.

Scenario:
    Day in the life of the engine. We:
    1. Bootstrap an empty ontology with the AI infrastructure schema.
    2. Ingest signals from an "RSS scout".
    3. Build domain entities (TSMC, CoWoS, NVIDIA H200, Anthropic).
    4. Assert layer states based on layer agent outputs.
    5. Generate a Judgment from the SynthesisAgent.
    6. Run inference (causal closure + cascade detection + evidence weakening).
    7. Query the resulting world model.
    8. Persist to SQLite.

Run:  python -m renzero_brain.examples.daily_workflow
"""

from __future__ import annotations

import json
import logging
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

# Suppress rdflib URI-heuristic warnings (cosmetic; do not affect correctness)
logging.getLogger("rdflib").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*does not look like a valid URI.*")

from rdflib import Literal

from renzero_brain                        import bootstrap
from renzero_brain.bridge.asserter        import Asserter
from renzero_brain.core.namespace         import (
    concept_iri, relation_iri, short_form,
)
from renzero_brain.persistence.sqlite_store import SqliteStore


def header(text: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {text}")
    print("=" * 78)


def main() -> None:
    # -- Step 1: bootstrap -----------------------------------------
    header("Step 1: Bootstrap ontology")
    engine = bootstrap()
    a = Asserter(engine)
    print(f"Stats: {engine.stats()}")

    # -- Step 2: ingest signals ------------------------------------
    header("Step 2: Ingest signals (simulating RSS scout)")
    sig_tsmc = a.signal(
        signal_id="rss-2026-04-15-001", kind="market",
        content="TSMC Q1 capex revised down 8%, CoWoS expansion delayed",
        reliability=0.85, asserted_by="rss_scout",
    )
    sig_nvidia = a.signal(
        signal_id="rss-2026-04-15-002", kind="market",
        content="NVIDIA H200 lead times extending to 32 weeks",
        reliability=0.78, asserted_by="rss_scout",
    )
    sig_anthropic = a.signal(
        signal_id="rss-2026-04-16-001", kind="market",
        content="Anthropic raises new round, citing compute capacity needs",
        reliability=0.72, asserted_by="rss_scout",
    )
    print(f"Ingested 3 signals; abox now has {len(engine.store.abox)} triples")

    # -- Step 3: domain entities -----------------------------------
    header("Step 3: Build domain entities (TSMC -> CoWoS -> H200 -> Anthropic)")
    tsmc      = a.entity(kind="company",  concept=concept_iri("Company"),          identifier="tsmc")
    cowos     = a.entity(kind="hardware", concept=concept_iri("PackagingProcess"), identifier="cowos")
    h200      = a.entity(kind="hardware", concept=concept_iri("GPU"),              identifier="nvidia-h200")
    anthropic = a.entity(kind="company",  concept=concept_iri("Company"),          identifier="anthropic")

    # Causal links (these will be transitively closed by the reasoner)
    a.causal_link(tsmc,  cowos,    evidence=[sig_tsmc],     confidence=0.9)
    a.causal_link(cowos, h200,     evidence=[sig_nvidia],   confidence=0.85)
    a.causal_link(h200,  anthropic, evidence=[sig_anthropic], confidence=0.75)

    # Cross-link signals to entities they mention
    engine.assert_relation(sig_tsmc,      relation_iri("affects"),  tsmc)
    engine.assert_relation(sig_nvidia,    relation_iri("affects"),  h200)
    engine.assert_relation(sig_anthropic, relation_iri("affects"),  anthropic)
    print(f"Built 4 entities + 3 causal links + 3 affect relations")

    # -- Step 4: assert layer states -------------------------------
    header("Step 4: Layer agents report constraint pressure")
    a.layer_state(layer_id="L0", state="ACCELERATING", asserted_by="L0EnergyAgent")
    a.layer_state(layer_id="L2", state="ACCELERATING", asserted_by="L2ComputeAgent")
    a.layer_state(layer_id="L3", state="STABLE",       asserted_by="L3ModelsAgent")
    print("L0 = ACCELERATING, L2 = ACCELERATING, L3 = STABLE")

    # -- Step 5: synthesize judgment -------------------------------
    header("Step 5: SynthesisAgent emits a Judgment")
    judgment = a.judgment(
        statement=(
            "CoWoS capacity tightening will limit H200 supply through Q3 2026, "
            "creating a 15-25% volume gap not yet priced into consensus estimates."
        ),
        alpha_low=0.31, alpha_mid=0.52, alpha_high=0.67,
        disagreement=0.14,
        evidence=[sig_tsmc, sig_nvidia],
        aggregate_entailment=0.79,
        identifier="2026-04-16-cowos",
    )
    print(f"Judgment IRI: {short_form(judgment)}")
    print(f"  alpha band: 0.31 -- 0.52 -- 0.67  (disagreement 0.14, HIGH clarity)")

    # -- Step 6: run inference -------------------------------------
    header("Step 6: Run inference (causal closure + cascade detection)")
    stats = engine.run_inference()
    print(json.dumps(stats, indent=2, default=str))

    # -- Step 7: query the world model -----------------------------
    header("Step 7: Semantic queries over the inferred world model")

    # Q1: causal chain from TSMC to Anthropic
    chain = engine.query.causal_chain(tsmc, anthropic)
    print("\nQ1: Causal chain TSMC -> Anthropic?")
    if chain:
        names = [short_form(c).split("/")[-1] for c in chain]
        print(f"   {' -> '.join(names)}")

    # Q2: things transitively caused by TSMC
    affected = engine.query.things_caused_by(tsmc)
    print(f"\nQ2: Everything (transitively) caused by TSMC:")
    for x in sorted(affected, key=str):
        print(f"   - {short_form(x).split('/')[-1]}")

    # Q3: judgments above alpha threshold
    high_alpha = engine.query.judgments_above_threshold(0.30)
    print(f"\nQ3: Judgments with alpha_low >= 0.30:")
    for j in high_alpha:
        print(f"   - alpha [{j['alpha_low']:.2f}, {j['alpha_mid']:.2f}], "
              f"disagreement={j['disagreement']}, "
              f"{len(j['evidence'])} evidence signals")

    # Q4: active cascades
    cascades = engine.query.active_cascades()
    print(f"\nQ4: Active cross-layer cascades (in flight):")
    for c in cascades:
        src = short_form(c["source_layer"]).split("/")[-1]
        dws = [short_form(d).split("/")[-1] for d in c["downstream_layers"]]
        print(f"   - {src} -> {', '.join(dws)}")

    # Q5: evidence chain for the judgment
    evidence = engine.query.evidence_for(judgment)
    print(f"\nQ5: Evidence supporting today's judgment:")
    for sig in evidence:
        print(f"   - {short_form(sig).split('/')[-1]}")

    # -- Step 8: persistence ---------------------------------------
    header("Step 8: Persist to SQLite, reload, verify identity")
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "renzero_demo.db"
        store = SqliteStore(str(db_path))
        save_counts = store.save_engine(engine)
        print(f"Saved triples: {save_counts}")

        from renzero_brain.core.engine import OntologyEngine
        engine2 = OntologyEngine()
        load_counts = store.load_engine(engine2)
        print(f"Loaded triples: {load_counts}")

        # Verify causal queries still work after reload
        store.close()
        # NOTE: post-reload, query interface needs to be re-attached
        from renzero_brain.query.interface import QueryInterface
        engine2.attach_query(QueryInterface(engine2))
        chain2 = engine2.query.causal_chain(tsmc, anthropic)
        print(f"Reloaded engine -- causal chain length: "
              f"{len(chain2) if chain2 else 0}")

    header("Done.")
    print(f"Final triple count: {engine.store.triple_count()}")


if __name__ == "__main__":
    main()
