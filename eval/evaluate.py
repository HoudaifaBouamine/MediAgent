"""MediAgent Evaluation — quantitative pipeline assessment.

Runs golden test cases through the full pipeline and measures:
1. Extraction accuracy (medications, conditions)
2. DDI detection recall (did we find expected interactions?)
3. Guideline retrieval relevance (did we find expected topics?)
4. Citation coverage (are recommendations grounded in evidence?)
5. End-to-end latency (per-agent and total)

Run: uv run python -m eval.evaluate
"""

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph.workflow import build_graph
from src.graph.state import MediAgentState


GOLDEN_DATASET_PATH = Path("data/test_cases/golden_dataset.json")
RESULTS_DIR = Path("eval/results")


def load_golden_dataset(dataset_path: Path) -> list[dict]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_single_case(app, case: dict, thread_id: str) -> dict:
    """Run a single test case through the pipeline.

    Automatically approves all HITL checkpoints (evaluation mode).
    Tracks latency per agent.
    """
    initial_state: MediAgentState = {
        "messages": [],
        "raw_case": case["raw_text"],
        "patient_profile": None,
        "drug_interactions": [],
        "risk_level": None,
        "medications_checked": [],
        "normalization_failures": [],
        "guideline_matches": [],
        "clinical_report": None,
        "agent_errors": [],
    }

    config = {"configurable": {"thread_id": thread_id}}
    timings = {}
    total_start = time.time()

    # Run the graph
    for event in app.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            if node_name == "__interrupt__":
                continue
            timings[node_name] = time.time() - total_start

    # Auto-approve HITL interrupts
    snapshot = app.get_state(config)
    while snapshot.next:
        for event in app.stream(
            Command(resume="approve"), config=config, stream_mode="updates"
        ):
            for node_name, node_output in event.items():
                if node_name == "__interrupt__":
                    continue
                timings[node_name] = time.time() - total_start
        snapshot = app.get_state(config)

    total_time = time.time() - total_start
    timings["total"] = total_time

    # Get final state
    final_state = app.get_state(config)
    return {
        "state": final_state.values,
        "timings": timings,
    }


def score_extraction(state: dict, expected: dict) -> dict:
    """Score medication and condition extraction accuracy."""
    profile = state.get("patient_profile")
    if not profile:
        return {"med_precision": 0, "med_recall": 0, "cond_recall": 0}

    # Medication extraction
    extracted_meds = {m.name.lower() for m in profile.medications}
    expected_meds = {m.lower() for m in expected.get("medications_extracted", [])}

    def _hit(name: str, pool: set[str]) -> bool:
        return name in pool or any(name in p or p in name for p in pool if len(p) >= 4 and len(name) >= 4)

    if expected_meds:
        med_recall = sum(_hit(m, extracted_meds) for m in expected_meds) / len(expected_meds)
        med_precision = (sum(_hit(m, expected_meds) for m in extracted_meds) / len(extracted_meds)
                         if extracted_meds else 0)
    else:
        # nothing to find: recall is undefined, not perfect
        med_recall = None
        med_precision = None if not extracted_meds else 0.0

    # Condition extraction (fuzzy: check if expected condition substring is in any extracted condition)
    extracted_conds = [c.lower() for c in profile.conditions]
    expected_conds = [c.lower() for c in expected.get("conditions", [])]

    if expected_conds:
        matched = sum(
            1 for ec in expected_conds
            if any(ec in ext or ext in ec for ext in extracted_conds)
        )
        cond_recall = matched / len(expected_conds)
    else:
        cond_recall = None

    r = lambda x: None if x is None else round(x, 3)
    return {
        "med_precision": r(med_precision),
        "med_recall": r(med_recall),
        "cond_recall": r(cond_recall),
    }


def score_ddi_detection(state: dict, expected: dict) -> dict:
    """Score DDI detection recall — did we find expected interactions?"""
    found_interactions = state.get("drug_interactions", [])
    expected_ddis = expected.get("expected_ddi", [])

    if not expected_ddis:
        # No expected DDIs: recall is undefined; report what was found (false positives)
        return {"ddi_recall": None, "ddi_found": len(found_interactions), "ddi_expected": 0}

    found_pairs = set()
    for interaction in found_interactions:
        pair = frozenset([interaction.drug_a.lower(), interaction.drug_b.lower()])
        found_pairs.add(pair)

    matched = 0
    for expected_ddi in expected_ddis:
        expected_pair = frozenset([d.lower() for d in expected_ddi["drugs"]])
        if expected_pair in found_pairs:
            matched += 1

    recall = matched / len(expected_ddis)

    return {
        "ddi_recall": round(recall, 3),
        "ddi_found": len(found_interactions),
        "ddi_expected": len(expected_ddis),
    }


def score_guidelines(state: dict, expected: dict) -> dict:
    """Score guideline retrieval — did we find expected topics?"""
    guideline_matches = state.get("guideline_matches", [])
    expected_topics = expected.get("expected_guideline_topics", [])

    if not expected_topics:
        return {"guideline_topic_recall": None, "chunks_retrieved": len(guideline_matches)}

    # Check if expected topics appear in retrieved chunk text or section names
    all_text = " ".join(
        f"{g.section} {g.text} {g.condition}".lower()
        for g in guideline_matches
    )

    matched = sum(
        1 for topic in expected_topics
        if topic.lower() in all_text
    )

    return {
        "guideline_topic_recall": round(matched / len(expected_topics), 3),
        "chunks_retrieved": len(guideline_matches),
    }


def score_citations(state: dict) -> dict:
    """Score citation coverage — are recommendations grounded?"""
    report = state.get("clinical_report")
    if not report or not report.recommendations:
        return {"citation_coverage": 0, "total_recommendations": 0}

    cited = sum(1 for r in report.recommendations if r.citation_chunk_ids)
    total = len(report.recommendations)

    return {
        "citation_coverage": round(cited / total, 3) if total else 0,
        "total_recommendations": total,
        "cited_recommendations": cited,
    }


TRANSIENT = re.compile(r"503|UNAVAILABLE|429|RESOURCE_EXHAUSTED|high demand|overloaded|quota|"
                       r"DeadlineExceeded|timed? ?out|ServerError|500 Internal", re.I)
METRICS = ["med_recall", "med_precision", "cond_recall", "ddi_recall", "guideline_topic_recall", "citation_coverage"]


def _is_transient(errors: list) -> bool:
    """A transient API error that actually broke a stage ("... retry succeeded" did not)."""
    return any(TRANSIENT.search(str(e)) and "retry succeeded" not in str(e) for e in errors or [])


def _serializable(r: dict) -> dict:
    return {k: (v if isinstance(v, (bool, int, float, str, list, dict, type(None))) else str(v)) for k, v in r.items()}


def evaluate_case(app, case: dict, attempts: int = 4) -> dict:
    """Run and score one case. A run whose agents hit a transient API error (503/429) is retried with
    backoff; if it never gets a clean run it is marked infra_failure and excluded from the metrics,
    so provider outages are not counted as model errors."""
    case_id = case["case_id"]
    expected = case.get("expected_output", {})
    last_err = None
    for attempt in range(attempts):
        try:
            run = run_single_case(app, case, thread_id=f"eval-{case_id}-a{attempt}")
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            if not TRANSIENT.search(last_err):
                return {"case_id": case_id, "source": case.get("source"), "error": last_err}
        else:
            state = run["state"]
            errors = state.get("agent_errors", [])
            if not _is_transient(errors) or attempt == attempts - 1:
                return {
                    "case_id": case_id,
                    "source": case.get("source"),
                    "split": case.get("split"),
                    "attempts": attempt + 1,
                    "infra_failure": _is_transient(errors),
                    **score_extraction(state, expected),
                    **score_ddi_detection(state, expected),
                    **score_guidelines(state, expected),
                    **score_citations(state),
                    "risk_predicted": state.get("risk_level"),
                    "risk_level_match": (
                        None if not expected.get("expected_risk_level")
                        else (state.get("risk_level") or "").lower() == expected["expected_risk_level"].lower()
                    ),
                    "timings": run["timings"],
                    "errors": errors,
                }
            last_err = "; ".join(map(str, errors))[:500]
        time.sleep(min(60, 5 * 2 ** attempt))
    return {"case_id": case_id, "source": case.get("source"), "error": f"transient, gave up: {last_err}",
            "infra_failure": True}


def summarize(results: list[dict]) -> dict:
    """Aggregate metrics overall and per source. Undefined metrics (no labels) and infra failures are excluded."""
    scored = [r for r in results if "error" not in r and not r.get("infra_failure")]
    def agg(rows):
        out = {"n": len(rows)}
        for m in METRICS:
            v = [r[m] for r in rows if r.get(m) is not None]
            out[m] = {"mean": round(sum(v) / len(v), 4) if v else None, "n": len(v)}
        risk = [r["risk_level_match"] for r in rows if r.get("risk_level_match") is not None]
        out["risk_level_accuracy"] = {"mean": round(sum(risk) / len(risk), 4) if risk else None, "n": len(risk)}
        t = sorted(r["timings"]["total"] for r in rows)
        if t:
            out["latency_s"] = {"mean": round(sum(t) / len(t), 1), "p50": round(t[len(t) // 2], 1),
                                "p95": round(t[min(int(len(t) * .95), len(t) - 1)], 1)}
        return out
    by_src = {}
    for r in scored:
        by_src.setdefault(r.get("source") or "unknown", []).append(r)
    return {
        "attempted": len(results),
        "scored": len(scored),
        "errors": sum(1 for r in results if "error" in r and not r.get("infra_failure")),
        "infra_failures": sum(1 for r in results if r.get("infra_failure")),
        "overall": agg(scored),
        "by_source": {k: agg(v) for k, v in sorted(by_src.items())},
    }


def print_summary(summary: dict):
    print("\n" + "=" * 72)
    print(f"EVALUATION RESULTS: scored {summary['scored']}/{summary['attempted']} "
          f"(errors {summary['errors']}, infra failures {summary['infra_failures']})")
    print("=" * 72)
    pct = lambda d: "  n/a " if d["mean"] is None else f"{d['mean']:6.1%}"
    cols = METRICS + ["risk_level_accuracy"]
    print(f"{'group':<30}{'n':>6} " + " ".join(f"{c[:10]:>10}" for c in cols))
    for name, g in [("ALL", summary["overall"])] + list(summary["by_source"].items()):
        print(f"{name[:30]:<30}{g['n']:>6} " + " ".join(f"{pct(g[c]):>10}" for c in cols))
    lat = summary["overall"].get("latency_s")
    if lat:
        print(f"\nLatency: mean {lat['mean']}s, p50 {lat['p50']}s, p95 {lat['p95']}s")


def evaluate_all(dataset_path: Path, split: str | None = None, source: str | None = None,
                 limit: int | None = None, workers: int = 1, out: Path | None = None):
    """Run the evaluation. Results are appended to a JSONL file as each case finishes, and cases
    already in that file are skipped, so a long run can be stopped and resumed."""
    print("=== MediAgent Evaluation ===\n")
    cases = load_golden_dataset(dataset_path)
    for i, c in enumerate(cases):
        c.setdefault("case_id", f"TC-{i+1:03d}")
    if split:
        cases = [c for c in cases if c.get("split") == split]
    if source:
        cases = [c for c in cases if c.get("source") == source]
    if limit:
        cases = cases[:limit]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = out or RESULTS_DIR / f"results_{dataset_path.stem}{'_' + split if split else ''}{'_' + source if source else ''}.jsonl"
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r and not r.get("infra_failure"):
                done[r["case_id"]] = r  # failed ones are retried on resume
    todo = [c for c in cases if c["case_id"] not in done]
    print(f"{len(cases)} cases from {dataset_path.name}; {len(done)} already scored in {out.name}; running {len(todo)} "
          f"with {workers} worker(s)\n")

    graph = build_graph()
    app = graph.compile(checkpointer=MemorySaver())
    # warm the lazy retriever/reranker singletons once, before threads race to build them
    from src.agents.guidelines_rag_agent import _get_retriever
    _get_retriever()

    lock = threading.Lock()
    t0 = time.time()
    finished = 0

    def work(case):
        nonlocal finished
        r = evaluate_case(app, case)
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(_serializable(r)) + "\n")
            finished += 1
            rate = finished / max(time.time() - t0, 1e-9)
            eta = (len(todo) - finished) / rate / 3600 if rate else 0
            status = r.get("error", "")[:80] or ("INFRA" if r.get("infra_failure") else f"ok {r['timings']['total']:.0f}s")
            print(f"[{finished}/{len(todo)}] {r['case_id']} {status}  (ETA {eta:.1f} h)", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, todo))

    final = {}
    for line in out.read_text().splitlines():
        r = json.loads(line)
        final[r["case_id"]] = r  # last attempt wins
    results = [final[c["case_id"]] for c in cases if c["case_id"] in final]
    summary = summarize(results)
    print_summary(summary)
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    # keep the legacy file for eval/compute_stats.py
    (RESULTS_DIR / "evaluation_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nPer-case results: {out}\nSummary: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MediAgent")
    parser.add_argument("--dataset", type=str, default="data/test_cases/mediagent_eval_dataset.json",
                        help="Path to the JSON dataset to evaluate")
    parser.add_argument("--split", choices=["dev", "test"], help="Only cases of this split")
    parser.add_argument("--source", help="Only cases of this source, e.g. mtsamples")
    parser.add_argument("--limit", type=int, help="Run at most N cases")
    parser.add_argument("--workers", type=int, default=1, help="Cases run in parallel (mind the API rate limit)")
    parser.add_argument("--out", type=str, help="JSONL results file (resumed if it exists)")
    args = parser.parse_args()
    evaluate_all(Path(args.dataset), split=args.split, source=args.source, limit=args.limit,
                 workers=args.workers, out=Path(args.out) if args.out else None)
