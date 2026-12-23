"""
run_eval.py — score a system on the benchmark.

Systems so far (the plan's A/B/C comparison):
    --strategy Similarity | MMR  -> system A (baseline, dense only)
    --strategy BM25              -> keyword only (an ablation of B)
    --strategy Hybrid            -> system B (dense + BM25 + RRF)
    --strategy Hybrid+Rerank     -> system B + cross-encoder reranker (step 9)
    --strategy Agent             -> system C, the LangGraph agent (steps 11-14)

WHAT IT DOES, IN ORDER
----------------------
1. Load and validate benchmark/questions.json.
2. Make sure every corpus PDF is indexed in a SEPARATE evaluation Chroma
   store (config.EVAL_CHROMA_DIR). The first run embeds everything, which
   takes a while; later runs reuse the index (duplicates are skipped by hash).
3. For each question:
     a. retrieve top_k chunks (timed)
     b. score retrieval against the gold quotes   (Recall@K, MRR@K, nDCG@K)
     c. unless --retrieval-only: ask the LLM with exactly those chunks (timed)
     d. score the answer: abstention, concept coverage, citation validity
4. Write per-question results (JSONL) plus a summary (JSON) into a new
   timestamped folder under eval_results/, and print a readable report.

WHY A SEPARATE INDEX PER CHUNKING SETTING?
------------------------------------------
The collection name includes the embedding model and chunk settings, e.g.
"eval_nomic-embed-text_c1000_o200". When step 5 changes chunking, it gets a
fresh collection automatically, and the old one stays for comparison. (This is
also the plan's "embedding compatibility" rule: never mix vectors from
different settings.)

FOLLOW-UP QUESTIONS AND THE BASELINE
------------------------------------
System A has no memory: the app sends only the latest message. To measure
it honestly, we ALSO send only the latest question here, and ignore
chat_history. Follow-up questions are expected to score badly; fixing that
is part of the agentic system (step 16).

USAGE (from the project folder, with Ollama running)
----------------------------------------------------
    # full baseline run: retrieval + generation
    python -m evaluation.run_eval --pdf-dir path/to/papers

    # quick: retrieval metrics only (no LLM calls, much faster)
    python -m evaluation.run_eval --pdf-dir path/to/papers --retrieval-only

    # system B (hybrid), and BM25 alone for comparison
    python -m evaluation.run_eval --pdf-dir path/to/papers --strategy Hybrid
    python -m evaluation.run_eval --pdf-dir path/to/papers --strategy BM25 --retrieval-only

    # a few questions only, while experimenting
    python -m evaluation.run_eval --pdf-dir path/to/papers --ids F01 C02 U01
"""

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from langchain_core.embeddings import Embeddings

import config
from evaluation.answer_metrics import citation_validity, concept_coverage, is_abstention
from evaluation.dataset import BenchmarkQuestion, load_benchmark
from evaluation.relevance import relevance_matrix
from evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, recall_at_k
from generation.baseline_chain import answer_from_docs
from generation.prompts import BASELINE_PROMPT_VERSION
from ingestion import ingest_pdf
from retrieval.router import build_retriever
from retrieval.vectorstore import (
    create_vectorstore,
    get_chunk_count,
    get_indexed_hashes,
    get_indexed_sources,
)


# ---------------------------------------------------------------------------
# Step 2 of the flow: build / reuse the evaluation index
# ---------------------------------------------------------------------------
def eval_collection_name(embed_model: str) -> str:
    """A Chroma-safe collection name that encodes the index settings."""
    raw = f"eval_{embed_model}_c{config.CHUNK_SIZE}_o{config.CHUNK_OVERLAP}"
    # Chroma allows letters, digits, '.', '_' and '-'. Replace anything else.
    return re.sub(r"[^A-Za-z0-9._-]", "-", raw)


def ensure_indexed(store, corpus: list[str], pdf_dir: Path) -> None:
    """Ingest any corpus PDF that is not yet in the evaluation store."""
    already = set(get_indexed_sources(store))
    missing = [name for name in corpus if name not in already]
    if not missing:
        print(f"Index ready: {len(corpus)} papers, {get_chunk_count(store)} chunks.")
        return

    print(f"Indexing {len(missing)} paper(s); this embeds every chunk and can take a while...")
    hashes = get_indexed_hashes(store)
    for name in missing:
        path = pdf_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        t0 = time.perf_counter()
        result = ingest_pdf(path.read_bytes(), name, hashes, store)
        if result.status == "error":
            raise RuntimeError(f"Failed to ingest {name}: {result.error}")
        hashes = get_indexed_hashes(store)
        print(f"  {name}: {result.status}, {result.chunks} chunks, "
              f"{time.perf_counter() - t0:.1f}s")
    print(f"Index ready: {get_chunk_count(store)} chunks.")


# ---------------------------------------------------------------------------
# Step 3 of the flow: evaluate ONE question
# ---------------------------------------------------------------------------
def evaluate_question(q: BenchmarkQuestion, retriever, k_values: list[int],
                      retrieval_only: bool, llm=None) -> dict:
    """Run one question through system A and score it. Returns a flat dict."""
    row: dict = {"id": q.id, "category": q.category, "answerable": q.answerable,
                 "question": q.question}

    # (a) retrieval, timed. perf_counter is a high-resolution clock for durations.
    t0 = time.perf_counter()
    docs = retriever.invoke(q.question)
    row["retrieval_s"] = round(time.perf_counter() - t0, 3)
    row["retrieved"] = [
        {"source": d.metadata.get("source"), "page": d.metadata.get("page"),
         "chunk": d.metadata.get("chunk"),
         # Hybrid/BM25 trace (absent for dense-only strategies):
         "dense_rank": d.metadata.get("dense_rank"),
         "bm25_rank": d.metadata.get("bm25_rank"),
         "rrf_score": d.metadata.get("rrf_score"),
         # Reranker trace (Hybrid+Rerank only):
         "pool_rank": d.metadata.get("pool_rank"),
         "rerank_score": d.metadata.get("rerank_score")}
        for d in docs
    ]

    # (b) retrieval metrics, only meaningful when gold evidence exists
    if q.gold_evidence:
        matrix = relevance_matrix(docs, q.gold_evidence)
        for k in k_values:
            row[f"recall@{k}"] = recall_at_k(matrix, k)
            row[f"mrr@{k}"] = mrr_at_k(matrix, k)
            row[f"ndcg@{k}"] = ndcg_at_k(matrix, k)

    if retrieval_only:
        return row

    # (c) generation with exactly the retrieved chunks, timed
    t0 = time.perf_counter()
    answer = answer_from_docs(q.question, docs, llm=llm)
    row["generation_s"] = round(time.perf_counter() - t0, 3)
    row["answer"] = answer

    # (d) answer checks
    row["abstained"] = is_abstention(answer)                                  # strict rule
    row["abstained_opening"] = is_abstention(answer, opening_only=True)    # first sentence only
    if q.answerable:
        row["concept_coverage"] = concept_coverage(answer, q.required_concepts)
    cites = citation_validity(answer, docs)
    row["n_citations"] = cites["n_citations"]
    row["citation_precision"] = cites["precision"]
    row["invalid_citations"] = cites["invalid"]
    return row


def evaluate_question_agent(q: BenchmarkQuestion, deps, k_values: list[int]) -> dict:
    """Run one question through the agent graph (system C) and score it.

    Differences from evaluate_question:
      * the agent GETS the chat history (system C is meant to handle follow-ups),
      * retrieval metrics are computed on the chunks the answer model actually
        saw (context_docs, up to MAX_CONTEXT_CHUNKS), in the order shown,
      * "retrieval_s" here is all agent work BEFORE writing the answer
        (planning, retrieval, grading, rewriting); "generation_s" is synthesis.
    """
    from graph.workflow import run_agent  # lazy: only system C needs LangGraph

    row: dict = {"id": q.id, "category": q.category, "answerable": q.answerable,
                 "question": q.question}
    t0 = time.perf_counter()
    out = run_agent(q.question, deps, chat_history=q.chat_history)
    row["total_s"] = round(time.perf_counter() - t0, 3)

    trace = out.get("trace", [])
    synth_s = sum(t.get("seconds", 0) for t in trace if t["node"] == "synthesize")
    row["generation_s"] = round(synth_s, 3)
    row["retrieval_s"] = round(row["total_s"] - synth_s, 3)

    # If the agent abstained before synthesis, score retrieval on everything it gathered.
    docs = out.get("context_docs") or [d for ds in out.get("evidence", {}).values() for d in ds]
    row["retrieved"] = [
        {"source": d.metadata.get("source"), "page": d.metadata.get("page"),
         "chunk": d.metadata.get("chunk")}
        for d in docs
    ]
    if q.gold_evidence:
        matrix = relevance_matrix(docs, q.gold_evidence)
        for k in k_values:
            row[f"recall@{k}"] = recall_at_k(matrix, k)
            row[f"mrr@{k}"] = mrr_at_k(matrix, k)
            row[f"ndcg@{k}"] = ndcg_at_k(matrix, k)

    answer = out.get("final_answer", "")
    row["answer"] = answer
    row["abstained"] = out.get("status") == "abstained" or is_abstention(answer)  # strict rule
    # The agent's status already uses the opening-sentence rule (graph/nodes.finalize).
    row["abstained_opening"] = out.get("status") == "abstained" or is_abstention(
        answer, opening_only=True)
    if q.answerable:
        row["concept_coverage"] = concept_coverage(answer, q.required_concepts)
    cites = citation_validity(answer, docs)
    row["n_citations"] = cites["n_citations"]
    row["citation_precision"] = cites["precision"]
    row["invalid_citations"] = cites["invalid"]

    # Agent behaviour, for the agent metrics (tool use, retries, recovery).
    row["agent"] = {
        "status": out.get("status"),
        "intent": out.get("intent"),
        "standalone_question": out.get("standalone_question"),
        "subquestions": out.get("subquestions"),
        "retry_count": out.get("retry_count"),
        "repair_count": out.get("repair_count", 0),            # step 15
        "citation_valid": out.get("citation_valid"),           # step 15, after any repair
        "stripped_claims": any(t.get("stripped_claims") for t in trace),
        "evidence_score": out.get("evidence_score"),
        "missing_aspects": out.get("missing_aspects"),
        "trace": trace,
    }
    return row


# ---------------------------------------------------------------------------
# Step 4 of the flow: aggregate and report
# ---------------------------------------------------------------------------
def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    """Simple nearest-rank percentile (pct in 0..100)."""
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered)) - 1))
    return round(ordered[idx], 3)


def summarize(rows: list[dict], k_values: list[int]) -> dict:
    """Turn per-question rows into overall and per-category numbers.

    The plan says to report distributions, not just one average, so besides the
    mean we also count questions where retrieval found NOTHING (recall = 0).
    """
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    s: dict = {"n_questions": len(rows), "n_answerable": len(answerable),
               "n_unanswerable": len(unanswerable)}

    retrieval: dict = {}
    for k in k_values:
        for m in ("recall", "mrr", "ndcg"):
            retrieval[f"{m}@{k}"] = _mean([r[f"{m}@{k}"] for r in answerable if f"{m}@{k}" in r])
    kmax = max(k_values)
    retrieval[f"zero_recall@{kmax}_count"] = sum(
        1 for r in answerable if r.get(f"recall@{kmax}") == 0
    )
    s["retrieval"] = retrieval

    by_cat: dict = {}
    for cat in sorted({r["category"] for r in answerable}):
        rs = [r for r in answerable if r["category"] == cat]
        by_cat[cat] = {"n": len(rs), f"recall@{kmax}": _mean([r[f"recall@{kmax}"] for r in rs]),
                       f"mrr@{kmax}": _mean([r[f"mrr@{kmax}"] for r in rs])}
    s["retrieval_by_category"] = by_cat

    r_lat = [r["retrieval_s"] for r in rows]
    s["latency_s"] = {"retrieval_mean": _mean(r_lat), "retrieval_p95": _percentile(r_lat, 95)}

    if rows and "answer" in rows[0]:
        g_lat = [r["generation_s"] for r in rows]
        s["latency_s"].update(generation_mean=_mean(g_lat),
                              generation_p50=_percentile(g_lat, 50),
                              generation_p95=_percentile(g_lat, 95))
        precisions = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
        s["answers"] = {
            # unanswerable questions correctly declined
            "abstention_accuracy_unanswerable": _mean([float(r["abstained"]) for r in unanswerable]),
            # answerable questions wrongly declined
            "false_refusal_rate_answerable": _mean([float(r["abstained"]) for r in answerable]),
            # Same two rates with the "opening sentence only" refusal rule: a cited
            # answer that merely hedges at the end is NOT a refusal here.
            # (.get: rows from runs before this rule existed are re-scored by
            # evaluation/rescore.py.)
            "abstention_accuracy_unanswerable_opening": _mean(
                [float(r.get("abstained_opening", r["abstained"])) for r in unanswerable]),
            "false_refusal_rate_answerable_opening": _mean(
                [float(r.get("abstained_opening", r["abstained"])) for r in answerable]),
            "concept_coverage_mean": _mean([r["concept_coverage"] for r in answerable]),
            "answerable_with_citation_share": _mean(
                [float(r["n_citations"] > 0) for r in answerable if not r["abstained"]]),
            "citation_precision_mean": _mean(precisions),
            "invalid_citations_total": sum(len(r["invalid_citations"]) for r in rows),
        }
    agent_rows = [r for r in rows if "agent" in r]
    if agent_rows:
        retried = [r for r in agent_rows if r["agent"]["retry_count"]]
        s["agent"] = {
            "status_counts": {st: sum(1 for r in agent_rows if r["agent"]["status"] == st)
                              for st in ("answered", "partial", "abstained")},
            "mean_subquestions": _mean([len(r["agent"]["subquestions"] or []) for r in agent_rows]),
            # Step 15: how often the citation check had to act.
            "citation_repairs": sum(1 for r in agent_rows if r["agent"].get("repair_count")),
            "answers_with_stripped_claims": sum(1 for r in agent_rows
                                                if r["agent"].get("stripped_claims")),
            "questions_with_retry": len(retried),
            # Retry recovery (plan section 8): of the questions that needed a retry,
            # how many ended fully supported?
            "retry_recovery_rate": _mean([float(r["agent"]["status"] == "answered") for r in retried]),
            "intent_by_category": {
                cat: sorted({r["agent"]["intent"] for r in agent_rows if r["category"] == cat})
                for cat in sorted({r["category"] for r in agent_rows})
            },
            "total_s_mean": _mean([r["total_s"] for r in agent_rows]),
            "total_s_p95": _percentile([r["total_s"] for r in agent_rows], 95),
        }
    return s


def print_report(summary: dict, out_dir: Path) -> None:
    print("\n" + "=" * 64)
    print(f"Results for {summary['run']['system']}  ({summary['run']['strategy']}, "
          f"top_k={summary['run']['top_k']})")
    print("=" * 64)
    print(f"Questions: {summary['n_questions']} "
          f"({summary['n_answerable']} answerable, {summary['n_unanswerable']} unanswerable)")
    print("\nRetrieval (answerable questions):")
    for key, val in summary["retrieval"].items():
        print(f"  {key:<24} {val}")
    print("\nRetrieval by category:")
    for cat, vals in summary["retrieval_by_category"].items():
        print(f"  {cat:<14} {vals}")
    if "answers" in summary:
        print("\nAnswers:")
        for key, val in summary["answers"].items():
            print(f"  {key:<36} {val}")
    if "agent" in summary:
        print("\nAgent behaviour:")
        for key, val in summary["agent"].items():
            print(f"  {key:<24} {val}")
    print("\nLatency (seconds):")
    for key, val in summary["latency_s"].items():
        print(f"  {key:<24} {val}")
    print(f"\nSaved to {out_dir}")


def system_label(strategy: str) -> str:
    """Name the plan's system for a strategy: dense = A, BM25/Hybrid = B, +Rerank = B+R."""
    if strategy in ("Similarity", "MMR"):
        return "A - baseline"
    if strategy == "Hybrid+Rerank":
        return "B+R - hybrid + reranker"
    if strategy == "Agent":
        return "C - agentic RAG"
    return "B - hybrid retrieval"


CONFIG_FOR_SYSTEM = {"A": "BASELINE_CONFIG", "B": "HYBRID_CONFIG", "B+R": "RERANK_CONFIG",
                     "C": "AGENT_CONFIG"}


# ---------------------------------------------------------------------------
# Wiring it all together
# ---------------------------------------------------------------------------
def run(pdf_dir: Path, strategy: str, top_k: int, retrieval_only: bool,
        ids: list[str] | None = None, embeddings: Embeddings | None = None,
        llm=None, agent_deps=None, chroma_dir: str = config.EVAL_CHROMA_DIR,
        results_dir: str = config.EVAL_RESULTS_DIR) -> tuple[dict, Path]:
    """Run the whole evaluation. Arguments allow tests to inject fakes."""
    corpus, questions = load_benchmark()
    if ids:
        questions = [q for q in questions if q.id in set(ids)]

    if embeddings is None:
        from retrieval.vectorstore import get_embeddings
        embeddings = get_embeddings()
        embed_name = config.EMBED_MODEL
    else:
        embed_name = type(embeddings).__name__  # e.g. a fake, for tests
    store = create_vectorstore(embeddings, persist_directory=chroma_dir,
                               collection_name=eval_collection_name(embed_name))
    ensure_indexed(store, corpus, pdf_dir)

    rows = []
    if strategy == "Agent":
        # System C: the agent decides its own queries; top_k doesn't apply.
        if retrieval_only:
            raise ValueError("--retrieval-only isn't supported for the Agent: "
                             "its retrieval depends on its own LLM decisions.")
        from graph.workflow import default_deps
        deps = agent_deps or default_deps(store)
        top_k = config.MAX_CONTEXT_CHUNKS
        k_values = sorted(set(config.EVAL_K_VALUES + [top_k]))
        for i, q in enumerate(questions, start=1):
            print(f"[{i}/{len(questions)}] {q.id} {q.category}: {q.question[:60]}")
            rows.append(evaluate_question_agent(q, deps, k_values))
    else:
        retriever = build_retriever(store, top_k=top_k, retrieval_type=strategy)
        k_values = sorted(set(config.EVAL_K_VALUES + [top_k]))
        k_values = [k for k in k_values if k <= top_k]
        for i, q in enumerate(questions, start=1):
            print(f"[{i}/{len(questions)}] {q.id} {q.category}: {q.question[:60]}")
            rows.append(evaluate_question(q, retriever, k_values, retrieval_only, llm=llm))

    summary = summarize(rows, k_values)
    system = system_label(strategy)
    summary["run"] = {
        "system": system,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "strategy": strategy, "top_k": top_k, "retrieval_only": retrieval_only,
        "embeddings": embed_name, "prompt_version": BASELINE_PROMPT_VERSION,
        "question_ids": [q.id for q in questions],
        "chat_history_used": False,
    }
    system_code = system.split(" - ")[0]  # "A", "B" or "B+R"
    summary["config"] = getattr(config, CONFIG_FOR_SYSTEM[system_code])

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    mode = "retrieval" if retrieval_only else "full"
    out_dir = Path(results_dir) / f"{stamp}_{system_code.replace('+', '')}_{strategy.replace('+', '-')}_k{top_k}_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Ref-RAG system on the benchmark.")
    parser.add_argument("--pdf-dir", required=True, type=Path,
                        help="Folder that contains the benchmark PDFs.")
    parser.add_argument("--strategy", choices=config.RETRIEVAL_STRATEGIES + ["Agent"],
                        default=config.DEFAULT_RETRIEVAL_STRATEGY)
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Skip the LLM; compute retrieval metrics only.")
    parser.add_argument("--ids", nargs="*", help="Only run these question IDs.")
    args = parser.parse_args()

    summary, out_dir = run(args.pdf_dir, args.strategy, args.top_k,
                           args.retrieval_only, args.ids)
    print_report(summary, out_dir)


if __name__ == "__main__":
    main()
