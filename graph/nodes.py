"""
nodes.py — the steps of the agent, one function each.

Every node has the same shape:

    def node(state: ResearchState, deps: AgentDeps) -> dict:
        ...read what it needs from state...
        ...do ONE job...
        return {only the fields it changed, plus one "trace" entry}

`deps` carries the node's tools (the two LLMs and a retrieval function). The
workflow fills it with the real Ollama models and the Hybrid+Rerank retriever;
tests fill it with fakes. That's dependency injection again (see step 1), and
it's what lets us test the whole graph without Ollama (plan section 9: "Test
the graph using mocked retriever outputs ... Connect real Ollama and Chroma
calls only after the graph logic works").

    plan_query ──> retrieve ──> grade_evidence ──┬──> synthesize ──> finalize
                      ▲                          │
                      └──── rewrite_query <──────┘   (bounded by MAX_RETRIES)
"""

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document

import config
from agents.citation_validator import strip_unsupported, validate_answer
from agents.evidence_grader import grade_subquestion
from agents.planner import plan_question
from agents.query_rewriter import rewrite_query
from agents.synthesizer import synthesize_answer
from evaluation.answer_metrics import is_abstention
from generation.prompts import ABSTAIN_MESSAGE
from graph.state import ResearchState
from retrieval.bm25_retriever import chunk_key

# retrieve_fn(query, source_filter) -> ranked chunks for that query
RetrieveFn = Callable[[str, list[str] | None], list[Document]]


@dataclass
class AgentDeps:
    planner_llm: object      # small model: plan, grade, rewrite (JSON mode)
    answer_llm: object       # big model: write the answer
    retrieve_fn: RetrieveFn  # e.g. Hybrid+Rerank, top AGENT_TOP_K_PER_QUERY
    # Words that occur in the indexed chunks (BM25 tokens). Optional: when set,
    # rewritten queries are stripped of words the corpus never uses.
    vocabulary: set[str] | None = None


# ---------------------------------------------------------------------------
# 1. Plan
# ---------------------------------------------------------------------------
def plan_query(state: ResearchState, deps: AgentDeps) -> dict:
    plan, fallback = plan_question(deps.planner_llm, state["question"],
                                   state.get("chat_history", []))
    return {
        "intent": plan.intent,
        "standalone_question": plan.standalone_question,
        "subquestions": plan.subquestions,
        # First attempt: search each sub-question as written.
        "retrieval_queries": {sq: sq for sq in plan.subquestions},
        "query_history": {sq: [] for sq in plan.subquestions},
        "evidence": {sq: [] for sq in plan.subquestions},
        "covered": {sq: False for sq in plan.subquestions},
        "grade_reasons": {},
        "retry_count": 0,
        "repair_count": 0,
        "trace": [{"node": "plan_query", "intent": plan.intent,
                   "standalone_question": plan.standalone_question,
                   "subquestions": plan.subquestions, "fallback": fallback}],
    }


# ---------------------------------------------------------------------------
# 2. Retrieve (only the sub-questions that have a query pending)
# ---------------------------------------------------------------------------
def merge_unique(existing: list[Document], new: list[Document]) -> list[Document]:
    """Append `new` chunks not already in `existing` (same chunk ID)."""
    seen = {chunk_key(d) for d in existing}
    out = list(existing)
    for d in new:
        if chunk_key(d) not in seen:
            seen.add(chunk_key(d))
            out.append(d)
    return out


def retrieve(state: ResearchState, deps: AgentDeps) -> dict:
    evidence = {k: list(v) for k, v in state["evidence"].items()}
    history = {k: list(v) for k, v in state["query_history"].items()}
    log = []
    for sq, query in state["retrieval_queries"].items():
        docs = deps.retrieve_fn(query, state.get("source_filter"))
        evidence[sq] = merge_unique(evidence[sq], docs)
        history[sq].append(query)
        log.append({"subquestion": sq, "query": query, "n_docs": len(docs),
                    "hits": [f"{d.metadata.get('source')} p{d.metadata.get('page')}" for d in docs]})
    return {"evidence": evidence, "query_history": history,
            "trace": [{"node": "retrieve", "searches": log}]}


# ---------------------------------------------------------------------------
# 3. Grade
# ---------------------------------------------------------------------------
def grade_evidence(state: ResearchState, deps: AgentDeps) -> dict:
    covered = dict(state["covered"])
    reasons = dict(state.get("grade_reasons", {}))
    graded = []
    # Only re-grade sub-questions that were NOT already covered: evidence
    # that was good enough last round stays good enough.
    for sq in state["subquestions"]:
        if covered.get(sq):
            continue
        grade, fallback = grade_subquestion(deps.planner_llm, sq, state["evidence"][sq])
        covered[sq] = grade.covered
        reasons[sq] = grade.reason
        graded.append({"subquestion": sq, "covered": grade.covered,
                       "reason": grade.reason, "quote": grade.quote,
                       "quote_match": grade.quote_match, "fallback": fallback})

    missing = [sq for sq in state["subquestions"] if not covered[sq]]
    n = len(state["subquestions"])
    return {
        "covered": covered,
        "grade_reasons": reasons,
        "missing_aspects": missing,
        "sufficient": not missing,
        "evidence_score": round((n - len(missing)) / n, 3) if n else 0.0,
        "trace": [{"node": "grade_evidence", "graded": graded, "missing": missing}],
    }


# ---------------------------------------------------------------------------
# 4. Rewrite (missing sub-questions only) and count the retry
# ---------------------------------------------------------------------------
def rewrite_queries(state: ResearchState, deps: AgentDeps) -> dict:
    new_queries, log = {}, []
    for sq in state["missing_aspects"]:
        previous = state["query_history"][sq][-1]
        query, fallback = rewrite_query(deps.planner_llm, sq, previous,
                                        state.get("grade_reasons", {}).get(sq, ""),
                                        vocabulary=deps.vocabulary)
        new_queries[sq] = query
        log.append({"subquestion": sq, "old": previous, "new": query, "fallback": fallback})
    retry = state["retry_count"] + 1
    return {"retrieval_queries": new_queries, "retry_count": retry,
            "trace": [{"node": "rewrite_query", "retry": retry, "rewrites": log}]}


# ---------------------------------------------------------------------------
# 5. Synthesize
# ---------------------------------------------------------------------------
def select_context(state: ResearchState, limit: int = config.MAX_CONTEXT_CHUNKS) -> list[Document]:
    """Pick at most `limit` unique chunks, taking turns across sub-questions.

    Round-robin (1st chunk of each sub-question, then 2nd of each, ...) keeps
    every side of a comparison represented, instead of letting the first
    sub-question fill the whole context. Covered sub-questions go first.
    """
    order = sorted(state["subquestions"], key=lambda sq: not state["covered"].get(sq))
    lists = [state["evidence"][sq] for sq in order]
    picked: list[Document] = []
    seen: set[str] = set()
    depth = 0
    while len(picked) < limit and any(depth < len(lst) for lst in lists):
        for lst in lists:
            if depth < len(lst) and chunk_key(lst[depth]) not in seen and len(picked) < limit:
                seen.add(chunk_key(lst[depth]))
                picked.append(lst[depth])
        depth += 1
    return picked


def synthesize(state: ResearchState, deps: AgentDeps) -> dict:
    # Same context on a repair, so the citations can be checked the same way.
    docs = state.get("context_docs") or select_context(state)
    issues = state.get("validation_issues") if state.get("repair_count") else None
    answer = synthesize_answer(deps.answer_llm, state["standalone_question"],
                               state["subquestions"], state.get("missing_aspects", []), docs,
                               issues=issues)
    return {"context_docs": docs, "draft_answer": answer,
            "trace": [{"node": "synthesize", "n_context": len(docs),
                       "repair": bool(issues)}]}


# ---------------------------------------------------------------------------
# 5b. Validate citations (step 15)
# ---------------------------------------------------------------------------
def validate_citations(state: ResearchState, deps: AgentDeps) -> dict:
    draft = state.get("draft_answer", "")
    if is_abstention(draft, opening_only=True):
        # Nothing is asserted, so there is nothing to validate.
        return {"citation_valid": True, "validation_issues": [],
                "trace": [{"node": "validate_citations", "skipped": "abstention"}]}
    v = validate_answer(draft, state.get("context_docs", []))
    issues = v.issues or ([] if v.valid else ["no claim carries a valid citation"])
    update = {"citation_valid": v.valid, "validation_issues": issues,
              "trace": [{"node": "validate_citations", "valid": v.valid,
                         "n_cited_claims": v.n_cited, "n_uncited_sentences": v.n_uncited,
                         "issues": issues}]}
    repair = not v.valid and state.get("repair_count", 0) < config.MAX_CITATION_REPAIRS
    update["trace"][0]["repair"] = repair          # routing reads this flag
    if repair:
        update["repair_count"] = state.get("repair_count", 0) + 1
    return update


# ---------------------------------------------------------------------------
# 6. Finalize (deterministic)
# ---------------------------------------------------------------------------
def finalize(state: ResearchState, deps: AgentDeps) -> dict:
    draft = state.get("draft_answer")
    stripped = False
    if draft and state.get("citation_valid") is False:
        # Still failing after the repair: keep only the claims that passed
        # (plan: "if still invalid, abstain from unsupported claims").
        v = validate_answer(draft, state.get("context_docs", []))
        kept = strip_unsupported(draft, v)
        still_supported = any(c.citations and c.ok for c in v.claims)
        draft, stripped = (kept if still_supported else ""), True
    if not draft:
        # We got here without synthesizing: nothing was covered after all retries.
        answer, status = ABSTAIN_MESSAGE, "abstained"
    elif is_abstention(draft):
        answer, status = draft, "abstained"
    elif state.get("sufficient") and not stripped:
        answer, status = draft, "answered"
    else:
        answer, status = draft, "partial"
    return {"final_answer": answer, "status": status,
            "context_docs": state.get("context_docs", []),
            "trace": [{"node": "finalize", "status": status, "stripped_claims": stripped}]}
