"""
test_agent.py — the agent graph with MOCKED models and retrieval (steps 11-13).

These tests are the plan's "graph tests" (section 10): sufficient-evidence
path, retry path, max-retry abstention path, and malformed-LLM-output path.
No Ollama, no Chroma: the planner/grader/rewriter LLM is a FakeListChatModel
that replies with scripted JSON strings IN ORDER, and retrieval is a dict
lookup. Reading a test top to bottom shows exactly which LLM calls the graph
makes and in what order, which is a good way to learn the control flow.
"""

import json

from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from agents.evidence_grader import grade_subquestion, verify_quote
from agents.planner import Plan, plan_question
from agents.query_rewriter import drop_off_corpus_words, key_terms, rewrite_query
from generation.prompts import ABSTAIN_MESSAGE
from graph.nodes import AgentDeps, select_context
from graph.routing import route_after_grading
from graph.workflow import build_agent, run_agent


def doc(text, source="p.pdf", page=0, n=0):
    return Document(page_content=text,
                    metadata={"source": source, "page": page, "chunk": n, "file_hash": source})


def j(**kw):
    return json.dumps(kw)


def fake_retriever(table):
    """retrieve_fn that looks the query up in a dict (unknown query -> nothing)."""
    calls = []

    def fn(query, source_filter):
        calls.append(query)
        return table.get(query, [])
    fn.calls = calls
    return fn


def nodes_run(state):
    return [t["node"] for t in state["trace"]]


# ---------------------------------------------------------------------------
# Routing (pure Python)
# ---------------------------------------------------------------------------
def test_routing_rules():
    assert route_after_grading({"sufficient": True}) == "synthesize"
    assert route_after_grading({"sufficient": False, "retry_count": 0}) == "rewrite_query"
    assert route_after_grading({"sufficient": False, "retry_count": 2,
                                "covered": {"a": True, "b": False}}) == "synthesize"
    assert route_after_grading({"sufficient": False, "retry_count": 2,
                                "covered": {"a": False}}) == "finalize"


# ---------------------------------------------------------------------------
# Planner validation
# ---------------------------------------------------------------------------
def test_planner_caps_and_cleans_subquestions():
    plan = Plan(intent="Multi-Hop", standalone_question="q",
                subquestions=["a", " ", "A", "b", "c", "d", "e"])
    assert plan.intent == "multi_hop"
    assert plan.subquestions == ["a", "b", "c", "d"]  # blank + duplicate dropped, capped at 4


def test_planner_falls_back_on_garbage():
    llm = FakeListChatModel(responses=["Sure! Here is my plan: compare them."])
    plan, fallback = plan_question(llm, "What is BERT?")
    assert fallback and plan.subquestions == ["What is BERT?"]


# ---------------------------------------------------------------------------
# Whole-graph paths
# ---------------------------------------------------------------------------
def test_sufficient_path_answers_first_time():
    planner = FakeListChatModel(responses=[
        j(intent="factual", standalone_question="How many heads?", subquestions=["How many heads?"]),
        j(passage=1, quote="The model uses 8 heads.", reason="states 8 heads"),
    ])
    answer_llm = FakeListChatModel(responses=["8 heads (p.pdf, p.0)."])
    retrieve = fake_retriever({"How many heads?": [doc("The model uses 8 heads.")]})
    out = run_agent("How many heads?", AgentDeps(planner, answer_llm, retrieve))

    assert out["status"] == "answered"
    assert out["final_answer"] == "8 heads (p.pdf, p.0)."
    assert out["retry_count"] == 0
    assert nodes_run(out) == ["plan_query", "retrieve", "grade_evidence", "synthesize",
                              "validate_citations", "finalize"]
    assert all("seconds" in t for t in out["trace"])


def test_retry_path_rewrites_and_recovers():
    planner = FakeListChatModel(responses=[
        j(intent="factual", standalone_question="How is BERT masked?", subquestions=["How is BERT masked?"]),
        j(passage=0, quote="", reason="results are about GPT"),
        j(query="BERT masked language model 15% MASK token"),
        j(passage=2, quote="We mask 15% of tokens.", reason="describes masking"),
    ])
    answer_llm = FakeListChatModel(responses=["15% of tokens (bert.pdf, p.3)."])
    retrieve = fake_retriever({
        "How is BERT masked?": [doc("GPT is left-to-right.", "gpt.pdf")],
        "BERT masked language model 15% MASK token": [doc("We mask 15% of tokens.", "bert.pdf", 3)],
    })
    out = run_agent("How is BERT masked?", AgentDeps(planner, answer_llm, retrieve))

    assert out["status"] == "answered" and out["retry_count"] == 1
    assert retrieve.calls == ["How is BERT masked?", "BERT masked language model 15% MASK token"]
    assert nodes_run(out) == ["plan_query", "retrieve", "grade_evidence", "rewrite_query",
                              "retrieve", "grade_evidence", "synthesize",
                              "validate_citations", "finalize"]
    # Evidence accumulates across attempts (old chunk kept, new one added).
    assert len(out["evidence"]["How is BERT masked?"]) == 2


def test_max_retries_then_abstain_without_calling_answer_model():
    planner = FakeListChatModel(responses=[
        j(intent="factual", standalone_question="PaLM chips?", subquestions=["PaLM chips?"]),
        # No grader replies are scripted: with zero documents the grader marks
        # "not covered" WITHOUT calling the LLM (no point asking). Only the
        # planner and the two rewrites call the model.
        j(query="PaLM TPU v4 chips training"),
        j(query="PaLM chips hardware setup"),
    ])
    answer_llm = FakeListChatModel(responses=["SHOULD NOT BE USED"])
    retrieve = fake_retriever({})  # nothing is ever found
    out = run_agent("PaLM chips?", AgentDeps(planner, answer_llm, retrieve))

    assert out["status"] == "abstained"
    assert out["final_answer"] == ABSTAIN_MESSAGE
    assert out["retry_count"] == 2                      # bounded: exactly MAX_RETRIES
    assert "synthesize" not in nodes_run(out)
    assert retrieve.calls == ["PaLM chips?", "PaLM TPU v4 chips training", "PaLM chips hardware setup"]


def test_comparison_partial_answer_flags_missing_side():
    a, b = "How does REALM train its retriever?", "How does RAG train its retriever?"
    planner = FakeListChatModel(responses=[
        j(intent="comparative", standalone_question="Compare REALM and RAG retrievers",
          subquestions=[a, b]),
        j(passage=1, quote="REALM backprops through retrieval.", reason="ok"),  # grade a (b has no docs -> no LLM call)
        j(query="RAG retriever training DPR query encoder"),  # retry 1: only b is rewritten
        j(query="RAG retriever training"),             # retry 2
    ])
    captured = {}

    class SpyLLM(FakeListChatModel):
        def invoke(self, prompt, *args, **kwargs):
            captured["prompt"] = prompt
            return super().invoke(prompt, *args, **kwargs)

    answer_llm = SpyLLM(responses=["REALM uses MLM (realm.pdf, p.1). No evidence for RAG."])
    retrieve = fake_retriever({a: [doc("REALM backprops through retrieval.", "realm.pdf", 1)]})
    out = run_agent("Compare REALM and RAG", AgentDeps(planner, answer_llm, retrieve))

    assert out["status"] == "partial"
    assert out["missing_aspects"] == [b]
    assert out["evidence_score"] == 0.5
    assert retrieve.calls == [a, b, "RAG retriever training DPR query encoder", "RAG retriever training"]
    # The synthesizer was told which part lacks evidence.
    missing_block = captured["prompt"].split("NO supporting evidence")[1].split("Context:")[0]
    assert b in missing_block


def test_follow_up_uses_standalone_question_for_retrieval():
    planner = FakeListChatModel(responses=[
        j(intent="factual",
          standalone_question="Did RoBERTa keep next sentence prediction?",
          subquestions=["Did RoBERTa keep next sentence prediction?"]),
        j(passage=1, quote="RoBERTa removes the NSP loss.", reason="ok"),
    ])
    retrieve = fake_retriever({"Did RoBERTa keep next sentence prediction?":
                               [doc("RoBERTa removes the NSP loss.", "roberta.pdf", 4)]})
    out = run_agent("Did RoBERTa keep the second one?",
                    AgentDeps(planner, FakeListChatModel(responses=["No (roberta.pdf, p.4)."]), retrieve),
                    chat_history=[{"role": "user", "content": "What tasks does BERT use?"},
                                  {"role": "assistant", "content": "MLM and NSP."}])
    assert retrieve.calls == ["Did RoBERTa keep next sentence prediction?"]
    assert out["status"] == "answered"


def test_select_context_round_robin_and_cap():
    state = {
        "subquestions": ["a", "b"],
        "covered": {"a": True, "b": True},
        "evidence": {"a": [doc(f"a{i}", "a.pdf", n=i) for i in range(5)],
                     "b": [doc(f"b{i}", "b.pdf", n=i) for i in range(5)]},
    }
    picked = [d.page_content for d in select_context(state, limit=4)]
    assert picked == ["a0", "b0", "a1", "b1"]


def test_graph_compiles_and_can_be_drawn():
    deps = AgentDeps(FakeListChatModel(responses=["{}"]), FakeListChatModel(responses=["x"]),
                     fake_retriever({}))
    mermaid = build_agent(deps).get_graph().draw_mermaid()
    for node in ["plan_query", "retrieve", "grade_evidence", "rewrite_query", "synthesize",
                 "validate_citations", "finalize"]:
        assert node in mermaid


# ---------------------------------------------------------------------------
# Grader v2: the model proposes a quote, Python verifies it (grader fix)
# ---------------------------------------------------------------------------
PAGE = doc("We employ h = 8 parallel attention layers, or heads. For each of these "
           "we use d_k = d_v = d_model/h = 64.", "attention.pdf", 4)


def test_grader_accepts_a_real_quote_even_with_pdf_spacing_differences():
    llm = FakeListChatModel(responses=[
        j(passage=1, quote="We employ h = 8 parallel   attention layers, or heads.", reason="h=8")])
    grade, fallback = grade_subquestion(llm, "How many attention heads?", [PAGE])
    assert grade.covered and not fallback and grade.quote_match == 1.0


def test_grader_rejects_a_hallucinated_quote():
    # Sounds plausible, but the paper never says it: Python overrules the model.
    llm = FakeListChatModel(responses=[
        j(passage=1, quote="The base Transformer uses 16 attention heads of size 32.", reason="")])
    grade, _ = grade_subquestion(llm, "How many attention heads?", [PAGE])
    assert not grade.covered
    assert grade.reason.startswith("quote not found")


def test_grader_empty_or_tiny_quote_means_not_covered():
    for quote in ["", "heads"]:
        llm = FakeListChatModel(responses=[j(passage=1, quote=quote, reason="none")])
        grade, _ = grade_subquestion(llm, "How many attention heads?", [PAGE])
        assert not grade.covered


def test_grader_checks_every_passage_not_just_the_cited_number():
    other = doc("Unrelated text about GPT.", "gpt.pdf", 1)
    assert verify_quote("For each of these we use d_k = d_v = d_model/h = 64", [other, PAGE]) == 1.0


# ---------------------------------------------------------------------------
# Rewriter drift guard (grader fix)
# ---------------------------------------------------------------------------
def test_key_terms_drop_question_words():
    assert key_terms("How many attention heads does the base Transformer use?") == [
        "attention", "heads", "base", "transformer"]


def test_rewrite_that_loses_the_topic_falls_back_to_keywords():
    llm = FakeListChatModel(responses=[j(query="object retrieval algorithms in CVPR papers")])
    query, fallback = rewrite_query(llm, "How does Contriever differ from other retrievers?",
                                    "prev", "not found")
    assert fallback and query == "contriever differ retrievers"


def test_rewrite_drops_words_the_corpus_never_uses():
    vocab = {"webtext", "dataset", "size", "gb", "papers"}
    llm = FakeListChatModel(responses=[j(query="WebText dataset size GB CITEULike papers")])
    query, fallback = rewrite_query(llm, "What is the size of the WebText dataset?",
                                    "prev", "not found", vocabulary=vocab)
    assert not fallback and query == "WebText dataset size GB papers"


def test_off_corpus_filter_never_removes_the_users_own_words():
    assert drop_off_corpus_words("Mamba CVPR", "How does Mamba compare?", set()) == "Mamba"


# ---------------------------------------------------------------------------
# Step 15: citation validation (accept / repair once / strip or abstain)
# ---------------------------------------------------------------------------
from agents.citation_validator import split_sentences, strip_unsupported, validate_answer

HEADS = doc("The base model uses 8 attention heads of size 64.", "attention.pdf", 4)


def test_split_sentences_keeps_citations_intact():
    text = "BERT masks 15% (bert.pdf, p. 3). Vaswani et al. use 8 heads (a.pdf, p.4).\nDone."
    assert split_sentences(text) == ["BERT masks 15% (bert.pdf, p. 3).",
                                     "Vaswani et al. use 8 heads (a.pdf, p.4).", "Done."]


def test_validator_accepts_supported_claim():
    v = validate_answer("The base model uses 8 attention heads (attention.pdf, p.4).", [HEADS])
    assert v.valid and v.issues == []


def test_validator_rejects_unknown_page_wrong_number_and_unsupported_words():
    v = validate_answer(
        "It uses 8 heads (attention.pdf, p.9). "
        "The base model uses 16 attention heads (attention.pdf, p.4). "
        "Rotary embeddings replace absolute positions everywhere (attention.pdf, p.4).",
        [HEADS])
    problems = [c.problems for c in v.claims]
    assert "not in the context" in problems[0][0]
    assert "16" in problems[1][0]
    assert "words appear" in problems[2][0]
    assert not v.valid


def test_limitation_sentences_are_not_checked():
    v = validate_answer("Heads: 8 (attention.pdf, p.4). The papers do not contain the "
                        "GPT-4 size (attention.pdf, p.4).", [HEADS])
    assert v.valid


def test_strip_unsupported_keeps_good_sentences():
    answer = ("The base model uses 8 attention heads (attention.pdf, p.4). "
              "It was trained on 1.4T tokens (attention.pdf, p.4).")
    v = validate_answer(answer, [HEADS])
    assert strip_unsupported(answer, v) == "The base model uses 8 attention heads (attention.pdf, p.4)."


def _one_subquestion_run(answers):
    planner = FakeListChatModel(responses=[
        j(intent="factual", standalone_question="How many heads?", subquestions=["How many heads?"]),
        j(passage=1, quote="The base model uses 8 attention heads", reason="ok"),
    ])
    retrieve = fake_retriever({"How many heads?": [HEADS]})
    return run_agent("How many heads?", AgentDeps(planner, FakeListChatModel(responses=answers),
                                                  retrieve))


def test_invalid_draft_is_repaired_once_then_accepted():
    out = _one_subquestion_run(["It uses 16 heads (attention.pdf, p.4).",
                                "The base model uses 8 attention heads (attention.pdf, p.4)."])
    assert nodes_run(out)[-5:] == ["synthesize", "validate_citations", "synthesize",
                                   "validate_citations", "finalize"]
    assert out["status"] == "answered" and "8 attention heads" in out["final_answer"]
    assert out["repair_count"] == 1


def test_still_invalid_after_repair_strips_bad_claims_and_marks_partial():
    bad_then_mixed = ["It uses 16 heads (attention.pdf, p.4).",
                      "The base model uses 8 attention heads (attention.pdf, p.4). "
                      "It was trained on 1.4T tokens (attention.pdf, p.4)."]
    out = _one_subquestion_run(bad_then_mixed)
    assert out["status"] == "partial"
    assert out["final_answer"] == "The base model uses 8 attention heads (attention.pdf, p.4)."


def test_nothing_supported_after_repair_abstains():
    out = _one_subquestion_run(["It uses 16 heads (attention.pdf, p.4).",
                                "It uses 12 heads (gpt.pdf, p.2)."])
    assert out["status"] == "abstained" and out["final_answer"] == ABSTAIN_MESSAGE
