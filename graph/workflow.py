"""
workflow.py — assemble the nodes and routing into a LangGraph graph.

CONCEPT: StateGraph in four moves
---------------------------------
    graph = StateGraph(ResearchState)        # 1. declare the state schema
    graph.add_node("plan_query", fn)         # 2. register each step
    graph.add_edge("plan_query", "retrieve") # 3a. fixed transitions
    graph.add_conditional_edges(             # 3b. decided transitions
        "grade_evidence", route_after_grading,
        {"synthesize": ..., "rewrite_query": ..., "finalize": ...})
    app = graph.compile()                    # 4. validate + build a runnable

`app.invoke(initial_state)` then runs nodes until it reaches END and returns
the final state. Because the graph is compiled up front, LangGraph checks that
every edge points at a real node, and it can draw the graph for you:
    print(build_agent(deps).get_graph().draw_mermaid())

TIMING
------
`timed()` wraps every node so its trace entry also records how long it took.
That gives per-node latency for free (plan section 10: "Log graph node,
duration, tool, input summary, output summary and error state").
"""

import time
from functools import partial

from langgraph.graph import END, START, StateGraph

import config
from graph import nodes
from graph.routing import route_after_grading, route_after_validation
from graph.state import ResearchState
from retrieval.router import build_retriever


def timed(name: str, fn, deps):
    """Run node `fn` with `deps`, adding the elapsed seconds to its trace entry."""
    def wrapper(state: ResearchState) -> dict:
        t0 = time.perf_counter()
        update = fn(state, deps)
        for entry in update.get("trace", []):
            entry["seconds"] = round(time.perf_counter() - t0, 2)
        return update
    wrapper.__name__ = name
    return wrapper


def build_agent(deps: nodes.AgentDeps):
    """Build and compile the agent graph around the given tools."""
    g = StateGraph(ResearchState)
    for name, fn in [
        ("plan_query", nodes.plan_query),
        ("retrieve", nodes.retrieve),
        ("grade_evidence", nodes.grade_evidence),
        ("rewrite_query", nodes.rewrite_queries),
        ("synthesize", nodes.synthesize),
        ("validate_citations", nodes.validate_citations),
        ("finalize", nodes.finalize),
    ]:
        g.add_node(name, timed(name, fn, deps))

    g.add_edge(START, "plan_query")
    g.add_edge("plan_query", "retrieve")
    g.add_edge("retrieve", "grade_evidence")
    g.add_conditional_edges(
        "grade_evidence",
        route_after_grading,
        {"synthesize": "synthesize", "rewrite_query": "rewrite_query", "finalize": "finalize"},
    )
    g.add_edge("rewrite_query", "retrieve")  # the loop back
    g.add_edge("synthesize", "validate_citations")
    g.add_conditional_edges(                 # step 15: accept / repair once / give up
        "validate_citations",
        route_after_validation,
        {"finalize": "finalize", "synthesize": "synthesize"},
    )
    g.add_edge("finalize", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Real dependencies (Ollama + Chroma). Imported lazily so tests never need them.
# ---------------------------------------------------------------------------
def make_retrieve_fn(vectorstore, strategy: str = config.AGENT_RETRIEVAL_STRATEGY,
                     top_k: int = config.AGENT_TOP_K_PER_QUERY) -> nodes.RetrieveFn:
    def retrieve_fn(query, source_filter):
        return build_retriever(vectorstore, top_k, source_filter, strategy).invoke(query)
    return retrieve_fn


def build_vocabulary(vectorstore) -> set[str]:
    """Every BM25 token that occurs in the indexed chunks (for the rewrite guard)."""
    from retrieval.bm25_retriever import load_all_chunks, tokenize

    vocab: set[str] = set()
    for d in load_all_chunks(vectorstore):
        vocab.update(tokenize(d.page_content))
    return vocab


def default_deps(vectorstore) -> nodes.AgentDeps:
    from agents.llm_utils import get_planner_llm
    from generation.baseline_chain import get_llm

    return nodes.AgentDeps(planner_llm=get_planner_llm(), answer_llm=get_llm(),
                           retrieve_fn=make_retrieve_fn(vectorstore),
                           vocabulary=build_vocabulary(vectorstore))


def run_agent(question: str, deps: nodes.AgentDeps, chat_history: list[dict] | None = None,
              source_filter: list[str] | None = None) -> dict:
    """Run the agent once and return its final state (answer, status, trace, docs)."""
    agent = build_agent(deps)
    # recursion_limit is LangGraph's own safety net on total steps. Our retry
    # cap ends the loop long before this; it only guards against bugs.
    return agent.invoke(
        {"question": question, "chat_history": chat_history or [],
         "source_filter": source_filter, "trace": []},
        config={"recursion_limit": 25},
    )
