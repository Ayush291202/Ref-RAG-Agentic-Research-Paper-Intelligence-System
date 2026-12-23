"""
app.py — the Streamlit user interface for Ref-RAG (baseline, system "A").

Setup (one-time, on your machine):
    1. Install Ollama: https://ollama.com
    2. Pull the models used here:
         ollama pull llama3.1:8b        # generation model
         ollama pull nomic-embed-text   # embedding model
    3. pip install -r requirements.txt
    4. Run (from this folder):  streamlit run app.py

WHAT CHANGED IN STEP 1 (and what did NOT)
-----------------------------------------
Behaviour is the same as the original single-file app: same models, same
chunking, same retrieval options, same prompt, same UI. The only change is
WHERE the code lives. This file is now just the UI; the real work is done by:

    config.py                      all settings
    ingestion/pipeline.py          PDF -> chunks -> Chroma
    retrieval/vectorstore.py       open / inspect / clear Chroma
    retrieval/router.py            picks Similarity / MMR / BM25 / Hybrid
    retrieval/dense_retriever.py   Similarity or MMR search
    retrieval/hybrid_retriever.py  dense + BM25 + RRF (added in step 7)
    retrieval/reranker.py          cross-encoder reranking (added in step 9)
    graph/workflow.py              the LangGraph agent, "Agent mode" (step 11+)
    generation/baseline_chain.py   retrieve -> prompt -> LLM

CONCEPT: how Streamlit runs
---------------------------
Streamlit re-executes this whole script top-to-bottom on EVERY interaction
(each click, each chat message). Anything that must survive between reruns
lives in `st.session_state` (here: the chat history), and expensive objects
(the Chroma store, the LLM client) are cached in their modules so the rerun
does not rebuild them.
"""

import streamlit as st

import config
from generation.baseline_chain import build_rag_chain, unique_sources
from ingestion import ingest_pdf
from retrieval.router import build_retriever
from retrieval.vectorstore import (
    clear_knowledge_base,
    get_chunk_count,
    get_indexed_hashes,
    get_indexed_sources,
    get_vectorstore,
    reset_cached_vectorstore,
)


# ---------------------------------------------------------------------------
# Small UI-side wrappers
# The retrieval module raises errors normally; the UI turns them into a red
# message box instead of crashing the page (same as the original app).
# ---------------------------------------------------------------------------
def safe_chunk_count() -> int:
    try:
        return get_chunk_count(get_vectorstore())
    except Exception as e:
        st.error(f"Could not read the knowledge base: {e}")
        return 0


def safe_sources() -> list[str]:
    try:
        return get_indexed_sources(get_vectorstore())
    except Exception as e:
        st.error(f"Could not read the knowledge base: {e}")
        return []


def safe_hashes() -> set[str]:
    try:
        return get_indexed_hashes(get_vectorstore())
    except Exception as e:
        st.error(f"Could not read the knowledge base: {e}")
        return set()


# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Research Paper Assistant", layout="wide")
st.title("Research Paper Assistant — RAG")
st.caption(
    f"LLM: {config.LLM_MODEL}  •  Embeddings: {config.EMBED_MODEL}  •  "
    "Vector store: ChromaDB"
)

# Chat history persists across reruns in session_state.
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Sidebar: upload, knowledge-base status, filters, retrieval settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Upload Papers")
    uploaded_files = st.file_uploader(
        "Upload PDF(s)", type=["pdf"], accept_multiple_files=True
    )
    if uploaded_files and st.button("Ingest into knowledge base"):
        existing_hashes = safe_hashes()
        ok, duplicates, empty, errors = 0, 0, 0, []
        total_chunks = 0
        with st.spinner("Loading, chunking, and embedding..."):
            for f in uploaded_files:
                # getvalue() returns the uploaded file's full bytes.
                result = ingest_pdf(
                    f.getvalue(), f.name, existing_hashes, get_vectorstore()
                )
                if result.status == "ok":
                    ok += 1
                    total_chunks += result.chunks
                    # Refresh the hash set so a duplicate LATER in this same
                    # batch is also caught.
                    existing_hashes = safe_hashes()
                elif result.status == "duplicate":
                    duplicates += 1
                elif result.status == "empty":
                    empty += 1
                else:
                    errors.append((f.name, result.error))

        if ok:
            st.success(f"Ingested {ok} file(s), {total_chunks} chunks total.")
        if duplicates:
            st.info(
                f"Skipped {duplicates} duplicate file(s) already in the knowledge base."
            )
        if empty:
            st.warning(f"{empty} file(s) had no extractable text and were skipped.")
        for name, err in errors:
            st.error(f"Failed to ingest {name}: {err}")

    st.divider()
    st.metric("Chunks in knowledge base", safe_chunk_count())
    if st.button("Clear knowledge base"):
        try:
            clear_knowledge_base(get_vectorstore())
            # The cached store now points at a deleted collection; drop it so
            # the next rerun opens a fresh, empty one.
            reset_cached_vectorstore()
            st.success("Knowledge base cleared.")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to clear knowledge base: {e}")

    st.divider()
    st.subheader("Filter by document")
    all_sources = safe_sources()
    selected_sources = st.multiselect(
        "Limit search to specific paper(s)",
        options=all_sources,
        default=all_sources,
        help="Leave all selected to search across every uploaded paper.",
    )

    st.divider()
    retrieval_type = st.selectbox(
        "Retrieval Strategy",
        config.RETRIEVAL_STRATEGIES,
        index=config.RETRIEVAL_STRATEGIES.index(config.DEFAULT_RETRIEVAL_STRATEGY),
        help="Similarity: plain nearest neighbours by meaning. "
        "MMR: relevance balanced with diversity. "
        "BM25: keyword matching. "
        "Hybrid: dense + BM25 merged with Reciprocal Rank Fusion. "
        "Hybrid+Rerank: Hybrid, then a cross-encoder re-orders the candidates "
        "(slower; downloads a ~2 GB model on first use).",
    )
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, config.DEFAULT_TOP_K)

    st.divider()
    # Step 11+: the agentic workflow (system C). It ignores the two settings
    # above: the agent picks its own queries and uses AGENT_RETRIEVAL_STRATEGY.
    agent_mode = st.toggle(
        "Agent mode (plan, grade evidence, retry)",
        value=False,
        help=f"Plans the question, splits comparisons into sub-questions, checks the "
        f"evidence and retries up to {config.MAX_RETRIES} times. Slower: several LLM "
        f"calls per question ({config.PLANNER_MODEL} for planning and grading).",
    )

# ---------------------------------------------------------------------------
# Answering: standard RAG (systems A/B) or the agent (system C)
# ---------------------------------------------------------------------------
GENERIC_ERROR = (
    "Something went wrong while answering your question. "
    "Make sure Ollama is running and the models are pulled."
)


def show_retrieval_trace(docs) -> None:
    """Hybrid/BM25/Rerank only: show which retriever found each chunk."""
    if any("rrf_score" in d.metadata for d in docs):
        with st.expander("Retrieval trace"):
            st.table([
                {"source": d.metadata.get("source"),
                 "page": d.metadata.get("page"),
                 "dense rank": d.metadata.get("dense_rank"),
                 "BM25 rank": d.metadata.get("bm25_rank"),
                 "RRF score": d.metadata.get("rrf_score"),
                 "pool rank": d.metadata.get("pool_rank"),
                 "rerank score": d.metadata.get("rerank_score")}
                for d in docs
            ])


def run_standard_ui(query: str, source_filter, top_k: int, retrieval_type: str) -> str:
    """One-shot RAG: retrieve once, stream the answer (systems A and B)."""
    try:
        retriever = build_retriever(get_vectorstore(), top_k, source_filter, retrieval_type)
        chain = build_rag_chain(retriever)

        # Stream tokens into a placeholder so the answer appears live.
        placeholder = st.empty()
        full_response = ""
        for token in chain.stream(query):
            full_response += token
            placeholder.markdown(full_response + "▌")
        placeholder.markdown(full_response)

        # Same as the original: retrieve again to list the sources.
        # (Retrieval is deterministic for the same query and settings,
        # so this returns the chunks the chain used.)
        docs = retriever.invoke(query)
        with st.expander("Sources"):
            for source, page in unique_sources(docs):
                st.write(f"- {source} (page {page})")
        show_retrieval_trace(docs)
        return full_response
    except Exception as e:
        st.error(f"{GENERIC_ERROR}\n\nDetails: {e}")
        return GENERIC_ERROR


def run_agent_ui(query: str, source_filter) -> str:
    """Agentic RAG (system C): plan, retrieve, grade, retry, then answer.

    The agent receives the earlier chat turns, so follow-up questions work.
    The "Workflow" panel is the plan's debug view: you can see every decision.
    """
    from graph.workflow import default_deps, run_agent  # lazy: needs langgraph

    # Every message before the one just added is history.
    history = st.session_state.messages[:-1]
    try:
        with st.spinner("Planning, retrieving and checking evidence..."):
            out = run_agent(query, default_deps(get_vectorstore()),
                            chat_history=history, source_filter=source_filter)
    except Exception as e:
        st.error(f"{GENERIC_ERROR}\n\nDetails: {e}")
        return GENERIC_ERROR

    answer = out["final_answer"]
    st.markdown(answer)
    badge = {"answered": "✅ answered", "partial": "⚠️ partly answered",
             "abstained": "⛔ not enough evidence"}.get(out["status"], out["status"])
    cite = {True: "citations checked ✓", False: "unsupported claims removed",
            None: "citations: n/a"}[out.get("citation_valid")]
    st.caption(f"{badge} • retries: {out.get('retry_count', 0)} • "
               f"evidence coverage: {out.get('evidence_score', 0):.0%} • {cite}"
               + (" (after 1 repair)" if out.get("repair_count") else ""))

    with st.expander("Workflow"):
        st.write(f"**Intent:** {out.get('intent')}")
        st.write(f"**Standalone question:** {out.get('standalone_question')}")
        for sq in out.get("subquestions", []):
            mark = "✅" if out.get("covered", {}).get(sq) else "❌"
            tried = " → ".join(out.get("query_history", {}).get(sq, []))
            st.write(f"{mark} {sq}  \n  _queries tried:_ {tried}")
        if out.get("validation_issues"):   # step 15: what the citation check found
            st.write("**Citation check issues:**")
            for issue in out["validation_issues"]:
                st.write(f"- {issue}")
        st.json(out.get("trace", []), expanded=False)
    docs = out.get("context_docs", [])
    with st.expander("Sources"):
        for source, page in unique_sources(docs):
            st.write(f"- {source} (page {page})")
    show_retrieval_trace(docs)
    return answer


# ---------------------------------------------------------------------------
# Main panel: chat
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a question about your uploaded papers...")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        if safe_chunk_count() == 0:
            answer = (
                "No documents in the knowledge base yet. "
                "Please upload and ingest a PDF first."
            )
            st.markdown(answer)
        elif not selected_sources:
            answer = (
                "No documents selected for search. "
                "Please select at least one paper in the sidebar."
            )
            st.markdown(answer)
        else:
            # Only filter when the user deselected something; filtering on
            # "all papers" would be pointless work.
            source_filter = (
                selected_sources if len(selected_sources) < len(all_sources) else None
            )
            if agent_mode:
                answer = run_agent_ui(query, source_filter)
            else:
                answer = run_standard_ui(query, source_filter, top_k, retrieval_type)

    st.session_state.messages.append({"role": "assistant", "content": answer})

