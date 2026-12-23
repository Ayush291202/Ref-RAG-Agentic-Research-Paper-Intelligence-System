"""
config.py — every tunable setting for Ref-RAG lives in this ONE file.

WHY A SEPARATE CONFIG MODULE?
-----------------------------
In the original single-file app.py, settings like CHUNK_SIZE or LLM_MODEL sat at
the top of the same file as the UI. That works for one file, but once the code
is split into many modules (ingestion/, retrieval/, generation/ ...), each module
would need its own copy of those numbers, and copies drift apart.

The project plan (section 10, "Engineering practices") says:
    "Keep configuration (top-k, retry count, thresholds, chunk sizes) in one
     config module."

So every other module does `import config` and reads `config.CHUNK_SIZE` etc.
Change a value here and the whole app picks it up.

WHY THIS MATTERS FOR EVALUATION (the "frozen baseline")
-------------------------------------------------------
The plan's most important rule (section 2) is: freeze a working baseline,
record its configuration, and change ONE major factor at a time. If we later
swap the chunker AND the retriever AND the LLM in one go, and the benchmark
score moves, we cannot tell which change caused it.

`BASELINE_CONFIG` at the bottom of this file is a snapshot of system "A"
(the original one-shot RAG). The evaluation script in step 3 will save it next
to the benchmark results, so every number we report says exactly which
settings produced it.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# PROJECT_ROOT is the folder this file lives in. Using an absolute path built
# from __file__ (instead of a relative path like "./chroma_db") means the
# database is found no matter which folder you launch `streamlit run` from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Where Chroma stores its vectors on disk. Unchanged from the original app,
# so an existing knowledge base you already built keeps working.
CHROMA_DIR = os.path.join(PROJECT_ROOT, "chroma_db")

# A Chroma "collection" is like a table inside the database. Keeping the
# original name means your existing indexed papers are still visible.
COLLECTION_NAME = "research_papers"

# ---------------------------------------------------------------------------
# Models (served locally by Ollama)
# ---------------------------------------------------------------------------
# The generation model: reads retrieved context and writes the answer.
# Note: "llama3.2" only ships 1B/3B sizes, so the closest 8B model is 3.1.
LLM_MODEL = "llama3.1:8b"

# The embedding model: turns text into vectors so "similar meaning" becomes
# "nearby points in space".
#
# IMPORTANT (plan, section 2, "Embedding compatibility"): vectors made by one
# embedding model are meaningless to another. If you ever change EMBED_MODEL,
# you must re-embed every paper into a FRESH collection. Never query old
# vectors with a different model.
EMBED_MODEL = "nomic-embed-text"

# ---------------------------------------------------------------------------
# Chunking (baseline strategy: fixed-size characters)
# ---------------------------------------------------------------------------
# Each chunk is ~1000 characters, and neighbouring chunks share 200 characters.
# The overlap means a sentence cut at a chunk boundary still appears whole in
# at least one chunk. Step 5 replaces this with structure-aware chunking, but
# we keep these numbers as the benchmark baseline.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
# How many chunks are handed to the LLM as context, by default.
DEFAULT_TOP_K = 5

# MMR (Maximal Marginal Relevance) first fetches a larger pool of candidates,
# then picks top_k of them that are relevant AND different from each other.
#   fetch_k = max(top_k * MMR_FETCH_MULTIPLIER, MMR_MIN_FETCH_K)
MMR_FETCH_MULTIPLIER = 4
MMR_MIN_FETCH_K = 20

# lambda trades relevance against diversity:
#   1.0 = pure relevance (same as plain similarity search)
#   0.0 = pure diversity
MMR_LAMBDA = 0.5

# Retrieval strategies the app and evaluator offer:
#   Similarity, MMR  -> dense only (the baseline, system A)
#   BM25             -> keyword only (for comparison / ablation)
#   Hybrid           -> dense + BM25 fused with RRF (system B)
#   Hybrid+Rerank    -> the hybrid pool re-ordered by a cross-encoder (step 9)
RETRIEVAL_STRATEGIES = ["Similarity", "MMR", "BM25", "Hybrid", "Hybrid+Rerank"]
DEFAULT_RETRIEVAL_STRATEGY = "MMR"

# ---------------------------------------------------------------------------
# Hybrid retrieval (steps 7-8)
# ---------------------------------------------------------------------------
# Each retriever (dense and BM25) proposes this many candidates before fusion.
# Larger pools give fusion more to choose from, at a small speed cost.
HYBRID_CANDIDATES = 20

# The smoothing constant c in RRF: score = sum 1 / (c + rank).
# 60 is the common default from the original RRF paper; treat it as tunable.
RRF_C = 60

# ---------------------------------------------------------------------------
# Reranking (step 9)
# ---------------------------------------------------------------------------
# Cross-encoder used by "Hybrid+Rerank". Downloaded from Hugging Face on first
# use (~2 GB) and run locally. Swapping models is a one-line change here,
# e.g. "cross-encoder/ms-marco-MiniLM-L-6-v2" (tiny) or "BAAI/bge-reranker-base".
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# Max tokens for one (question + chunk) pair; longer pairs are truncated.
# Our ~1000-character chunks are ~250 tokens, so 512 leaves plenty of room.
RERANK_MAX_LENGTH = 512

# ---------------------------------------------------------------------------
# Agentic graph (steps 11-14, system C)
# ---------------------------------------------------------------------------
# A smaller, faster model for the SHORT structured jobs: planning, grading
# evidence, rewriting queries. The answer itself is still written by LLM_MODEL.
PLANNER_MODEL = "llama3.2:3b"

# Hard limits that keep the agent bounded, cheap and reproducible (plan section 3,
# "Agentic does not mean unconstrained"). Python enforces them, never the LLM.
# Ollama's default context window is 4096 tokens. The largest grader prompt in
# the first agent eval used 3,488 of them; evidence accumulates across retries,
# so we give both models room. (Baseline prompts are far below 4096 tokens, so
# this does not change systems A/B/B+R.)
OLLAMA_NUM_CTX = 8192
# Step 15: citation validation
MAX_CITATION_REPAIRS = 1        # plan: "allow one repair attempt"
CLAIM_SUPPORT_THRESHOLD = 0.5   # share of a cited claim's words that must be in the cited chunk
MAX_SUBQUESTIONS = 4        # planner may split a question into at most this many
MAX_RETRIES = 2             # retrieval retries AFTER the first attempt
AGENT_TOP_K_PER_QUERY = 4   # chunks kept per sub-question per retrieval
MAX_CONTEXT_CHUNKS = 10     # cap on evidence chunks handed to the answer model

# Which retriever the agent's retrieve node uses (any RETRIEVAL_STRATEGIES name).
AGENT_RETRIEVAL_STRATEGY = "Hybrid+Rerank"

# ---------------------------------------------------------------------------
# Ingestion bookkeeping
# ---------------------------------------------------------------------------
# We fingerprint each uploaded PDF with SHA-256 and keep the first N hex
# characters. If the same file is uploaded twice, its fingerprint matches and
# we skip it instead of storing duplicate chunks.
FILE_HASH_LENGTH = 16

# ---------------------------------------------------------------------------
# Evaluation (step 3)
# ---------------------------------------------------------------------------
# The benchmark gets its OWN Chroma folder, separate from the app's, so that
# running an evaluation never mixes benchmark papers into your personal
# knowledge base (and vice versa).
EVAL_CHROMA_DIR = os.path.join(PROJECT_ROOT, "eval_chroma_db")

# Each evaluation run writes its results into a new timestamped folder here.
EVAL_RESULTS_DIR = os.path.join(PROJECT_ROOT, "eval_results")

# Retrieval metrics are reported at these cut-offs (plus the run's top_k).
EVAL_K_VALUES = [1, 3, 5]

# ---------------------------------------------------------------------------
# Frozen baseline snapshot (system "A" in the plan's A/B/C comparison)
# ---------------------------------------------------------------------------
BASELINE_CONFIG = {
    "system": "A - baseline one-shot RAG",
    "llm_model": LLM_MODEL,
    "embed_model": EMBED_MODEL,
    "pdf_parser": "PyMuPDFLoader (langchain_community), one Document per page",
    "chunker": "RecursiveCharacterTextSplitter",
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP,
    "vector_store": "Chroma (persistent)",
    "collection_name": COLLECTION_NAME,
    # Literal values (not the constants above) so this snapshot stays frozen
    # even when new strategies are added to the app.
    "retrieval_strategies": ["Similarity", "MMR"],
    "default_retrieval_strategy": "MMR",
    "default_top_k": DEFAULT_TOP_K,
    "mmr_fetch_multiplier": MMR_FETCH_MULTIPLIER,
    "mmr_min_fetch_k": MMR_MIN_FETCH_K,
    "mmr_lambda": MMR_LAMBDA,
    "generation": "single prompt -> LLM, streamed, no retries",
}


# Snapshot of system "B": identical to A except for retrieval.
# The plan's rule is ONE major change at a time, and this makes it visible.
HYBRID_CONFIG = {
    **BASELINE_CONFIG,
    "system": "B - hybrid retrieval (dense + BM25 + RRF)",
    "retrieval_strategies": ["BM25", "Hybrid"],
    "default_retrieval_strategy": "Hybrid",
    "dense_side": "similarity search (not MMR), top HYBRID_CANDIDATES",
    "bm25": "langchain_community BM25Retriever (rank_bm25 BM25Okapi), custom tokenizer",
    "hybrid_candidates": HYBRID_CANDIDATES,
    "rrf_c": RRF_C,
}


# Snapshot of "B + reranker" (step 9): identical to B plus a cross-encoder.
RERANK_CONFIG = {
    **HYBRID_CONFIG,
    "system": "B+R - hybrid retrieval + cross-encoder reranking",
    "retrieval_strategies": ["Hybrid+Rerank"],
    "default_retrieval_strategy": "Hybrid+Rerank",
    "rerank_model": RERANK_MODEL,
    "rerank_max_length": RERANK_MAX_LENGTH,
    "rerank_pool": "union of dense and BM25 candidates (up to 2 x HYBRID_CANDIDATES)",
}


# Snapshot of system "C": B+R retrieval inside the LangGraph agent loop.
AGENT_CONFIG = {
    **RERANK_CONFIG,
    "system": "C - agentic RAG (LangGraph: plan, retrieve, grade, rewrite/retry, synthesize)",
    "planner_model": PLANNER_MODEL,
    "ollama_num_ctx": OLLAMA_NUM_CTX,
    "grader": "quote-verify-v2",
    "planner_prompt": "v2-no-padding",
    "rewrite_guard": "key-terms+corpus-vocab",
    "answer_model": LLM_MODEL,
    "citation_validation": "step15-v1",
    "max_citation_repairs": MAX_CITATION_REPAIRS,
    "claim_support_threshold": CLAIM_SUPPORT_THRESHOLD,
    "max_subquestions": MAX_SUBQUESTIONS,
    "max_retries": MAX_RETRIES,
    "agent_top_k_per_query": AGENT_TOP_K_PER_QUERY,
    "max_context_chunks": MAX_CONTEXT_CHUNKS,
    "agent_retrieval_strategy": AGENT_RETRIEVAL_STRATEGY,
    "uses_chat_history": True,
}
