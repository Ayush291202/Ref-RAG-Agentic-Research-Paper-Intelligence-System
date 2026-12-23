"""
state.py — the typed "memory" that flows through the agent graph (step 11).

CONCEPT: what is graph state?
-----------------------------
LangGraph runs a set of NODES (plain Python functions). Each node receives the
current state, does one job, and returns ONLY the fields it changed. LangGraph
merges those updates into the state and then decides which node runs next.

    state ──> plan ──> state' ──> retrieve ──> state'' ──> grade ──> ...

Because every decision is based on what's in the state, the state IS the
explanation of what the agent did. Print it and you have the full trace.

WHY A TypedDict?
----------------
The plan (section 4) asks for an explicit, typed, serialisable state. A
TypedDict gives every field a name and a type (so editors and readers know
what exists), while staying an ordinary dict at runtime, which is what
LangGraph passes around.

CONCEPT: reducers (the `Annotated[..., operator.add]` fields)
------------------------------------------------------------
Normally a node's update REPLACES a field. For `trace` we want each node to
APPEND its log entry instead. `Annotated[list, operator.add]` tells LangGraph
"merge updates to this field with +", so `{"trace": [entry]}` adds one entry
without the node having to read and copy the whole list.

Field groups below follow the plan's suggested schema.
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document


class ResearchState(TypedDict, total=False):
    # --- input ------------------------------------------------------------
    question: str                    # the user's latest message, verbatim
    chat_history: list[dict]         # [{"role": "user"|"assistant", "content": str}, ...]
    source_filter: list[str] | None  # papers the user limited the search to

    # --- planning (plan_query node) ---------------------------------------
    intent: str                      # factual | conceptual | comparative | multi_hop | other
    standalone_question: str         # question rewritten to make sense WITHOUT the history
    subquestions: list[str]          # what must be answered (1 = focused question)

    # --- retrieval (retrieve node) ----------------------------------------
    retrieval_queries: dict[str, str]          # subquestion -> search query to run NOW
    query_history: dict[str, list[str]]        # subquestion -> every query tried so far
    evidence: dict[str, list[Document]]        # subquestion -> chunks gathered so far

    # --- grading (grade_evidence node) ------------------------------------
    covered: dict[str, bool]         # subquestion -> does its evidence answer it?
    grade_reasons: dict[str, str]    # subquestion -> the grader's one-line reason
    missing_aspects: list[str]       # subquestions still lacking evidence
    sufficient: bool                 # True when nothing is missing
    evidence_score: float            # share of subquestions covered (0..1)

    # --- loop control (deterministic, enforced in Python) -----------------
    retry_count: int                 # retrieval retries done so far

    # --- citation validation (validate_citations node, step 15) -----------
    citation_valid: bool             # did the latest draft pass the check?
    validation_issues: list[str]     # what failed, in words (also fed back to the repair)
    repair_count: int                # repair attempts used (max config.MAX_CITATION_REPAIRS)

    # --- output -------------------------------------------------------------
    context_docs: list[Document]     # the exact chunks shown to the answer model
    draft_answer: str
    final_answer: str
    status: str                      # answered | partial | abstained

    # --- observability ------------------------------------------------------
    trace: Annotated[list[dict], operator.add]   # one entry appended per node run
