"""
routing.py — the decisions BETWEEN nodes, in plain Python.

This is where "agentic" lives. After grading, the NEXT step depends on the
evidence state, not on a fixed script:

    evidence sufficient?                      -> synthesize
    else, retries left (< MAX_RETRIES)?       -> rewrite the missing queries, retrieve again
    else, at least one sub-question covered?  -> synthesize, flagging the missing parts
    else                                      -> finalize with an abstention

Why plain Python and not "ask the LLM what to do next"? Retry limits, budgets
and thresholds are rules, not judgement calls. Python enforces them exactly
every time, so the loop can NEVER run forever, and every route is easy to test
(plan section 4: "Use ordinary Python logic for retry limits ... and routing
thresholds").
"""

import config
from graph.state import ResearchState


def route_after_grading(state: ResearchState, max_retries: int = config.MAX_RETRIES) -> str:
    if state.get("sufficient"):
        return "synthesize"
    if state.get("retry_count", 0) < max_retries:
        return "rewrite_query"
    if any(state.get("covered", {}).values()):
        return "synthesize"
    return "finalize"


def route_after_validation(state: ResearchState) -> str:
    """Step 15: accept / repair once / give up.

        citation_valid                       -> finalize (accept)
        invalid, and a repair was granted    -> synthesize again with the issues
        invalid, repair already used         -> finalize (strips failing claims or abstains)

    validate_citations decides whether a repair is still allowed (it counts
    them against config.MAX_CITATION_REPAIRS) and records it as
    "repair": True in its trace entry, so this function stays a pure lookup.
    """
    if state.get("citation_valid", True):
        return "finalize"
    last = state["trace"][-1] if state.get("trace") else {}
    return "synthesize" if last.get("repair") else "finalize"
