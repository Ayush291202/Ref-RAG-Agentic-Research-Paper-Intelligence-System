"""
citation_validator.py — check the answer's citations BEFORE it is returned (step 15).

WHY
---
The answer model is asked to cite "(paper.pdf, p.4)" after every claim, but
asking is not checking. The evaluation already MEASURED citation precision
after the fact; the plan (section "Citation validation") wants the agent to
CHECK it itself and react: "accept / repair once / abstain".

WHAT IS CHECKED (deterministic, no extra model)
-----------------------------------------------
The answer is split into sentences ("claims"). For every claim that carries
citations:

  1. METADATA: each cited (file, page) must be one of the chunks the model was
     actually shown (same 0-based/1-based page tolerance as the evaluation).
     A citation to a paper or page it never saw is an invented reference.
  2. SUPPORT: the cited chunks must back the claim:
       * every NUMBER in the claim ("52K", "15%", "1.0T") must occur in the
         cited chunk text; a wrong number is the most harmful error, and
       * at least CLAIM_SUPPORT_THRESHOLD of the claim's content words must
         occur there (crude stems, as in the grader).
     This is a lexical check: it catches invented numbers and citations to the
     wrong page/paper, but it cannot prove that a paraphrase is faithful. The
     plan says so too: "No promise of perfect citation correctness. Build
     checks and measure errors."

Sentences that only say the papers lack information ("... does not contain
...") are not claims and are skipped. Uncited sentences are counted but not
rejected: connective sentences ("Here is a comparison:") carry no claim.

WHAT HAPPENS WITH THE RESULT (graph/routing.py)
-----------------------------------------------
    valid                       -> finalize
    invalid, no repair yet      -> synthesize again, told exactly what was wrong
    still invalid after repair  -> finalize REMOVES the failing sentences;
                                   if no supported claim remains -> abstain
"""

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document

import config
from agents.query_rewriter import key_terms
from evaluation.answer_metrics import ABSTAIN_PATTERNS, CITATION_RE
from text_utils import dehyphenate, normalize

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*\s*[kmbt%]?\b", re.IGNORECASE)
# A sentence end is ". ", "! ", "? " or a newline, but not the dot in "p. 4",
# "pp. 3", "et al." or a file name like "bert.pdf" (no space after the dot).
SENTENCE_END_RE = re.compile(r"(?<!\bp)(?<!\bpp)(?<!\bet al)[.!?](?=\s)|\n+")


@dataclass
class Claim:
    text: str
    citations: list[tuple[str, int]]
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass
class Validation:
    claims: list[Claim]
    n_cited: int            # claims with at least one citation
    n_uncited: int          # sentences without any citation (not rejected)

    @property
    def issues(self) -> list[str]:
        return [f'"{c.text[:120]}": {"; ".join(c.problems)}' for c in self.claims if c.problems]

    @property
    def valid(self) -> bool:
        # Valid = no failing claim AND at least one supported, cited claim.
        return not self.issues and any(c.citations and c.ok for c in self.claims)


def split_sentences(answer: str) -> list[str]:
    parts, start = [], 0
    for m in SENTENCE_END_RE.finditer(answer):
        parts.append(answer[start:m.end()].strip())
        start = m.end()
    parts.append(answer[start:].strip())
    return [p for p in parts if p]


def is_limitation(sentence: str) -> bool:
    """A sentence saying the papers lack something is not a factual claim."""
    s = normalize(sentence).replace("’", "'")
    return any(p in s for p in ABSTAIN_PATTERNS) or "does not contain" in s or \
        "do not contain" in s or "not mentioned" in s


def _shown_pages(docs: list[Document]) -> dict[str, dict[int, list[Document]]]:
    shown: dict[str, dict[int, list[Document]]] = {}
    for d in docs:
        page = d.metadata.get("page")
        if isinstance(page, int):
            for p in (page, page + 1):   # 0-based shown, model may "correct" to 1-based
                shown.setdefault(d.metadata.get("source"), {}).setdefault(p, []).append(d)
    return shown


def _numbers(text: str) -> list[str]:
    return [re.sub(r"\s+", "", n.lower()) for n in NUMBER_RE.findall(text)]


def check_claim(claim: Claim, shown) -> None:
    """Fill claim.problems (empty = the claim passes)."""
    cited_docs: list[Document] = []
    for f, p in claim.citations:
        docs = shown.get(f, {}).get(p)
        if docs is None:
            claim.problems.append(f"cites ({f}, p.{p}), which was not in the context")
        else:
            cited_docs.extend(docs)
    if not cited_docs:
        return
    # Remove the citations themselves before looking at the claim's content.
    body = CITATION_RE.sub(" ", claim.text)
    evidence = dehyphenate(normalize(" ".join(d.page_content for d in cited_docs)))
    squashed_evidence = evidence.replace(" ", "")
    missing_numbers = [n for n in _numbers(body) if n not in squashed_evidence]
    if missing_numbers:
        claim.problems.append(f"number(s) {', '.join(missing_numbers)} not in the cited text")
    terms = [t for t in key_terms(dehyphenate(normalize(body)))
             if not t[0].isdigit() and len(t) >= 3]   # "no", "vs": no content
    if terms:
        stem = lambda t: t[: max(4, min(5, len(t) - 2))]   # same crude stems as the grader
        share = sum(stem(t) in evidence for t in terms) / len(terms)
        if share < config.CLAIM_SUPPORT_THRESHOLD:
            claim.problems.append(f"only {share:.0%} of its words appear in the cited text")


def validate_answer(answer: str, context_docs: list[Document]) -> Validation:
    shown = _shown_pages(context_docs)
    claims, n_uncited = [], 0
    for sentence in split_sentences(answer):
        cites = [(m.group(1).strip(), int(m.group(2))) for m in CITATION_RE.finditer(sentence)]
        if not cites:
            n_uncited += 1
            continue
        claim = Claim(sentence, cites)
        if not is_limitation(sentence):
            check_claim(claim, shown)
        claims.append(claim)
    return Validation(claims, n_cited=len(claims), n_uncited=n_uncited)


def strip_unsupported(answer: str, validation: Validation) -> str:
    """Drop every sentence whose claim failed; keep everything else in order."""
    bad = {c.text for c in validation.claims if c.problems}
    kept = [s for s in split_sentences(answer) if s not in bad]
    return " ".join(kept).strip()
