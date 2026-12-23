# Step 15: citation validation and abstention hardening

## Why

The answer model is *asked* to cite "(paper.pdf, p.4)" after every claim.
Asking is not checking. Until now, citations were only measured afterwards by
the evaluation. The plan wants the agent itself to check them before it
answers: **accept / repair once / abstain** ("Citation validator checks
source/page/chunk references and performs a support check before returning
the answer").

## The new graph tail

```
synthesize → validate_citations ──valid────────────────────→ finalize
                 │
                 ├─invalid, repair left → synthesize (told what failed) → validate_citations
                 └─invalid, repair used → finalize: drop failing sentences;
                                          nothing supported left → abstain
```

| File | What |
|---|---|
| `agents/citation_validator.py` | `validate_answer`, `strip_unsupported`: the checks, plain Python |
| `graph/nodes.py` | `validate_citations` node; `synthesize` re-runs with feedback; `finalize` strips |
| `graph/routing.py` | `route_after_validation` |
| `agents/synthesizer.py` | `REPAIR_FEEDBACK` added to the prompt on the repair |
| `config.py` | `MAX_CITATION_REPAIRS = 1`, `CLAIM_SUPPORT_THRESHOLD = 0.5` |

## What "valid" means (all deterministic, no extra model)

The answer is split into sentences. Every sentence that carries a citation is
a **claim** and must pass:

1. **Metadata:** each cited (file, page) is one of the chunks the model was
   shown. A citation to anything else is an invented reference.
2. **Numbers:** every number in the claim ("52K", "15%", "1.0T") appears in the
   cited chunk. A wrong number is the most damaging kind of error.
3. **Words:** at least 50% of the claim's content words (crude stems) appear in
   the cited chunk.

Sentences that state a limitation ("the papers do not contain...") are not
claims. Uncited connective sentences are counted, not rejected. The whole
answer is valid when no claim fails and at least one claim is cited and
supported.

**What it cannot do:** this is a lexical check. It catches invented pages,
wrong papers and wrong numbers, but it cannot prove that a paraphrase means
the same thing. The plan says so too: "No promise of perfect citation
correctness. Build checks and measure errors." That is why the evaluation
keeps measuring citation precision independently.

## Why "repair once, then strip"

* One repair is cheap (a single extra 8B call) and often enough: the model is
  told exactly which claim failed and why.
* Repairing in a loop could run forever, and each pass costs about 30 s, so
  the limit is a rule in Python (`MAX_CITATION_REPAIRS`).
* If the repair still fails, the agent does not throw away the good parts. It
  **removes only the failing sentences** and returns the rest as `partial`.
  When nothing supported remains, it abstains. That is the "abstention
  hardening": no unsupported claim reaches the user.

## Seeing it

* App (Agent mode): the caption shows "citations checked ✓", "after 1
  repair" or "unsupported claims removed". The Workflow panel lists the
  issues found.
* Trace: a `validate_citations` entry with `valid`, `issues`,
  `n_cited_claims` and `repair`, and `stripped_claims` on `finalize`.
* Evaluation: the agent block adds `citation_repairs` and
  `answers_with_stripped_claims`.
* Tests: `tests/test_agent.py` includes accept, repair-then-accept,
  strip-to-partial and strip-to-abstain paths with mocked models.
