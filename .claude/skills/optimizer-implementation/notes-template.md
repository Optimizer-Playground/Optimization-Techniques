# Working notes template

`~/.claude/claude-scratch/<optimizer>/NOTES.md` is Claude's memory across sessions and restarts.
It is terse and factual, written for a future session that has forgotten everything. Append to it
after every component, decision and experiment. Do not rewrite history; correct wrong entries
explicitly ("superseded 2026-12-03: ...").

```markdown
# <Optimizer> implementation — working notes

Paper text: ~/.claude/claude-scratch/<optimizer>/paper.txt (pdftotext of <paper file>)
Scope document: postbound_extensions/<optimizer>/IMPLEMENTATION-SCOPE.md
Constraints from user: <verbatim, e.g. "no code unless explicitly instructed">

## Paper

- <the approach in bullets; algorithms with their numbers; defaults from the experiments>

## Reference implementation (what it actually does)

- <code path, file:line for each building block; where it departs from the paper; hacks>

## Skeleton state (<date>)

- <what exists in the repository, what is empty>

## <Component or topic> (<date>)

- <what was asked, what was found or built, decisions>
- Probe: experiments/<name>.py (+ .out): <one-line result>; <what was not exercised>
```

Keep probe results as numbers ("p50 1.00, p99 1.03, 1.3 ms/estimate"), not adjectives.
