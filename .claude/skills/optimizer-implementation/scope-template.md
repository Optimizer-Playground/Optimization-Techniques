# Implementation scope template

Each optimizer that is implemented with this skill gets an `IMPLEMENTATION-SCOPE.md` in its
directory (`postbound_extensions/<optimizer>/IMPLEMENTATION-SCOPE.md`). It is the agreed plan and the
record of decisions; working details (probe results, reference line numbers) live in `NOTES.md` in
the working directory instead. Keep it short enough to read in two minutes.

The README's "Deviations" section and a later `AUDIT-SCOPE.md` are written from this document.

```markdown
# Implementation scope: <Optimizer name>

- **Paper:** <file name>, <venue/year>
- **Reference implementation:** `reference-implementation/`; code path behind the paper's
  results: <entry points, flags>
- **Kind of optimizer:** <cardinality estimator | bound | plan selection | ...>, implementing
  PostBOUND's <interface>
- **Closest existing optimizer in the playground:** <e.g. SafeBound>, which we follow for <structure,
  persistence, ...>
- **Downstream users:** <e.g. FactorJoin will consume the networks and supply join-key binnings>, or none

## Approach in one paragraph

<The agreed summary from phase 1.>

## Building blocks

| # | component | paper / reference | module | owner | status |
| - | --------- | ----------------- | ------ | ----- | ------ |
| 1 | <e.g. discretization> | <§/Alg., reference file> | `_discretize.py` | user | reviewed |
| 2 | <...> | | | Claude | open |

Status: open → in progress → in review → done. Owner: user | Claude | open.

## Out of scope

- <building block>: <reason, see guidelines "Scope"; measured cost if known>

## Interfaces

<The main public types and entry points, and the hooks for downstream users. A few lines each.>

## Deviations from paper and reference

<Each deliberate deviation in one or two sentences, with the reason. Filled as decisions are made.>

- <deviation>: <reason> (decided <YYYY-MM-DD>)

## Decisions

<Choices that are not deviations but should not be rediscussed (e.g. "hand-rolled networks, no PPL
dependency", "Python sort order for string ranges").>

- <decision> (<YYYY-MM-DD>)
```
