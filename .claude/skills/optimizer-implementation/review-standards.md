# Reviewing a component

A review answers two questions about the code the user wrote: **is the logic sound**, and **does it
match the paper and the reference implementation**. It is not a style review; mention style only if
the user asks or if there are egregious issues.

## How to review

1. Read the component and everything it calls, then the corresponding reference code. Note the
   `file:line` of both.
2. **Replay the code on concrete inputs.** Write a probe in `experiments/` that runs the user's code
   (or its NumPy core, copied verbatim when the code cannot run yet) on small synthetic inputs
   chosen to hit the edge cases: uniform and skewed (Zipf) distributions, NULLs (also NULL-heavy columns),
   a single distinct value, values outside the observed range, strings, dates, duplicates at bin
   boundaries. Compare with an independent oracle: brute force, `pandas`, or the reference function
   on the same input. Keep the output next to the script (`.out`).
3. Check the component's assumptions about its neighbours: types coming from the database
   (`integer` vs `int4` vs `decimal(p,s)`, `NULLS LAST`), units, the order of results, and what happens at
   training time vs. at estimation time.

## How to report

Number the findings so the user can refer to them ("fixed all but 5"). Group them as:

- **Confirmed bugs**: each with a one-line claim, the mechanism, and a concrete wrong value from the probe
  (e.g. "uniform 1..1000: edges are 2..122 and 1000, the last bin holds 87.8% of the rows").
  Label each one _measured_ (probe) or _by inspection_ (with a trace).
- **Departures from the reference/paper**: what differs, and whether it matters. Say which side
  is better when that is clear, without pushing for the change. Mention the guideline that applies.
- **Matches the reference**: a short list of what was verified to be the same. It records what
  does not need checking again.
- **Open decisions** for the user, each with a recommendation.

Suspicions that were not confirmed are either investigated further or listed as unconfirmed, never
as bugs. Keep the review proportional: minor points take one line.

After the user fixes the findings, review again (a second round is normal) and only discuss the
findings that are still open and anything new. Findings the user deliberately kept are recorded and
not raised again.
