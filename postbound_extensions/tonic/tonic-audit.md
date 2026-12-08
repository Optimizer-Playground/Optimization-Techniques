# Audit Prompt

> Please perform an audit of our implementation of the TONIC algorithm.
>
> The algorithm is implemented in the [@/home/rico/Development/Optimization-Techniques/postbound_extensions/tonic/](file:///home/rico/Development/Optimization-Techniques/postbound_extensions/tonic/) directory. Its README provides a high-level description and outlines important non-goals of the implementation, including features that have deliberately not been implemented. **Those should not be part of the audit.**
> In the directory, you will also find the original paper that described SafeBound ([@TONIC-Paper.pdf](file:///home/rico/Development/Optimization-Techniques/postbound_extensions/tonic/TONIC-Paper.pdf)) and the original reference implementation that was published alongside the paper ([@/home/rico/Development/Optimization-Techniques/postbound_extensions/tonic/reference-implementation/](file:///home/rico/Development/Optimization-Techniques/postbound_extensions/tonic/reference-implementation/)).
>
> The audit should focus on the logical correctness of:
>
> - the construction of the plan synopsis
> - the integration of bushy plans into the synopsis
> - the maintenance of the operator evaluations within each QEP node
> - the generation of the final recommendation
> - any other aspects that you consider important
>
> Focus the audit on larger deviations from the original paper (or the reference implementation), as well as subtle inconsistencies that turn out to have a large impact. Minor discrepancies should not be analyzed in detail. **Pay special attention to issues that might lead to different upper bounds being calculated.**
>
> Should the original paper and the reference implementation disagree on certain parts of the algorithm, describe the discrepancy and its impact on our implementation.
>
> Use the Stats database and workload or the IMDB database and JOB workload if you need to compare any real measurements. The original paper contains some benchmark results.
> To connect to the relevant Postgres instances, use `.pg-connect-stats.toml` or `.pg-connect-imdb.toml`.
>
> It is very important for the audit to be thorough. So take your time and investigate any potential problems deeply.

# Claude Response

TONIC computes no upper bounds; the prompt wording was carried over from the SafeBound audit. I read "different upper bounds" as **different operator recommendations** and concentrated on those.

The implementation, as checked in, does not run the TONIC algorithm. Two structural defects decide the outcome:

1. **Only the executed operator is ever costed (issue 1).** The paper and the reference cost _every_ operator alternative of every join after each query. Our synopsis only stores the cost of the operator that ran. It can therefore never recommend an operator it hasn't seen executed at that prefix. In a trie fed with native plans, it just replays the native choices. The decayed sums also compare operators observed different numbers of times, which systematically favours the _less_ frequently executed operator.
2. **Prefixes are keyed on physical inner/outer orientation (issue 2).** Every join whose inner input is an intermediate becomes a sub-query node. Postgres and UES both put the smaller input on the inner (hash build) side. So a logically linear join order is shredded into nested sub-queries, keyed by the _last_ table joined, and prefix sharing — the generalisation mechanism of TONIC — collapses.

Further defects: the filter-aware QEP-S is identical to the plain one (issue 3). Persisting a model crashes, and even with the serialisation patched, a filter-aware model reloads as empty (issue 4). Recommending mutates a frozen model (issue 6).

I didn't modify the repository. All probes are scratch scripts in `/tmp/tonicaudit/scripts/`; data and logs are in `/tmp/tonicaudit/data/`.

## Results

### Structure: share of joins whose prefix is found in the synopsis

These numbers use our unmodified classes for "ours". The orientation-free trie is a re-implementation keyed on the logical join order, as in the paper and reference.

| scenario                                                                         | Stats: ours | Stats: orientation-free | JOB: ours | JOB: orientation-free |
| -------------------------------------------------------------------------------- | ----------- | ----------------------- | --------- | --------------------- |
| leave-one-out, UES join orders for training and lookup                           | 66 %        | 87 %                    | 73 %      | 81 %                  |
| README workflow: train on native plans, look up UES orders of the _same_ queries | **26 %**    | 71 %                    | **3 %**   | 29 %                  |

The paper's Fig. 11b reports that after 40 % of JOB, about 90 % of queries match a prefix covering at least the first two joins.

| training fraction (JOB, UES orders) | ≥ 2 joins matched: ours | ≥ 2 joins matched: orientation-free |
| ----------------------------------- | ----------------------- | ----------------------------------- |
| 10 %                                | 22 %                    | 43 %                                |
| 20 %                                | 42 %                    | 67 %                                |
| 40 %                                | 68 %                    | **87 %** (paper: ≈ 90 %)            |
| 80 %                                | 93 %                    | 97 %                                |

Synopsis size after one pass over JOB with native Postgres join orders: ours has 1 811 nodes, the orientation-free trie 531. The paper reports 437 plain QEP-S nodes for JOB on Postgres 12.4.

### Recommendations: workload simulation on Stats under cost model 1

This is the paper's "costmodel 1": the Postgres cost model fed with exact cardinalities. 145 of 146 queries ran (one cardinality count timed out), in 3 random orders, with γ = 0.8 and the plain QEP-S. Pass 1 starts from an empty synopsis; pass 2 re-runs the workload against the frozen synopsis.

| variant                                       | pass 1: joins with a recommendation | pass 2: plan cost differs from paper-faithful |
| --------------------------------------------- | ----------------------------------- | --------------------------------------------- |
| **ours (unmodified code)**                    | 46.8 %                              | **176 / 435 query runs (40 %)**               |
| ours + all alternatives costed (fix 1 only)   | 46.8 %                              | –                                             |
| ours + orientation-free prefixes (fix 2 only) | 72.8 %                              | –                                             |
| paper-faithful (fix 1 + fix 2)                | 72.8 %                              | –                                             |

On the runs where they differ, ours ÷ paper-faithful cost ranges from 0.28× to 14×, with a geometric mean of 0.90×.

On Stats, the native Postgres operators are already within 0.6 % of the per-query optimum under this cost model. So no TONIC variant can gain much here. The plain QEP-S also transplants operator choices across queries with different filters, which on this workload makes even the paper-faithful variant slightly worse than native (geometric mean 1.12× vs 1.01× optimal in pass 2). That is a property of the algorithm, not of our code.

The point of this table is that our implementation **computes different recommendations from the paper's algorithm in roughly 40 % of queries**. They are not better recommendations: ours deviates less from native only because it mostly replays native choices. Measured runtimes (next section) reverse the cost-model picture.

### Runtime on Postgres: the queries where ours and paper-faithful disagree

This run uses seed 1, pass 2 (frozen synopsis): 54 queries. Each plan was run warm, best of 2 after a warm-up, with no parallelism and a 120 s timeout. All plans use the same UES join order and differ only in join operators.

| plans                         | native  | ours    | paper-faithful |
| ----------------------------- | ------- | ------- | -------------- |
| 49 queries where all finished | 322.0 s | 318.5 s | **186.1 s**    |
| geometric mean vs native      | 1       | 1.00×   | 0.94×          |
| q-34 / q-107                  | > 120 s | > 120 s | 73 s / 66 s    |

Three further queries time out for all three variants.

Per query, the two variants are close to a draw: ours is >10 % faster on 16 queries, the paper-faithful variant on 14. But the large wins are all on the paper side: q-59 takes 100 s with ours vs 15 s, q-30 55 s vs 29 s, q-38 28 s vs 13 s.

Ours is indistinguishable from native (geometric mean 1.002×), which is the behaviour issue 1 predicts: it replays native operators. So although cost model 1 rates the paper-faithful variant slightly worse, at runtime it is what actually delivers TONIC's benefit. This is the same cost-model-vs-runtime gap the paper reports for costmodel 1 (Fig. 9).

## How the evidence was produced

- **Real code under test:** the "ours" numbers come from the unmodified `TonicOperators` / `PlainQeps` / `SubqueryQeps` classes, including `learn_from_feedback(prediction_target="true_cost")`.
  - The simulator's replica of our implementation produces identical recommendations to the real code on every query of every run (0 mismatches over 3 × 2 × 145 queries). So the variants differ only by the fixes applied.
- **Join orders:** `UesJoinOrdering(estimations="perfect")`; native orders come from Postgres `EXPLAIN`.
- **Exact cardinalities:** `COUNT(*)` on DuckDB (`stats.duckdb`) for every sub-tree of every UES join order.
  - Queries were first expanded with `pb.transform.add_ec_predicates`, since `extract_subquery` does not add transitively implied join predicates (see side note E3).
- **Costing:** Postgres 18 with pg_lab: `JoinOrder` + join-operator hints + `Card` hints for all scans and joins; scan operators left free; parallelism disabled so that injected cardinalities are exact.
  - The "paper-faithful" feedback costs NLJ, HJ and MJ for every join, with all other operators fixed to the executed plan, and stores the cost at that join node.
- **Paper's Figure 6:** replayed through the real classes (`fig6_demo.py`).
- **Not done:** the paper's headline numbers use "costmodel 2" (measured runtimes of all alternatives, which requires exhaustive plan execution). I did not reproduce those. The choice of target metric is a README non-goal.

## Where the paper and the reference disagree

| topic                      | paper                                                                                                | reference implementation                                                                                                                                                                     | ours                                                                      |
| -------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| cost feedback per join     | cost of **every** operator alternative; costmodel 1 (PG cost + true cards) or costmodel 2 (runtimes) | only costmodel 2: end-to-end runtime of the **optimal** plan with this one join flipped to HJ / NLJ, from exhaustive enumeration of 2ⁿ plans (`runPlain_maintenance.py:101-148`)             | only the executed operator; cumulative subtree cost (issues 1, 5)         |
| operators                  | arbitrary                                                                                            | HashJoin and NestLoop only; `enable_nestloop=off` with hints                                                                                                                                 | whatever ran: NLJ / HJ / MJ                                               |
| unknown prefix             | native optimizer's choice (Alg. 1, line 11)                                                          | **hash join**: `getNext()` returns a fresh node with costs 0/0, and `getRecommended()` gives `HashJoin` on ties (`node.py:16-24`); matches the reference README's "falls back to hash joins" | native choice (paper)                                                     |
| sub-query branch placement | `#T–#U` branch hangs **under** the sub-query node `#T#U` (Fig. 7)                                    | branch inlined on the main path **before** the sub-query node; sub-query key is order-dependent (`"T#U"`), so the continuation depends on the sub-query's internal order                     | paper: `SubqueryQeps._subquery_root` plus `_children`                     |
| join merging a sub-query   | no special case                                                                                      | NLJ cost forced to 10¹⁰⁰ / 10¹⁰, i.e. always hash (`runPlain_maintenance.py:231-232`)                                                                                                        | no special case                                                           |
| empty intermediates        | not discussed                                                                                        | no updates below an empty intermediate (`[0,0]` feedback skipped)                                                                                                                            | always updated                                                            |
| table identity             | "base table IDs"                                                                                     | aliases mapped to canonical names (self-joins collapse; typo `mk1→mk2`)                                                                                                                      | raw aliases; the `_scrub_*` helpers are dead code                         |
| filter-aware identifier    | base-table filters added to the prefix                                                               | per-table filter string `$alias$*filter*`                                                                                                                                                    | intended: predicate of the intermediate; actually always `None` (issue 3) |
| γ                          | 0.8–0.95 recommended                                                                                 | 1 unless the γ experiment rewrites it via `sed`                                                                                                                                              | 0.8                                                                       |
| ties                       | –                                                                                                    | hash wins (`<=`)                                                                                                                                                                             | first-inserted operator wins                                              |
| selectivity-interval nodes | –                                                                                                    | present but disabled (`if True:` in `updateKey`)                                                                                                                                             | –                                                                         |

What this means for us:

- **Cost feedback.** The paper is unambiguous that all alternatives are costed. The reference does the same, just with a different metric. Our behaviour matches neither (issue 1).
- **Operators.** Including merge joins is consistent with the paper's "arbitrary operators". The reference's numbers cover HJ/NLJ only.
- **Fallback for unknown prefixes.** Paper and reference genuinely disagree. We follow the paper. In a UES pipeline the reference behaviour (hash) is what the authors used for their two-stage design. Choosing it would be a one-line change in the pipeline, not in TONIC.
- **Sub-query structure.** Following the paper (as we do) gives more sharing than the reference.
- **Merge-into-sub-query and empty intermediates.** These are reference-only heuristics with minor impact.
- **Table identity.** With raw aliases, JOB queries using `a1`/`an`, `miidx`/`mi_idx`, `n1`/`n` lose a few matches. Collapsing aliases would make self-joins ambiguous, so this is a judgement call rather than a bug.

Below is our scratchpad that groups the actual issues.

# Backlog

## A. Maintenance of the operator evaluations

**1. Only the executed operator is costed — critical, changes recommendations.**

- **Where:** `learn_from_feedback` (`_tonic.py:595-605`) and `SubqueryQeps.feedback` (`_tonic.py:332-342`) call `feedback(operator=join_node.operator, cost=join_node.estimated_cost)` once per join. Nothing ever produces costs for the other operators.
  - The README advertises `explore_costs` "to integrate all possible operator assignments", but no such method exists.
- **What the paper does:** REVISE stage (§3.2): "use the actual join cardinalities as input for the default optimizer's cost model to determine the cost of **every** physical join operator alternative". Fig. 6a stores `T:[53,42]` for NLJ and Hash after a single query.
- **What happens:**
  - `argmin` runs over the operators that happen to be in the dict. An operator never executed at a prefix can never be recommended.
  - Fed with native plans, the synopsis replays native choices. Paper Fig. 6 replayed through our classes: with an all-hash first execution we recommend Hash, Hash, **Hash**; the paper recommends Hash, Hash, **NLJ** (cost 12 vs 125).
  - Operators executed different numbers of times are compared by their decayed **sums**, so frequent use is penalised:
    - γ = 0.8, HJ seen 5× at 100, NLJ seen once at 200 → stored {HJ 336, NLJ 200} → recommends NLJ.
    - γ = 1, HJ 3× at 100, NLJ once at 250 → recommends NLJ.
  - The paper's γ fixpoint argument (`cost/(1−γ)`) only works because every operator receives a value for every query.
- **Fix:** for every join of the executed plan, cost each operator in the candidate set (e.g. re-plan with that join's operator swapped, other joins fixed, true cardinalities). Add each to its own sum.

**5. Costs are cumulative subtree costs — moderate, only matters together with issue 1.**

- **Where:** `QueryPlan.estimated_cost` is Postgres' _Total Cost_, which includes all children. Likewise `with_runtime_as_cost()` uses _Actual Total Time_, which is also per loop.
- **Paper:** per-join costs (Fig. 6: `minCost = 98 + 42 + 12`).
- **Impact:** once all alternatives are costed in the same plan context (fix 1), the subtree part is a common offset and the argmin is unchanged. Today it adds the cost of whatever upstream operators that query used to a single operator's sum.
- The `execution_time` target is not the paper's costmodel 2 either: costmodel 2 executes the alternatives. That is the metric non-goal and is not further audited.

## B. Construction of the synopsis and bushy plans

**2. Prefixes depend on physical inner/outer orientation — critical, destroys prefix sharing.**

- **Where:** `_traverse_join_tree` (`_tonic.py:34-40`) and `_traverse_query_plan` (`_tonic.py:43-56`) walk the outer spine and treat each inner child as the next element. An inner child that is itself a join becomes a `SubqueryQeps`.
- **What happens:**
  - Postgres puts the hash build side on the inner, and so does UES on purpose (`_ues.py:380-407`, "the build side should always be the smaller relation"). The intermediate is therefore regularly the inner child.
  - The logically left-deep `(p ⋈ u) ⋈ c` is stored as `c → #{p,u}`, and UES's `((b ⋈ (p ⋈ u)) ⋈ v)` as `b → #{p,u} → v`.
  - Only 10 of 146 UES trees on Stats, and 0 of 113 on JOB, have the intermediate on the outer side throughout. 253 of 486 Stats joins and 508 of 864 JOB joins have an intermediate as inner child.
  - The trie is effectively keyed by the probe-side table at the top, so two queries sharing their first joins land in different root branches.
  - The paper's join order is logical: R-S-T-U, with bushy sub-queries only for genuinely independent branches (§4.1). The reference's hints are orientation-free sets, executed with `join_collapse_limit=1`.
- **Evidence:**
  - Training on native plans of q-10 and looking up the UES order of the _same_ query matches 1 of 2 joins. UES emits `c ⋈ (u ⋈ p)`; the stored sub-query starts with `p`.
  - Workload-level numbers are in the Results tables above (26 % vs 71 % on Stats, 3 % vs 29 % on JOB, Fig. 11b comparison).
- **Fix:** linearise the logical join order before keying. At each join the child containing a join is the spine and a scan child is the next table. Only joins with two join children are sub-queries. The physical orientation stays in the `JoinTree` that is hinted; TONIC's operator hints are set-based, so nothing is lost.

**6. Node creation side effects — minor, bloats the synopsis.**

- **`is_plain` misclassifies joins.** `QepsIdentifier.is_plain()` is evaluated on the _cumulative_ identifier (`combine_with`), so every join node becomes a `SubqueryQeps`, linear ones included.
  - Each one carries an empty `_subquery_root` plus a dummy single-table child. Recommendation and feedback create these as well (`_tonic.py:310-315`, `332-342`).
  - Contributes to the 1 811 vs 531 node count above.
- **Lookups mutate frozen models.** `follow()` creates nodes during lookups, also when `retrain=False`: 3 recommendations on an empty frozen model created 24 nodes.
  - Algorithm 1 also creates nodes on lookup, but a frozen snapshot should not grow (paper §5.2 "freeze the respective models").

## C. Filter-aware QEP-S

**3. Filter-aware identifiers never contain a filter — critical for `filter_aware=True`.**

- **Where:** `FilterAwareQepsIdentifier.infer` (`_tonic.py:100-101`): `if len(subquery.tables()): return FilterAwareQepsIdentifier(intermediate, None)`. Every sub-query has tables, so the filter is always `None`. The condition is inverted; presumably `subquery.where_clause` was meant.
- **Evidence:** for q-10, `p` and `c` both get `filter=None` although `extract_subquery` yields their predicates.
- **Impact:** the filter-aware QEP-S is the plain QEP-S. The paper's strongest results (Stack, Fig. 8b/10b) come from this variant.
- **Note for the fix:** for multi-table sub-query elements, `extract_subquery(...).where_clause` also contains the join predicates. That is harmless for identity, but the paper/reference only use base-table filters.

## D. Persistence

**4. `store()` crashes; reloading a filter-aware model loses everything — critical for `load_or_build`.**

- **Crash on store.** `__json__` emits `children` as a dict keyed by `QepsIdentifier` and `cost_summary` keyed by `JoinOperator`. `json.dump` rejects both keys: `TypeError: keys must be str…`.
  - `load_or_build()` always calls `store()`, so it crashes as soon as any sample was integrated.
- **Format mismatch on load.** `load_qeps_json` expects `children` as a list.
- **Filter-aware reload is empty.** With both patched in a scratch copy, a plain model round-trips. A filter-aware model reloads with **0 instead of 2** recommendations:
  - `load_qeps_id_json` turns `filter: null` into a plain `QepsIdentifier`, while lookups build `FilterAwareQepsIdentifier(…, None)`.
  - `hash((ids, None)) ≠ hash(ids)`, so every child lookup misses.
  - Equality is also asymmetric: `QepsIdentifier.__eq__` accepts the subclass, but the hashes differ.

## E. Other findings

1. **Silent fallback without actual cardinalities.** `learn_from_feedback` with a plain `EXPLAIN` plan (no ANALYZE) silently falls back to estimated cardinalities in the `true_cost` path. The `exec_time` argument is unused.
2. **Leftover debug output.** `PlainQeps.recommend` prints on every recommendation (`_tonic.py:240`).
3. **PostBOUND, not TONIC.**
   - `extract_subquery` does not add transitively implied join predicates. On Stats, intermediates like `{b, p, u}` become cross products unless `add_ec_predicates` is applied first; 168 of my first-round counts were wrong for this reason. TONIC's filter extraction is unaffected (it only needs filters).
   - For non-parallel plans, `PostgresExplain._generate_qep` multiplies child estimates by `planned_workers + 1 = NaN`, so every non-root `estimated_cardinality` is NaN.
4. **README / API drift.**
   - Names that don't exist: `TonicOperatorSelection`, `integrate_cost`, `simulate_feedback`, `explore_costs`, `load_model`.
   - `UesJoinOrdering(estimations="precise")` raises; valid values are `"perfect"` and `"native"`.
   - `raw_samples.to_dict("list")` is not the `Mapping[SqlQuery, QueryPlan]` that `load_or_build` iterates.
   - "This implementation of UES" in the authors section.
   - "We are not aware of any deviations" is no longer accurate.

# Suggested fix order

- [x] Issue 1: cost every operator alternative per join, in the executed plan's context.
- [x] Issue 2: key prefixes on the logical join order; sub-queries only for joins of two intermediates.
- [x] Issue 3: fix the inverted condition in `FilterAwareQepsIdentifier.infer`.
- [x] Issue 4: serialise children as a list and operators by value; make reloaded identifiers hash like freshly built ones.
- [x] Issue 6: decide plain vs sub-query on the _added_ element, not the cumulative identifier; don't create nodes on lookup for frozen models.
- [x] Issue 5 becomes irrelevant after issue 1. E1, E2 and E4 are cleanups.
