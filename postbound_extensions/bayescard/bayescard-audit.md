# Audit Scope

> # Audit scope: BayesCard
>
> - **Family:** learned-cardinality
> - **What the optimizer produces:** a cardinality estimate per filtered base table, from one
>   Bayesian network (Chow-Liu tree over discretized columns) per table.
> - **Critical outcome:** issues that change the base-table estimates, measured as q-error on the
>   single-table selections of the target workloads. Pay special attention to predicate-to-evidence
>   translation (equality and range predicates on binned columns, NULLs), since it decides which
>   probability mass the network is asked for.
> - **Paper:** `BayesCard-Paper.pdf` (arXiv 2012.14743v2)
> - **Reference implementation:** `reference-implementation/`; the code path behind the paper's
>   single-table results: `run_experiment.py --generate_models` / `--evaluate_cardinalities` with
>   `--learning_algo chow-liu --max_parents 1 --sample_size 200000 --infer_algo exact-jit`, i.e.
>   `Models/BN_single_model.py`, `Models/Bayescard_BN.py`, `Models/tools.py` (discretization),
>   `Pgmpy/inference/ExactInference.py` (VE), and `Evaluation/` for query parsing.
>
> ## Database and workload
>
> - **Database:** IMDB (primary), Stats (secondary)
> - **Workload:** the base-table selections of JOB-light (`pb.workloads.job_light()`) and Stats-CEB
>   (`pb.workloads.stats()`): every filtered table of every query, estimated in isolation.
> - **Backend for measurements:** DuckDB (`imdb.duckdb`, `stats.duckdb`); cardinality work does not
>   need Postgres.
> - **Benchmarks run on:** not required
>
> ## Focus areas
>
> 1. Discretization and predicate-to-evidence weights (`_discretize.py`, `_weights.py`,
>    `Predicate2EvidenceWalker`): MCV codes, equal-frequency tail bins, quantile bins, in-bin
>    frequencies, range coverage, NULL codes, out-of-range values, type detection.
> 2. Structure learning and parameter fitting (`_bn.py`): mutual information, Chow-Liu tree and its
>    orientation, CPT estimation (sample vs. full table, smoothing, empty parent states).
> 3. Inference: exact variable elimination and progressive sampling (`_sampling.py`, paper Alg. 1)
>    against each other and against the reference.
> 4. Entry points and persistence: `infer_schema`, `from_schema`, `load_or_build`, store → load
>    gives identical estimates.
>
> ## Excluded
>
> - Standalone tools (query sampler, training-data generators) and PostBOUND itself.
> - Everything multi-table: join estimation (FLAT Theorem 2), fanout attributes, ensemble
>   construction (paper Alg. 2), and the reference's per-relationship IMDB ensembles. Our
>   implementation is single-table by design.
> - The FactorJoin integration (`key_columns`, pre-built discretizers, `key_distribution`) beyond
>   checking that it does not break the default single-table path; it belongs to a FactorJoin audit.
> - Structure learners other than Chow-Liu (exact/greedy DAG, junction tree) and inference
>   back-ends other than exact VE and progressive sampling (BP, JIT/torch compilation as a
>   performance feature).
> - The reference's hard-coded JOB-light `n_distinct` corrections in `build_meta_info`
>   (workload-tuned, deliberately not ported).
>
> ## Notes
>
> - There is no BayesCard README yet, so there is no documented list of non-goals; the exclusions
>   above stand in for it.
> - The paper's single-table datasets (DMV, Census) are not available locally. The reference is run
>   on our own IMDB / Stats tables instead, through `Bayescard_BN` directly (bypassing the
>   per-relationship IMDB pipeline).
> - Our IMDB snapshot is newer than the paper's; true cardinalities are available at
>   `generated/cardinalities` via `pb.opt.WorkloadSpecificCardinalities`, so this only matters when
>   comparing against numbers printed in the paper.
> - Earlier design notes and probes from the implementation phase (discretization review) exist
>   outside the repository; their findings are re-verified, not assumed.
> - No previous audit.

- **Date:** 2026-12-02
- **Commit:** `7a53227`. The `postbound_extensions/bayescard/` directory is untracked at this
  commit, so the audit covers the working-tree files. Their SHA-256 prefixes are in the artifacts
  directory (`data/source-fingerprints.txt`).

**Deviations from the scope:**

- **JOB-light true cardinalities had to be counted.** `generated/cardinalities` covers JOB
  (113 queries) and Stats-CEB, not JOB-light. The 45 distinct JOB-light base-table selections were
  counted on DuckDB (they take seconds). Before relying on that, the same counting was checked
  against the pre-computed JOB file: 188 of the 199 distinct JOB selections match exactly. The 11
  that differ are all string ranges on `movie_info_idx.info` (`info > '5.0'` and similar), which
  differ by at most 7.6% because the two databases sort strings differently. Stats-CEB uses the
  pre-computed file.
- **JOB was added as a third workload.** Its pre-computed cardinalities were available, and its
  string predicates exercise code paths that JOB-light and Stats never reach. Issues 1 and 2
  were found only there. For those 11 string-range selections, the JOB q-errors below include the
  sorting difference (q ≤ 1.075).

# Audit Report

**As shipped, BayesCard is correct on both target workloads, but on JOB-light it is less
accurate than the reference.** Exact inference, structure learning, CPT fitting, NULL handling and
persistence all check out against independent oracles:

- Variable elimination agrees with brute-force enumeration to 1e-15.
- Every single-predicate probe on a categorical, boolean or date column is exact.
- Rebuilt and reloaded catalogs reproduce every estimate bit for bit.

On Stats-CEB, the shipped estimator is slightly better than the patched reference: geo-mean
q-error 1.0026 vs 1.0050, and both have a maximum of 1.38. On JOB-light it is worse: geo-mean
1.159 vs 1.001. The whole gap comes from **issue 3**. We apply the reference's ">10,000 distinct
values → continuous" rule to integer columns, but in the reference it only ever fires for floats.
As a result, `movie_keyword.keyword_id` is binned as a continuous range, and its four equality
predicates are estimated by interval coverage, with q-errors of 2.1–17. The reference keeps the
column categorical and gets them exactly. With that one fix, JOB-light matches the patched
reference (geo-mean 1.0010, max 1.17). _(Update: the maintainers kept our rule as a deliberate
deviation, see issue 3 and Decisions. The JOB-light gap to the reference is therefore an accepted
cost.)_

**Outside the target workloads, the shipped entry points crash on JOB (issues 1 and 2).**
`load_or_build(workload=pb.workloads.job())` fails because every text column with many distinct
values (16 in JOB, e.g. `info_type.info`, `kind_type.kind`, `keyword.keyword`) is typed
continuous, and the coverage weights cannot convert strings to numbers. After that is fixed, the
categorical discretizer tries to allocate a 566 GiB fixed-width string array for `movie_info.info`.
With both fixed, the 493 JOB selections that contain only supported predicates have a geo-mean
q-error of 1.008 and a maximum of 5. The other 136 contain `LIKE`, `OR`, `NOT` or `<>`. These are
ignored by design, so their estimates come out up to 1.6·10⁶× too high.

Smaller correctness issues:

- `NOT IN` is silently estimated as `IN` (issue 4).
- The default progressive-sampling mode (`hard_sample=False`, copied from the reference) is biased
  by up to 28% when a constrained node has a constrained ancestor (issue 6). The paper's own
  Algorithm 1 is biased too, in a different case: constrained siblings. Exact
  inference, the default, is not affected.
- `IN` on continuous columns is ignored, so the estimate becomes the full table (issue 5).
- Untyped string literals with a time portion on `DATE` columns are compared as timestamps,
  although the database casts them to dates (issue 7, added after the initial report).

The reference itself is not a usable baseline as published. Its `drop_na=True` drops every row
with any NULL but still scales by the full row count, and its column typing is inconsistent: 65 of
432 Stats selections crash and the rest have a geo-mean of 8.4. It had to be patched (listed below)
to get a fair comparison.

I didn't modify the repository. Scripts, data and results are in the artifacts directory
`2026-12-02-bayescard-audit`.

## Results on JOB-light, Stats-CEB and JOB (base-table selections, q-error)

The q-error is max(est/true, true/est), with both values clamped to ≥ 1. "Failed" counts
selections where the estimator raised an exception; they count as estimate 1. All rows of ours use
exact inference (the default) and the default `BayesCardSpec`. Fixes are cumulative.

**JOB-light** (157 base-table selections, 45 distinct)

| variant                                                        |   n | failed | median |   p90 |  p95 |   max | geo-mean |
| -------------------------------------------------------------- | --: | -----: | -----: | ----: | ---: | ----: | -------: |
| As shipped                                                     | 157 |      0 |  1.000 | 1.000 | 6.14 |    17 |   1.1586 |
| V1 = shipped + fix 1 (text columns categorical)                | 157 |      0 |  1.000 | 1.000 | 6.14 |    17 |   1.1586 |
| V2 = V1 + fix 2 (object-array search)                          | 157 |      0 |  1.000 | 1.000 | 6.14 |    17 |   1.1586 |
| V3 = V2 + fix 3 (10k rule only for floats)                     | 157 |      0 |  1.000 | 1.000 | 1.00 | 1.173 |   1.0010 |
| Reference as published                                         | 157 |      0 |  1.000 | 1.066 | 1.07 | 1.176 |   1.0244 |
| Reference, patched (NULLs kept, consistent types)              | 157 |      0 |  1.000 | 1.000 | 1.00 | 1.176 |   1.0010 |
| _Reference with its hard-coded JOB corrections (context only)_ | 157 |      0 |  1.000 | 1.066 | 1.07 |  25.5 |   1.0446 |

**Stats-CEB** (432 base-table selections, 350 distinct)

| variant                                           |   n | failed | median |    p90 |     p95 |     max | geo-mean |
| ------------------------------------------------- | --: | -----: | -----: | -----: | ------: | ------: | -------: |
| As shipped                                        | 432 |      0 |  1.000 |  1.004 |    1.01 |   1.377 |   1.0026 |
| V1, V2, V3 (identical to as shipped)              | 432 |      0 |  1.000 |  1.004 |    1.01 |   1.377 |   1.0026 |
| Reference as published                            | 432 |     65 |  1.004 | 42 006 | 326 488 | 328 064 |   8.3777 |
| Reference, patched (NULLs kept, consistent types) | 432 |      0 |  1.000 |  1.016 |    1.02 |   1.376 |   1.0050 |

**JOB** (629 base-table selections, 199 distinct; extra workload, see scope deviations)

| variant                                                                    |   n |                  failed | median |    p90 |    p95 |     max | geo-mean |
| -------------------------------------------------------------------------- | --: | ----------------------: | -----: | -----: | -----: | ------: | -------: |
| As shipped                                                                 |   – | build crashes (issue 1) |        |        |        |         |          |
| V1 = shipped + fix 1                                                       |   – | build crashes (issue 2) |        |        |        |         |          |
| V2 = V1 + fix 2                                                            | 629 |                       0 |  1.000 |   23.1 |  1 543 | 1.6·10⁶ |   2.6519 |
| V3 = V2 + fix 3                                                            | 629 |                       0 |  1.000 |   23.1 |  1 543 | 1.6·10⁶ |   2.6515 |
| V3, the 493 selections with only supported predicates                      | 493 |                         |  1.000 |  1.000 |   1.00 |       5 |   1.0076 |
| V3, the 136 selections with ignored predicates (`LIKE`, `OR`, `NOT`, `<>`) | 136 |                         |   19.9 | 16 758 | 91 806 | 1.6·10⁶ |    88.47 |

- **JOB-light:** fix 3 accounts for the entire gap to the reference. All four `keyword_id`
  equalities go from q = 17 / 6.1 / 2.8 / 2.1 to 1.0. The remaining maximum (1.17) is
  `company_id = 22956`, which is continuous in both implementations and therefore estimated by
  interval coverage.
- **Stats-CEB:** none of the fixes changes anything. Our remaining error comes from the Chow-Liu
  approximation on `posts` (multi-column predicates) and matches the reference's (max 1.377 vs
  1.376). On these networks our NULL code is strictly better than the reference's row dropping.
- **Noise floor:** exact inference has none here. Three independent builds (fresh 200k-row
  structure samples) give identical estimates (max |Δ| = 0) on both workloads, because the trees
  do not depend on the sample and the CPTs are fitted on the full table. Every difference in the
  table is therefore a real effect.
- **Reference corrections:** on our IMDB snapshot, the reference's hard-coded JOB corrections make
  `company_id = 22956` 25× worse. They were tuned to the old snapshot, which supports the decision
  not to port them.

## How the evidence was produced

- **Data / measurements:**
  - All filtered base-table selections of JOB-light, Stats-CEB and JOB, run on DuckDB.
  - True cardinalities: Stats-CEB and JOB from `generated/cardinalities`; JOB-light counted on
    DuckDB (see scope deviations).
  - Noise floor: 3 independent builds per workload with exact inference (zero variation), and 3
    seeds per progressive-sampling configuration.
- **Ours:**
  - Every estimate goes through the real entry points: `BayesCardEstimator.load_or_build(archive,
workload=…)` with the default spec, then `calculate_estimate(query, table)` per selection.
  - Each catalog is then reloaded with `BayesCardEstimator.load` and all estimates are repeated to
    check persistence.
  - Fixes are monkeypatches in `scripts/variants.py`.
  - Separate probes:
    - synthetic networks with a brute-force oracle (`probe_inference.py`);
    - single-predicate probes against DuckDB counts (`probe_predicates.py`, `probe_not_in.py`);
    - entry-point edge cases (`probe_entry_points.py`).
- **Reference:** `Bayescard_BN.build_from_data(algorithm="chow-liu", max_parents=1,
sample_size=200000, n_mcv=30, n_bins=60, root=0)`, then `init_inference_method("exact-jit")`,
  then `BN.query`. This is the code path of `Testing/BN_training.train_DMV` and
  `Testing/BN_testing.evaluate_cardinality_single_table`.
  - **Data:** the same columns as our networks, in the same order (so both roots are column 0),
    exported from DuckDB to parquet. Timestamps become epoch seconds and dates ordinal days, with
    literals converted the same way. Predicates go through the reference's own
    `construct_table_query`.
  - **Environment:** Python 3.8, pomegranate 0.14.8 (built with Cython < 3), pandas 1.5.3,
    numpy 1.23.5, pgmpy 0.1.11 (the bundled `Pgmpy` imports from it), CPU torch (imported at load
    time).
  - **Patches applied to every reference row:**
    1. The categorical encoding loop in `Models/tools.py:119-121` (`for i in s.unique(): temp[s
== i] = …`) is O(distinct × rows) and did not finish on `keyword_id` (237k × 7.5M). It was
       replaced by the equivalent `s.map(encoding)`; Stats results are bit-identical with and
       without the patch.
    2. Exceptions are recorded as failures instead of being skipped silently, as the reference's
       evaluation loop does.
  - **Additional patches for the "patched" rows:** 3. `drop_na=False`, so that NULL rows stay in the data as in ours. The reference's own
    `drop_na=False` path crashes (`KeyError: nan` for categorical columns, `AttributeError` for
    continuous ones), so NULLs get the next free code instead. 4. `attr_type` is passed explicitly with the type that `discretize_series` actually uses. The
    reference types columns twice with different thresholds (`n/20` in
    `BN_single_model.py:92`, `n/30` in `tools.py:65`), and when the two disagree, query decoding
    crashes with `TypeError: argument of type 'NoneType' is not iterable`.
  - **Context row:** `--job-corrections` sets the hard-coded `n_distinct_mapping` of
    `build_meta_info`.
- **Not done:**
  - No DMV/Census runs, because the datasets are not available.
  - No runtime benchmarks, which the scope does not require.
  - Reference progressive sampling was only measured where it runs: it crashes on 236 of 432
    Stats selections with `ValueError: truth value of an array is ambiguous` (`if n_distinct:` on
    a coverage array, `Bayescard_BN.py:365/404`). On the 196 where it runs, its geo-mean is 1.0044
    vs 1.0051 for ours.
  - The FactorJoin path was not exercised beyond the default single-table path.

## Where the paper and the reference disagree

| topic                             | paper                                                                              | reference                                                                                                                                            | ours                                                                            |
| --------------------------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Attribute representation          | PPL variables, "support continuous attributes with any distribution" (§3.1, §7.4)  | everything discretized: top-30 MCVs + 60 equal-frequency bins (categorical), `pd.qcut` with 120 bins (continuous)                                    | as reference                                                                    |
| Type detection                    | not described                                                                      | 2 distinct → boolean; ≥ n/20 distinct or (_float_ value and > 10k distinct) → continuous; `discretize_series` additionally uses ≥ n/30               | ≥ n/20 or (_any numeric_ and > 10k) → issue 3; text never excluded → issue 1    |
| NULLs                             | not described                                                                      | rows with any NULL dropped, probabilities still scaled by the original row count                                                                     | explicit NULL code per column, `IS [NOT] NULL` supported                        |
| Structure learning                | Chow-Liu tree (exemplary choice, §7.1)                                             | pomegranate Chow-Liu on a 200k-row sample, root = column 0                                                                                           | MI + maximum spanning tree on a 200k-row DB sample, root = first column by name |
| Parameter learning                | MLE                                                                                | pgmpy MLE on the full table, uniform for unseen parent states                                                                                        | MLE from `GROUP BY` counts on the full table, uniform for unseen parent states  |
| Exact inference                   | VE + graph reduction (ancestors of constrained nodes) + JIT                        | `exact-jit` in the README commands (Steiner tree from the root, which equals the ancestors in a tree); `run_experiment.py` defaults to plain `exact` | einsum over the ancestral closure (default)                                     |
| Progressive sampling, estimate    | Alg. 1: p = ∏ᵢ (mean over samples of P(Rᵢ \| parents))                             | mean over samples of ∏ᵢ P(Rᵢ \| parents of that sample)                                                                                              | as reference                                                                    |
| Progressive sampling, next sample | from the averaged, _unnormalized_ conditional restricted to Rᵢ (Alg. 1, lines 5–8) | `hard_sample=False` (default): average of per-sample _normalized_ restricted conditionals; `True`: per sample                                        | as reference; docstring calls `hard_sample=True` the paper's Algorithm 1        |
| PS sample size                    | not stated                                                                         | 1 000                                                                                                                                                | 1 000                                                                           |
| Predicates                        | ranges on continuous, `IN` on categorical; `LIKE` excluded                         | continuous: ranges, `=` as [v−0.5, v+0.5], no `IN`; categorical: `=`, `IN`, ranges by domain enumeration                                             | as reference, plus `BETWEEN`, `IS [NOT] NULL`; `NOT IN` wrong (issue 4)         |
| JOB tuning                        | none                                                                               | hard-coded `n_distinct` multipliers for 5 JOB-light literals                                                                                         | not ported (excluded)                                                           |

- **NULLs.** This disagreement has by far the largest measured effect. The reference as published
  scores a geo-mean of 8.4 on Stats with 65 crashes. Our explicit NULL code is the better choice;
  the patched reference only catches up once NULLs are kept.
- **Progressive sampling.** Neither variant is unbiased in general (issue 6). The reference's
  default (`hard_sample=False`) normalizes each sample's conditional distribution before averaging.
  It therefore forgets how much mass each parent sample carried, which biases the estimate as soon
  as a constrained node has a constrained ancestor (chains). The paper's Algorithm 1 averages before
  restricting and is consistent on chains. However, its factorization P(Q) = ∏ᵢ P(Tᵢ ∈ Rᵢ |
  Par(Tᵢ) ∈ R(Par(Tᵢ))) ignores that a constrained sibling changes the distribution of the shared
  parent, so it is biased for constrained siblings. Only per-sample paths (`hard_sample=True`,
  importance sampling) are unbiased in both cases. The paper's reported results use exact inference
  (`exact-jit`), so they are not affected.

## A. Discretization and predicate-to-evidence weights

**1. Text columns with many distinct values are typed "continuous", and the build crashes — high.**

- **Where:** `_discretize.py:35-36` (n_distinct ≥ rows/20 → continuous, regardless of the type);
  the crash is in `_weights.py:380` → `_weights.py:191`.
- **What happens:** `detect_target_type` applies the n/20 rule to every column type. All
  dimension-table text columns have n_distinct = rows (`info_type.info`: 113 of 113), so they
  become continuous. `CoverageWeights.__init__` then converts every bin edge with `float()` and
  raises `UnsupportedConstraintError: Cannot compute bin coverage for non-numeric value ' JW djub'`
  (`aka_name.name`). Even without the crash, every `=` or `IN` on such a column would be rejected
  as unsupported and ignored. This includes the core JOB predicates `it.info = 'top 250 rank'`,
  `kt.kind = 'movie'` and `k.keyword IN (...)`.
- **Evidence:** measured. `load_or_build(workload=pb.workloads.job())` crashes as shipped
  (`logs/shipped-job.log`). 16 JOB filter columns are typed continuous, all `varchar` except
  `title.episode_nr`. The reference crashes on the same columns (`pd.qcut` on strings), so this is
  an inherited limitation, not a regression.
- **Impact:** no estimator can be built for JOB, or for any workload that filters such a column.
  JOB-light and Stats are unaffected (no text predicates). With the fix (plus fix 2), the 493 JOB
  selections with supported predicates reach a geo-mean of 1.008 and a maximum of 5.
- **Fix:** only numeric and date/time columns can be continuous; every other type is categorical
  (MCVs plus frequency weights give exact `=` and `IN`).

**2. `CategoricalDiscretizer.discretize_batch` materializes fixed-width numpy string arrays —
high (JOB only).**

- **Where:** `_discretize.py:273` (and `:252`, `:337`, `:345`), called from
  `FrequencyWeights.__init__` (`_weights.py:309`) with every distinct value of the column.
- **What happens:** `np.searchsorted(self._rare_bins, rare_vals)` converts the Python list
  `rare_vals` to a `<U{longest}` array. For `movie_info.info` (4.3M distinct values, longest
  35 184 characters) that is 4.3M × 35 184 × 4 bytes. Comparison semantics are fine: a separate
  probe confirmed that numpy does not truncate the needles.
- **Evidence:** measured. With fix 1 applied, the JOB build fails with `_ArrayMemoryError: Unable
to allocate 566. GiB for an array with shape (4321521,) and data type <U35184`
  (`logs/V1-job.log`). With object arrays (fix 2), the build finishes in 110 s with 11 GB peak RSS.
- **Impact:** a crash on any categorical text column with long values. As shipped, issue 1 is hit
  first.
- **Fix:** search in `dtype=object` arrays (or pre-sort and use `bisect`). Note that even after the
  fix, the JOB catalog is 1.2 GB of JSON, because `FrequencyWeights` stores every distinct value
  of the large text columns. Only one of them, `name.name` (5.3M distinct values), appears
  exclusively in `LIKE` predicates (see F); the others also have supported predicates (`=`, `IN`,
  `IS NOT NULL`) and are needed. _(Corrected after the initial report, which claimed that most of
  them were `LIKE`-only.)_

**3. The 10,000-distinct-values rule is applied to integer columns, unlike the reference — high.**

_Status: not fixed by decision. The maintainers consider integer, float and time-like columns
numeric and apply both thresholds to all of them. The reference's float-only behaviour is treated
as a reference bug (see Decisions). The measurements below remain valid and quantify the cost of
this decision on JOB-light._

- **Where:** `_discretize.py:38`; spec default `BayesCardSpec.categorical_threshold`
  (`_core.py:34`).
- **What happens:** the reference's rule is `self.is_numeric(dataset[col].iloc[0]) and n_unique >
threshold` (`BN_single_model.py:92`). `is_numeric` tests `isinstance(val, int)` /
  `isinstance(val, float)` (`BN_single_model.py:80-84`), and `np.int64` is neither. So on
  single-table data the rule fires only for float columns, i.e. for integer columns that contain
  NULLs (pandas loads those as float). Ours fires for every numeric type.

  `movie_keyword.keyword_id` (237k distinct values, below 7.48M/20) is therefore continuous for us
  and categorical (90 codes with exact in-bin frequencies) in the reference. An equality on a
  continuous column becomes the coverage of [v−0.5, v+0.5] over a bin spanning thousands of IDs.
  For example, `keyword_id = 8200` is estimated at 85 against a true count of 5.

- **Evidence:** measured on identical data. Reference (published and patched): `keyword_id =
117 / 8200 / 398 / 7084` → 907 / 5 / 146 / 63, all exact. Ours as shipped: 1912 / 85 / 897 / 177. Ours with only fix 3: exact. The probe `keyword_id IN (117, 398)` additionally hits issue 5
  as shipped.
- **Impact:** JOB-light geo-mean 1.159 → 1.001, p95 6.1 → 1.0, max 17 → 1.17. Stats and JOB are
  unchanged.
- **Fix:** apply `categorical_threshold` only to floating-point / decimal columns, and update the
  `_core.py` docstring ("reference: 10,000") to say so. Integer ID columns then get MCV codes plus
  exact per-value frequencies.

**4. `NOT IN` is estimated as `IN` — moderate.**

- **Where:** `_bn.py:544-548`. `visit_in_predicate` never looks at `simplified.operation`, and
  PostBOUND represents both `IN` and `NOT IN` as `InPredicate`.
- **What happens:** the predicate is silently inverted.
- **Evidence:** measured (`probe_not_in.py`).

  | probe                                                    |      true |        as shipped | fixed |
  | -------------------------------------------------------- | --------: | ----------------: | ----: |
  | `title.kind_id NOT IN (1)`                               | 3 658 618 | 1 077 496 (q 3.4) | exact |
  | `title.kind_id NOT IN (1, 7) AND production_year > 2000` |   340 621 |             q 7.8 | exact |
  | `posts.FavoriteCount NOT IN (0, 1)`                      |     5 449 |    7 797 (q 1.43) | exact |
  | `users.Reputation NOT IN (1, 101)`                       |    17 726 |   22 599 (q 1.28) | exact |

  Simply ignoring `NOT IN` instead (like `<>`) is not a good fix: it makes the `posts` probe
  16.9× too high.

- **Impact:** none on the three workloads (no `NOT IN`); wrong estimates for any workload that uses
  it.
- **Fix:** evidence = 1 − (weights of the `IN` constraint), with the NULL code set to 0. This is
  what the measured fix does. The same complement would also make `<>` supportable (24 JOB
  selections use it).

**5. `IN` on continuous columns is ignored, and the estimate becomes the full table — moderate.**

- **Where:** `_weights.py:392-393`.
- **What happens:** a multi-value `IN` raises `UnsupportedConstraintError`, and the walker drops
  the predicate with a warning. The reference asserts in the same place (`construct_table_query`),
  so this is an inherited limitation. Ours, however, degrades silently to |T|.
- **Evidence:** measured. As shipped, `movie_keyword.keyword_id IN (117, 398)` gives 7 480 087
  against a true count of 1 053. With the audit's fix 3 the column would be categorical and the
  probe exact; since issue 3 is kept (see Decisions), `keyword_id` is continuous and benefits from
  this fix (2 809 after it). Other continuous columns (`company_id`, timestamps) are affected too.
- **Impact:** none on the three workloads.
- **Fix:** sum the equality windows of the individual values (the same `CoverageWeights` logic per
  value, then clip to 1 per bin).

**7. Untyped literals on `DATE` columns are interpreted as timestamps — moderate.**

_Added after the initial report; numbered 7 so that the existing issue numbers stay stable._

- **Where:** `_weights.py`, `ColumnConstraint.coerce` / `_coerce_to_date`, which works on the plain
  values returned by `pb.qal.SimpleFilter`.
- **What happens:** `_coerce_to_date` always applies SQL's rule for a `TIMESTAMP` literal compared
  with a `DATE` column: the date is promoted to midnight, so `d = '… 12:00:00'` never matches and
  `d < '… 12:00:00'` becomes `d <= date`. For an _untyped_ string literal, however, DuckDB and
  Postgres cast the literal to the column type and drop the time, so `d = '2010-07-27 12:00:00'`
  means `d = DATE '2010-07-27'`.

  We cannot tell the two cases apart after `SimpleFilter`, because it returns the same string for
  `'…'`, `TIMESTAMP '…'`, `CAST('…' AS timestamp)` and `'…'::timestamp`. The parsed predicate
  still has the information: typed literals are a `CastExpression` (with `target_type`), untyped
  ones a `StaticValueExpression`.

- **Evidence:** measured (`probe_date_literals.py`, `votes.CreationDate`, literal
  `2010-07-27 12:00:00`).

  | operator  | untyped: true |  untyped: ours | `CAST(… AS timestamp)`: true |    ours |
  | --------- | ------------: | -------------: | ---------------------------: | ------: |
  | `=`       |           439 |              0 |                            0 |       0 |
  | `<>`      |       327 625 |        328 064 |                      328 064 | 328 064 |
  | `<`       |         1 940 | 2 379 (q 1.23) |                        2 379 |   2 379 |
  | `>=`      |       326 124 |        325 685 |                      325 685 | 325 685 |
  | `<=`, `>` |         exact |          exact |                        exact |   exact |

  Typed literals are exact; untyped ones are off by one day's rows, which on `=` turns 439 rows
  into an estimate of 0.

- **Impact:** none on the three workloads. Stats-CEB writes every date/time literal as
  `CAST(… AS timestamp)`, and its 54 literals on the only `DATE` column (`votes.CreationDate`) are
  all at midnight, where both readings agree. JOB and JOB-light have no date predicates. Any
  workload with untyped non-midnight literals on `DATE` columns is affected, most visibly for `=`.
- **Fix:** following the project rule "always cast the filter value to the column's datatype"
  (see Decisions), convert every literal once in the walker, before building the
  `ColumnConstraint`, with `postbound_extensions.preprocessing.cast_value(value,
datatype=<column type from the schema>, null_placeholder=None)`. The constraints then only
  compare values that already have the column's Python type, and `ColumnConstraint.coerce`,
  `_coerce_to_date` and `_coerce_literal` can be removed. The raw predicate (literal type) is not
  consulted.

  Expected consequences (not measured, derived from the table above):
  - Untyped literals become exact: casting to `date` drops the time, as the database does.
  - Typed non-midnight literals on `DATE` columns (`CAST('… 12:00:00' AS timestamp)`) are then
    estimated like the untyped form, i.e. off by one day's rows (`=`: estimate ≈ 439 for a true 0).
    This is accepted under the rule. Stats-CEB is unaffected, because its literals on `DATE`
    columns are all at midnight.

  `cast_value` itself has gaps worth closing when it is wired in (checked by calling it):
  - Unknown types raise `TypeError`, including `tinyint`, unsigned and `hugeint` types and type
    parameters other than for `numeric`/`decimal` (`varchar(10)`). The walker would ignore such
    predicates with a warning. Stripping type parameters, as `_numpy_target_dtype` does, avoids the
    `varchar(n)` case.
  - For integer columns, a string `'3.5'` raises `ValueError` (predicate ignored), while a float
    `3.5` is truncated to `3`. Under the rule, truncation is the accepted behaviour; the string case
    should probably behave the same.
  - The default `null_placeholder=""` must be overridden with `None`.

**Otherwise, discretization and weights match the reference.**

Checked:

- **Categorical columns:** top-30 MCVs plus equal-frequency tail bins in value order, with exact
  per-value in-bin frequencies. 83–85 codes on Stats against 79–82 states in the reference.
- **Continuous columns:** 120 quantile bins; root marginals have a maximum share of 0.8–2% per bin
  (target 0.83%).
- **Range coverage** matches the reference's `continuous_range_map`, including the [v−0.5, v+0.5]
  equality window and the 1e-6 strict-bound shift.
- **NULL code:** `IS NULL` / `IS NOT NULL` / `>= 0` on `posts.FavoriteCount` and
  `title.production_year` are exact.
- **Timestamp literals on date columns** (`CAST(… AS timestamp)`, as in Stats-CEB), at midnight
  and otherwise, are exact (the `votes` probes). Untyped literals are not (issue 7).
- **Reversed operands** (`2005 < t.production_year`) are exact.
- **Unknown literals** (`production_year = 1066`) and values above the maximum give 0, like the
  reference.
- **Bin balance:** the bin-balance and NULL-leak problems from the implementation-phase review are
  fixed.

## B. Structure learning and parameter fitting

**Structure learning and CPTs match the reference.**

- **Structure:** the Chow-Liu trees are identical (as undirected trees) to the reference's on 6 of
  7 Stats tables. On `posts`, one edge differs (`commentcount` hangs off `score` instead of
  `viewcount`). The reason is that the reference types `viewcount` as continuous (n/30 rule) and we
  type it categorical, which changes the mutual information.
- **Orientation:** the trees are oriented from the same root (first column).
- **CPTs:** exact MLE from full-table counts, with uniform distributions for unseen parent states
  (as pgmpy does).
- **Sampling:** structure-learning samples are drawn without seeding, but three rebuilds produced
  identical trees and estimates.

## C. Inference

**6. The default progressive-sampling mode is the reference's biased variant, not the paper's
Algorithm 1, and its docstring misattributes the modes — moderate.**

_Corrected after the initial report: the audit's synthetic probe only covered chains and
concluded that Algorithm 1 is unbiased. A follow-up on branching trees showed that Algorithm 1 is
biased as well, in a different case._

- **Where:** `_sampling.py:101-106` (`hard_sample=False`, the default of
  `BayesCardSpec.hard_sample`) and the docstring at `_sampling.py:42-46` (line numbers of the
  audited version).
- **What happens:** three variants exist, and none of the shared-distribution ones is unbiased in
  general.
  - **Reference default** (`hard_sample=False`, what we shipped): the next node's codes are drawn
    from the average of the per-sample _normalized_ restricted conditionals, while each sample keeps
    its own mass product. The draw ignores how likely each parent sample satisfies the node's
    predicate, so the estimate is biased when a constrained node has a constrained ancestor.
  - **Paper Algorithm 1** (lines 5–8): averages the _unnormalized_ conditionals before restricting
    them and returns the product of the averaged masses. This is consistent on chains. However, the
    paper's factorization P(Q) = ∏ᵢ P(Tᵢ ∈ Rᵢ | Par(Tᵢ) ∈ R(Par(Tᵢ))) does not hold for trees:
    a constrained sibling also changes the distribution of the shared parent. Algorithm 1 therefore
    treats the predicates of siblings as independent, which biases the estimate.
  - **Per-sample paths** (`hard_sample=True`, Naru-style): every sample draws from its own restricted
    conditional and carries its own weight (sequential importance sampling). This is unbiased in all
    cases, but it is not the paper's algorithm. Our docstring wrongly called it the paper's
    Algorithm 1.
- **Evidence:** measured.
  - **Synthetic oracle** (`probe_inference.py`, `probe_ps_branching.py`): three-node networks with
    8 codes per node, Dirichlet(0.2) CPTs, brute-force exact value; 300 runs × 1000 samples per
    network, three networks per row. Mean relative bias:

    | structure, constrained nodes | reference default |  paper Alg. 1 | per-sample paths |
    | ---------------------------- | ----------------: | ------------: | ---------------: |
    | chain c0→c1→c2, all three    |      −7.2% … +28% |        ≤ 0.1% |           ≤ 0.2% |
    | chain, c1 and c2             |      −20% … +1.3% |        ≤ 0.6% |           ≤ 0.2% |
    | star c0→c1, c0→c2, all three |            ≤ 0.1% | −5.7% … +9.6% |           ≤ 0.1% |
    | star, c1 and c2 (siblings)   |            ≤ 0.1% |   −13% … +48% |           ≤ 0.1% |

    In the chain probe, the relative standard deviation per run was 0.7–3.3%, and with weak
    dependence (Dirichlet(5)) all variants were unbiased. The star probe did not record either.

  - **Stats-CEB, 3 seeds, against exact inference** (`compare_ps.py`):

    | variant                        | max deviation of the mean per query | geo-mean q-error per seed |
    | ------------------------------ | ----------------------------------: | ------------------------: |
    | reference default (as shipped) |                                7.4% |             1.0058–1.0065 |
    | paper Alg. 1                   |                                 54% |             1.0112–1.0141 |
    | per-sample paths               |                                5.1% |             1.0048–1.0059 |

    The 54% case is `posts.PostTypeId = 1 AND posts.FavoriteCount BETWEEN 0 AND 2`: both columns
    are children of the unconstrained `viewcount`, and Algorithm 1 multiplies their averaged
    probabilities as if they were independent (≈4 700 vs 10 286 in all three seeds).
- **Impact:** none on the default configuration (exact inference) and none on the paper's reported
  results, which use exact inference (`--infer_algo exact-jit`). With `inference=
"progressive_sampling"`, every variant except per-sample paths is systematically off for some
  query shapes.
- **Fix:** following the project's fidelity rule (see Decisions), implement Algorithm 1 as written for
  `hard_sample=False`, including its bias, and document the bias. Make the unbiased per-sample
  variant (`hard_sample=True`) the default, and correct the docstrings. The reference's default
  variant is not kept.

**Exact inference matches its oracle and the reference.**

- Over 200 random networks (2–5 nodes, fractional evidence, with and without `over` outputs),
  `predict_distribution` agrees with brute-force enumeration to a relative error of 1.2e-15.
- The ancestral closure equals the reference's Steiner-tree reduction for trees.
- The patched reference and ours produce the same estimates wherever the discretization agrees.

## D. Entry points and persistence

**Persistence is exact.**

- `load_or_build` → `store` → `load` reproduces every estimate on all three workloads (max |Δ| =
  0), including the 1.2 GB JOB catalog.
- The compressed round-trip and an explicit catalog file name are exact as well.
- `estimate_cardinalities` fills all base tables.

## F. Other findings

- **Unsupported predicates are ignored, which overestimates (by design).** On JOB, 136 of 629
  selections contain `LIKE` (122), `OR` (42), `NOT` (37) or `<>` (24). Their geo-mean q-error is
  88, with a maximum of 1.6·10⁶ (`n.name LIKE '%Downey%Robert%'` → the full `name` table). This
  matches the paper's stated scope (no string patterns), but `<>` and `NOT IN` are cheap to support
  (see issue 4).
- **Minor:** `infer_schema` (`_core.py:159`) adds columns that only appear in unsupported
  predicates. On JOB this is only `name.name` (used with `LIKE` / `NOT LIKE`). Measured after the
  fix (`probe_infer_schema.py`, two JOB builds with the current code): no estimate changes, the
  catalog shrinks from 1.2 to 1.1 GB and peak memory from 13.0 to 11.7 GB; build time is unchanged
  (≈ 90 s). Stats-CEB and JOB-light are unaffected.
- **Minor:** `load_or_build("…/catalog.json.xz")` without `compressed=True` stores plain JSON
  under the `.xz` name. The next call then fails with `LZMAError: Input format not supported by
decoder` (`_estimator.py:104` vs `:196`).
- **Minor:** `calculate_estimate` for a table without a network raises `KeyError`
  (`_estimator.py:240`) instead of returning `Cardinality.unknown()`. An optimizer that sees a
  table outside the training workload crashes.
- **Out of scope (PostBOUND):** `pb.Cardinality.of` rounds to the nearest integer, so estimates
  below 0.5 rows become 0.
- **Reference defects** found while running it. They matter only for the baseline, and their
  impact is in the tables above:
  - `drop_na=True` scales by the pre-drop row count (`BN_single_model.py:57`, `:154`);
  - `drop_na=False` crashes;
  - the two type-detection thresholds are inconsistent;
  - progressive sampling crashes on coverage arrays (`Bayescard_BN.py:365`);
  - the categorical encoding is O(distinct × rows);
  - the evaluation loop silently skips failing queries (`Testing/BN_testing.py:27-32`).

## Suggested fix order

- [x] Issue 1: never type non-numeric, non-temporal columns as continuous (makes JOB buildable).
- [x] Issue 2: use object arrays (or `bisect`) in the discretizers' `searchsorted` calls.
- [x] Issue 4: implement `NOT IN` as the complement of the `IN` weights (and `<>` the same way).
- [x] Issue 6: implement Alg. 1 as written for `hard_sample=False` (keeping and documenting its
      bias), default `hard_sample=True`, and correct the
      `_sampling.py` docstring.
- [x] Issue 5: support `IN` on continuous columns as a sum of equality windows.
- [x] Issue 7: cast every literal to the column's datatype with `cast_value` in the walker, and
      remove the coercion logic from `ColumnConstraint`.
- [x] Minor: skip columns that only occur in unsupported predicates in `infer_schema`; derive
      compression from the file name in `store`; return `Cardinality.unknown()` for tables without
      a network.

Follow-up: rebuild every stored catalog after fixes 1 and 3, because both change the
discretization stored in it.

## Decisions

- The categorical/continuous distinction is probably a bug in the reference, not a design choice.
  The paper does not mention it. We adapt the rule to support more datasets as follows:
  Time and date columns are considered numeric, as are integer, float and decimal columns. Everything
  else is categorical. For numeric columns, we apply both distinct values thresholds to determine
  the type.
  Representing only huge integer columns as categorical but everything else as continuous does not really
  make sense from a logical perspective.
- Filter literals are always cast to the column's datatype (`cast_value`), project-wide. We do
  not emulate SQL's type promotion rules (e.g. `DATE` column vs. `TIMESTAMP` literal, integer
  column vs. `3.5`), which differ between systems; small estimation errors on such predicates are
  accepted. (Decided while reviewing issue 7.)
- Algorithms follow the paper as faithfully as possible, project-wide. Obvious, fatal errors in a
  paper's algorithm are corrected; subtle shortcomings (e.g. an overlooked case that introduces a
  bias) are kept and documented, because they are properties of the approach. (Decided while
  reviewing issue 6: Algorithm 1's bias for constrained siblings is kept.)

## Not addressed

- Issue 3 (10,000-distinct-values rule on integer columns): deliberate deviation from the reference.
  Integer, float and time-like columns are all numeric, and both distinct-value thresholds apply to
  them (see Decisions). Measured cost on JOB-light: geo-mean 1.0010 → 1.1586, driven by the four
  `keyword_id` equalities. Stats-CEB and JOB are unaffected. See the Decisions section for the rationale.
