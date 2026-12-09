# Audit Scope

Audit date: 2026-12-08. Commit audited: `0d45b2b` (branch `devel`).

> # Audit scope: FactorJoin
>
> - **Family:** cardinality-bounds (a probabilistic upper bound: sound whenever the single-table
>   estimates are not below the truth)
> - **What the optimizer produces:** a cardinality estimate (MFV-based upper bound) per intermediate,
>   via `FactorJoinEstimator.calculate_estimate(query, intermediate)`
> - **Critical outcome:** (1) bounds below the true cardinality even though the single-table estimates
>   are exact, i.e. defects in binning, MFVs or inference rather than in the base estimator; (2) estimates
>   that differ from what the paper's method / the reference computes on the same data, in particular
>   on Stats with BayesCard and on IMDB with sampling
> - **Paper:** `FactorJoin-Paper.pdf` (SIGMOD 2023); appendices (bound derivations, GBSA details) in
>   `FactorJoin-Report.pdf` (arXiv:2212.05526)
> - **Reference implementation:** `reference-implementation/`; the code path behind the paper's results:
>   `run_experiment.py` → `Evaluation/training.py` (`train_one_stats`, `train_one_imdb`) and
>   `Evaluation/testing.py` (`test_on_stats` → `Bound_ensemble.get_cardinality_bound_one`,
>   `test_on_imdb` → `get_cardinality_bound_all`); core in
>   `Join_scheme/{binning,data_prepare,bound,join_graph}.py`, sampling in `Sampling/`
>
> Both are required. If either is missing, the audit stops and the user decides how to proceed.
>
> ## Database and workload
>
> - **Database:** Stats (primary, BayesCard single-table estimator) and IMDB (sampling estimator)
> - **Workload:** STATS-CEB via `pb.workloads.stats()` (146 queries) and JOB via `pb.workloads.job()`
>   (113 queries); all connected sub-queries with ≥ 2 tables
> - **Backend for measurements:** DuckDB (`stats.duckdb`, `imdb.duckdb`): building the catalogs, the
>   sampler, and true cardinalities only need data, and DuckDB is much faster
> - **Benchmarks (if any) run on:** Postgres (`pb.postgres.connect(".pg-connect-<db>.toml")`), only if
>   our estimates differ a lot from the reference's; then measure how the difference affects plan
>   runtimes. Otherwise no runtime benchmarks (decided 2026-12-08).
> - **IMDB measurements:** obtained fresh on our IMDB dump, never taken from the paper. Additional
>   question: does the reference on our (newer) dump perform similarly to the paper's IMDB results,
>   given that its hard-coded bins were tuned for the authors' dump?
>
> ## Focus areas
>
> In priority order. The family checklist adds to these.
>
> 1. **Bound inference** (`_factorgraph.py`): factor graph over the query's join classes, eq. 5 inside
>    variable elimination, the MFVs of messages, MFV capping, 2-D factors for tables with two keys,
>    independence for tables with more keys, elimination order, cyclic queries and self joins. Check
>    soundness against an exact oracle with exact single-table distributions, and tightness against
>    the reference's `bound.py`.
> 2. **Binning and MFV statistics** (`_binning.py`): key groups from the schema, GBSA against paper
>    Alg. 1 / report App. B and the reference, the documented gap fills (unique keys and the extra bin,
>    unseen values, split rule, last key's budget), NULL keys, MFV computation per key and bin.
> 3. **Single-table estimators** (`_base.py`, `_bayescard.py`, `_sampling.py`, and the parts of
>    `postbound_extensions.bayescard` / `preprocessing` they call): the key distribution per bin and
>    |Q(T)| including NULL keys, bin-compatible discretizers, column selection of the networks, sample
>    size and rate, filters that match no sampled row, the unfiltered exact path, literal casting.
> 4. **Estimator entry points** (`_estimator.py`, `_core.py`): `calculate_estimate` for base tables and
>    intermediates, the per-query cache (`initialize` / `cleanup`), `pre_check`, `FactorJoinSpec`
>    defaults against the paper (k = 100, 1% sampling), and `load_or_build` / `store` / `load` giving
>    identical estimates to a freshly built estimator.
>
> ## Excluded
>
> - Everything listed as a non-goal in the README.
> - Everything listed as out of scope in `IMPLEMENTATION-SCOPE.md`; its deviations and decisions are
>   settled. In particular: incremental updates (§4.3), binning methods other than GBSA, the
>   reference's hard-coded IMDB bins, n-D MFV tables.
> - Progressive sub-plan estimation (§5.2, `estimate_cardinalities` with reuse of joined factors):
>   building block 9 is still open, and the README states that every intermediate is estimated by a
>   full variable elimination.
> - Standalone tools (query sampler, training-data generators) and PostBOUND itself, unless listed
>   as a focus area above.
> - End-to-end runtime benchmarks on Postgres, unless our estimates differ a lot from the reference's
>   (see above).
>
> ## Notes
>
> - True cardinalities of all intermediates exist in `generated/cardinalities/`
>   (`intermediate-cards-stats.csv`, `intermediate-cards-job.csv`; symlinks to an external dataset).
>   Access them **only** through `pb.opt.OfflineCardinalities`, which normalizes the queries; otherwise
>   only a fraction of them are found. Spot-check them against DuckDB; if they are stale, stop and notify
>   the user (no fallback).
> - The reference ships Stats artifacts in `reference-implementation/checkpoints/` (STATS-CEB queries,
>   ground truth without filters). Its IMDB path depends on the paper's IMDB snapshot, which differs from
>   ours (see environments.md); run it on our data instead.
> - The implementation's working notes and probe scripts are in the implementation's scratch directory
>   (`NOTES.md`, `experiments/`). Pointers only, not evidence.

Deviations from the scope that turned out to be necessary:

- **Access to the true cardinalities.** The two `intermediate-cards-*.csv` files are in PostBOUND's
  workload-specific format, so they were loaded with `pb.opt.WorkloadSpecificCardinalities` (label,
  intermediate), not `OfflineCardinalities`, as clarified by the user. The `*-cards.parquet` files for
  `OfflineCardinalities` hold the same values but only cover 1,288 of 2,198 Stats and 4,379 of 71,384 JOB
  intermediates.
- **JOB truth partly recomputed (user decision).** The JOB file follows a different string collation than
  DuckDB, on which our estimators evaluate filters: 13 of 29 spot checks with a range filter on a text
  column differ from DuckDB (up to 6%), all 22 checks without such a filter match DuckDB and Postgres. The
  9,438 intermediates with a text range filter were recomputed on DuckDB (3,951 changed; median 1.0%,
  max 20.4%); the other 61,946 come from the file.
- **Postgres runtime benchmark run.** The scope's condition holds on JOB (the reference's bounds are about
  3,000× ours with exact inputs, and our shipped estimates are 0 for half of the joins), so the runtime
  benchmark was run on JOB. On Stats, ours and the reference differ by 1.2× in the median, so no benchmark.
- The scope copy above replaces the scratch directory's home-directory path with a description.

# Audit Report

**The implementation computes FactorJoin's bound correctly; every gap to the reference comes from documented
deviations, from the reference itself, or from the environment.** With exact single-table inputs, our bound
is never below the truth on any Stats intermediate, nor on any JOB intermediate whose tables join over at most
two keys. It agrees with an independent implementation of the generalized eq. 5 on 2,400 synthetic instances,
and is never below the brute-force join size on the 2,000 of them whose tables have at most two keys. I found no defect that
changes the output: issues 1–4 are documentation issues and a missing `pre_check` (moderate or minor).

**On Stats, ours as shipped is 2.7× looser than the reference in the median (6.06 vs 2.22 bound/true) but far
safer (53 vs 291 bounds below the truth).** Two documented deviations explain nearly all of the tightness gap:
the sound message MFVs (5.02 → 2.50 median with exact inputs, at the price of 104 unsafe bounds) and ordering
GBSA's keys by distinct values instead of rows (5.98 → 4.74). With both switched to the reference, ours reaches
2.64 against the reference's 2.25. The reference has a real bug: NULL keys and bin 0 share code 0, so it drops
bin 0 of every key (up to 26% of `posts.Id`'s rows); fixing it removes 57 of its 291 violations.

**On JOB, the documented "empty sample → 0" rule of the sampler dominates everything:** 49% of all joins are
estimated as exactly 0, and 33,686 of 70,407 joins (48%) are below the truth, 99.4% of them because of a zero.
A fallback that assumes one row with the unfiltered key distribution reduces this to 6,523 (that variant was
meant to reproduce the reference's rule but uses 1 row where the reference uses about 100, see the follow-up). The reference on our IMDB dump is tight on two-table joins
(median 1.34) but its progressive estimation compounds to medians of 10⁸–10¹⁶ for 7+ tables. Our dump is not
the authors' (1.4–1.9× larger tables), and the reference's hard-coded IMDB bin budgets do not materialize on
either dump (56 instead of 800 bins for `title.id` on ours). The paper reports no IMDB estimation accuracy, so
the question how the reference "performs similarly to the paper" can only be answered end-to-end. Here it does
not: on Postgres, the reference's estimates make JOB 39% slower than native estimates (the paper: 48% faster),
and ours as shipped 3.3× slower, entirely due to zero estimates; with the 1-row fallback, ours is within 6% of
native.

**Follow-up (2026-12-09):** issues 1–3 were fixed in the README, and the sampler now uses the reference's
empty-sample fallback (with an exact 0 for completely sampled tables). On JOB this leaves 429 joins below the
truth (as with exact inputs: 371), but JOB on Postgres takes 1,216 s (native: 524–602 s), because the 100-row
fallback for very selective filters misleads the join order. See the follow-up section at the end.

I didn't modify the repository. All scripts, data and results are in the artifacts directory
`2026-12-08-factorjoin-audit` (with a README).

## Results on Stats

All 1,566 STATS-CEB intermediates with ≥ 2 tables, k = 100 unless noted. "Below truth" counts bounds below the
true cardinality (in parentheses: below half of it). Ratio = bound ÷ true (both clipped to ≥ 1), so p50–p99 are
directly comparable with the paper's "bound tightness".

| Configuration | Below truth (< 0.5) | Worst | Geo. mean | p50 | p95 | p99 | Full queries: geo. mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Ours as shipped** (BayesCard) | 53 (0) | 0.61 | 8.26 | 6.06 | 443 | 9,039 | 61.2 |
| + drop `posts.LastEditorUserId` (environment) | 54 (0) | 0.62 | 8.16 | 5.98 | 429 | 8,765 | 59.3 |
| + GBSA keys ordered by rows (reference) | 52 (0) | 0.66 | 7.22 | 4.74 | 303 | 5,740 | 40.7 |
| + reference message MFVs + 2-D cell MFVs | 163 (83) | 0.016 | 4.22 | 2.64 | 124 | 2,167 | 11.2 |
| Ours, exact single-table inputs (oracle) | 0 (0) | 1.00 | 7.37 | 5.02 | 333 | 6,349 | 45.8 |
| Oracle + reference message MFVs | 104 (83) | 0.016 | 4.38 | 2.50 | 135 | 2,770 | 12.9 |
| Oracle + 2-D cell MFVs | 0 (0) | 1.00 | 7.35 | 5.02 | 325 | 6,349 | 45.3 |
| Oracle, all four changes above | 111 (85) | 0.016 | 4.05 | 2.52 | 105 | 1,869 | 9.9 |
| Reference, k = 100 (paper's k) | 291 (88) | 0.016 | 3.70 | 2.22 | 105 | 1,317 | 9.7 |
| Reference, k = 100, NULL/bin-0 fix | 234 (88) | 0.016 | 3.74 | 2.25 | 105 | 1,564 | 9.8 |
| Reference, k = 200 (reference README) | 330 (108) | 0.007 | 2.74 | 1.63 | 68 | 814 | 5.6 |
| Reference, k = 200, NULL/bin-0 fix | 262 (108) | 0.008 | 2.80 | 1.64 | 68 | 1,102 | 5.7 |
| _Paper, Table 6 (k = 100, GBSA)_ | _–_ | _–_ | _–_ | _3.3_ | _44_ | _2,782_ | _–_ |

- **Both implementations are deterministic.** A second, independent build of our catalog gives bit-identical
  estimates, and a second reference run differs by at most 2·10⁻¹⁶ (relative). Every difference in the table
  is signal.
- **Ours vs reference per intermediate** (shipped ÷ reference k = 100): p10 0.52, median 1.20, p90 16.5. Ours
  is larger on 67% of the intermediates.
- **Soundness:** ours as shipped is below the truth only where BayesCard underestimates (53 cases, worst 0.61),
  as expected from a probabilistic bound. The reference's 291 cases include 88 below half the truth; most are
  caused by its message MFVs (our oracle shows 104 with exact inputs), 57 by the NULL/bin-0 bug.
- **The residual gap** between ours with all reference choices (2.64) and the reference with the NULL fix (2.25)
  comes from the single-table estimators (BayesCard implementations) and GBSA details (split rule, bin count:
  the reference realizes 188–192 of 200 bins, ours exactly 100 + 1 extra). I did not isolate it further.
- **The paper's numbers** lie between ours and the reference's: p50 3.3 against 2.22 (reference) and 6.06
  (ours); p99 2,782 against 1,317 and 9,039. Our Stats data is the authors': the true cardinalities of all 146 full queries equal the ones the
  reference ships in `checkpoints/stats_CEB_query.sql`. The difference to the paper is therefore not data drift;
  the paper's numbers may come from a different code version than the published one.
- **Removing `posts.LastEditorUserId`** (our schema declares it a foreign key, the reference's and the paper's
  Stats schema do not) changes nothing beyond noise-free but tiny shifts (p50 6.06 → 5.98).

## Results on JOB

All 70,407 JOB intermediates with ≥ 2 tables on our IMDB dump. Same metrics as above. Ours uses the paper's
IMDB setup (1% sampling, k = 100); the reference runs its own IMDB path (`train_one_imdb`, fixed-start-key
binning with hard-coded budgets, 1% Bernoulli sample tables, progressive left-deep estimation).

| Configuration | Below truth (< 0.5) | Joins estimated 0 | Geo. mean | p50 | p95 | p99 | Full queries: below truth / geo. mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Ours as shipped** (sampling) | 33,686 (33,310) | 49.5% | 1.55 | 1.0 | 2.3·10⁶ | 9.0·10⁷ | 61 of 113 / 0.33 |
| + 1-row fallback for empty samples (variant `emptyfallback`) | 6,523 (5,549) | 1.6% | 1.6·10³ | 1.8·10³ | 1.0·10⁷ | 2.7·10⁸ | 5 / 1.1·10³ |
| After the fix: reference's fallback (2026-12-09, see follow-up) | 429 (219) | 0.2% | 2.7·10⁴ | 2.2·10⁴ | 1.9·10⁸ | 6.1·10⁹ | 3 / 2.5·10⁴ |
| Ours, exact single-table inputs (oracle) | 371 (230) | 0% | 2.9·10⁴ | 2.6·10⁴ | 1.9·10⁸ | 5.7·10⁹ | 1 / 3.8·10⁴ |
| Reference, our sub-plan paths | 3,082 (2,119) | 0% | 3.4·10⁸ | 7.8·10⁷ | 9.1·10¹⁶ | 1.4·10³⁸ | 2 / 8.2·10⁷ |
| Reference, the authors' Postgres sub-plan paths | 5,269 (3,931) | 0% | 3.6·10⁶ | 5.9·10⁵ | 8.4·10¹⁴ | 5.8·10¹⁷ | 2 / 8.0·10⁷ |

Median bound ÷ true by intermediate size:

| Tables | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 14 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ours as shipped | 1.84 | 11.7 | 35.1 | 98.5 | 183 | 1.0 | 0.0035 | 0.00045 | 0.00029 |
| Ours, exact inputs | 2.04 | 20.4 | 130 | 825 | 4.3·10³ | 6.8·10⁴ | 4.3·10⁵ | 1.9·10⁶ | 6.3·10⁶ |
| Reference | 1.34 | 29.3 | 5.3·10³ | 1.4·10⁵ | 7.9·10⁶ | 8.4·10⁸ | 2.2·10¹⁰ | 5.9·10¹¹ | 3.7·10¹³ |

- **Zero estimates are the dominant effect as shipped.** The share of joins estimated 0 grows from 8% (2 tables)
  to 90% (14 tables), because one table whose filter matches no sampled row zeroes the whole intermediate
  (e.g. `k.keyword = '…'` selects 1 of 236,627 keywords; a 1% sample almost never contains it). 99.4% of all
  violations are zeros. This is the documented deviation "filters that match no sampled row are estimated as
  0"; its measured impact is in the section on documented deviations below.
- **With exact inputs, all 371 violations involve a table with ≥ 3 join keys** in the intermediate (the
  documented independence approximation, issue 1); intermediates whose tables have at most two keys (30,779)
  have none.
- **The reference compounds much faster than ours** once more than two tables join: its progressive estimation
  treats the key groups of a sub-plan as independent and re-multiplies the bound per joined key group
  (`bound.py:384-448`). The path matters: along the authors' sub-plan paths it is 10⁶× smaller for 10% of the
  intermediates, but still at a median of 5.9·10⁵.
- **Estimation time:** ours as shipped spends 1,289 s on the 71,384 JOB estimates (mostly `ORDER BY random()`
  over full tables per sampled call, `_sampling.py:161`); the reference spends 4.6 s, because its samples are
  materialized beforehand.

### Does the reference on our dump perform like the paper's IMDB setup?

- **The paper reports no IMDB estimation accuracy**, only end-to-end runtimes (Table 4), so there is no estimate
  level number to compare against.
- **Our dump differs from the authors' JOB snapshot.** The authors' shipped `checkpoints/gt_no_filter.pkl` holds
  the standard JOB sizes (e.g. `title` 2,528,312 rows, `cast_info` 36,244,344); ours is 1.37–1.90× larger in all
  large tables (`title` 4,736,114, `cast_info` 63,475,827, `movie_companies` 1.90×), the small dimension tables
  and `complete_cast`/`movie_link` are identical.
- **The hard-coded bin budgets do not materialize.** On our dump the reference's fixed-start-key binning yields
  56 bins for `title.id` (budget 800), 25 for `name.id` (100), 82 for `keyword.id` (100), 71 for `info_type.id`
  (100). The authors' own shipped checkpoint has 74 for `title.id`, i.e. it was not built with the README's
  configuration either. The "tuned" budgets therefore barely influence the result on either dump; the
  bin count is limited by the equal-frequency start binning over very skewed keys.
- End-to-end, see the runtime section.

## Runtime on Postgres (JOB)

All 113 JOB queries on Postgres, with the estimates of each configuration injected for every intermediate.
Postgres picks join order and operators from them. One run per query after prewarming, 300 s timeout (no query
timed out in the audit runs; a timeout counts as 300 s). Times are execution times; "÷ native" is the geometric
mean of the per-query ratio.

| Configuration | Total (s) | ÷ true total | Geo. mean ÷ native | Queries > 2× slower / > 2× faster than native |
| --- | --- | --- | --- | --- |
| Postgres native estimates | 524 | 1.13 | 1.00 | – |
| Postgres native estimates, rerun on 2026-12-09 | 602 | 1.30 | 1.16 | 1 / 0 |
| True cardinalities | 462 | 1.00 | 0.92 | 11 / 14 |
| **Ours as shipped** | **1,749** | **3.78** | **1.57** | **37 / 17** |
| + 1-row fallback for empty samples (variant `emptyfallback`) | 552 | 1.20 | 1.24 | 28 / 17 |
| After the fix: reference's fallback (2026-12-09) | 1,216 (1 timeout) | 2.63 | 1.79 | 42 / 11 |
| Reference, our sub-plan paths | 730 | 1.58 | 1.71 | 41 / 10 |

- **As shipped, zero estimates cost 3.8× the runtime of true cardinalities.** All 10 queries that take more than
  60 s are queries whose full-query estimate is 0 (e.g. 17b–17f and 16b: about 124 s each instead of 6–15 s
  natively); the 76 queries with a zero full-query estimate take 1,552 s instead of 285 s natively, the other 37
  take 197 s (native 239 s).
- **With a 1-row fallback for empty samples, ours is close to native** (552 s vs 524 s), and faster than the
  reference's own estimates (730 s). With the reference's actual rule (about 100 rows), it is not (1,216 s); see
  the follow-up.
- **The reference's estimates on our dump are 39% slower than native** (730 s vs 524 s; geo. mean 1.71×). In the
  paper's Table 4 (JOB, execution time), FactorJoin is 48% faster than Postgres (1,272 s vs 2,451 s; true
  cardinalities 358 s). This does not reproduce on our setup. The comparison is limited in three ways. First,
  there is much less to gain here: true cardinalities beat native estimates by 12% (462 s vs 524 s), not by 85%.
  Second, the dump differs (see above). Third, the reference produces no base-table estimates, so Postgres' own
  were used for them. This favours the reference: e.g. its `keyword` table gets Postgres' estimate for a
  single-keyword filter instead of the 100 rows its sampler would assume.
- Single run per query: per-query differences below 2× are within run-to-run noise (e.g. `19d` took 38.8 s with
  native estimates but 16–17 s in every other configuration with a similar plan), and only totals and the
  counts above should be read. Rerunning the native configuration a day later gave 602 s instead of 524 s, so
  totals vary by about 15% between runs.

## How the evidence was produced

- **Data / measurements:** DuckDB copies of Stats and IMDB from the repository; truth as described in the scope
  deviations (Stats: 2,198 intermediates, 58 of 58 spot checks match DuckDB; JOB: 71,384 intermediates). Every
  connected intermediate of every query was estimated once (`initialize` per query, `calculate_estimate` per
  intermediate, `cleanup`). Both implementations are deterministic on Stats (noise floor 0); our JOB sampling is
  random per call and was run once per configuration, so JOB differences below 2× between our configurations
  should not be interpreted.
- **Ours:** `FactorJoinEstimator.load_or_build` with `FactorJoinSpec` defaults (BayesCard on Stats, `"sampling"`
  on JOB); a second run reloads the stored catalog (all 2,198 Stats estimates identical to the fresh build). The
  oracle replaces the single-table estimators by exact filtered key distributions computed on DuckDB, on the
  same catalog. Variants are monkeypatches applied before building (`scripts/variants.py`): `dropled`,
  `rowsorder`, `pk99` (keys with ≥ 99% distinct values count as unique; no effect on Stats, identical numbers),
  `refmsg`, `cell2d`, `emptyfallback`. A synthetic probe compares our variable elimination against a brute-force
  join count and an independent loop-based implementation of the generalized eq. 5 (chains, triangle, double
  edge, three-way, star with three keys; 400 instances each).
- **Reference:** unmodified copy, Python 3.8, pomegranate 1.0.4 (its version check is a string comparison that
  needs ≥ 1.0), sqlparse 0.4.1 (`Sampling/utils/parse_sql.py` fails with 0.5). Stats: our data exported in its
  CSV layout, `convert_time_to_int`, `train_one_stats(n_dim_dist=2, "greedy", seed=0)`, then
  `get_cardinality_bound_one` on every intermediate, written in its own query syntax from its
  `checkpoints/stats_CEB_query.sql`. Patch `nullfix` (only where named): greedy bins stored as 1..k so that
  code 0 is only NULL, with the read side shifted back. IMDB: `train_one_imdb` (hard-coded budgets,
  `fixed_start_key`, 10⁶-row key samples, `n_dim_dist=1`, fresh model folder), its Postgres sample tables
  emulated in a separate DuckDB file (Bernoulli 1%, all rows below 1,000, `_bin` columns as in
  `create_binned_cols`), its own `get_binned_sqls` on its own `IMDB-JOB/*.sql`, then `get_cardinality_bound_all`.
  It only accepts left-deep sub-plan lists, so every intermediate S gets the entry (t, S − {t}) with t the
  alphabetically largest alias whose removal keeps S connected; a second run uses the authors' own lists
  (`derived_query_file.pkl`; 2,352 of their sub-plans are joins implied by equivalence classes, e.g. `an ⋈ pi`
  without `n`, which our intermediate set does not contain and which were dropped).
- **Runtime benchmark:** `scripts/bench_job_postgres.py <config>` on the Postgres IMDB instance through
  `pb.bench.execute_workload`. The estimates of a configuration are wrapped in `pb.opt.WorkloadSpecificCardinalities`
  as the only stage of a `MultiStageOptimizationPipeline`, which passes them to Postgres as pg_lab `Card` hints for
  every intermediate and base table. Intermediates without an estimate fall back to Postgres' native estimate;
  for the reference, this covers all base tables. Estimates are clipped to [0, 9·10¹⁸] (int64), which affects
  only the reference. One repetition after prewarming, 300 s timeout. Summary: `scripts/analyze_bench_job.py`.
- **Not done:** no runtime benchmark on Stats (differences too small, see scope); the residual Stats gap of
  2.64 vs 2.25 was not decomposed; JOB sampling noise was not measured by repeated runs.

## Where the paper and the reference disagree

| Topic | Paper | Reference | Ours |
| --- | --- | --- | --- |
| Bins per key group | k = 100 (best end-to-end) | 200 (Stats README); hard-coded per group on IMDB (`title.id` 800, …) | k = 100 |
| GBSA key order | decreasing domain size | decreasing number of rows (`binning.py:374-384`) | distinct values (paper) |
| GBSA split | dichotomize the top-variance bins | `assign_bins_by_var` with Jenks multi-splits | exact minimum-SSE dichotomy |
| IMDB binning | GBSA | `fixed_start_key` approximation on 10⁶-row key samples, MFVs scaled by the sample rate | GBSA on full data |
| Unique keys | – | ≥ 99% distinct (Stats), ≥ n − 10 distinct (IMDB) | exactly unique |
| Values only in unique keys | – | bin 0 in the greedy path (`binning.py:577-593`), extra bin in `bucketize_PK` (other paths) | extra bin |
| NULL keys | – | Stats: code 0, shared with bin 0, so bin 0 is dropped (bug, issue in F); IMDB sampling: NULL → bin 0 | no bin |
| MFVs of 2-key factors | 1-D per key | cell-wise 2-D (`twod_bin_modes`) | 1-D (paper) |
| MFV of a message | "corresponding MFV counts" multiplied (ambiguous once a bin is summed out) | Stats: base 1-D MFV of the remaining key only; IMDB: product of the capped MFVs of the same key group, others unchanged | remaining MFV × max MFV of the eliminated key (sound) |
| Variables | equivalent join keys | key groups of the schema | join classes of the query |
| Sub-plan estimation | VE per query; progressive reuse (§5.2) | Stats: full VE; IMDB: progressive, left-deep only, `res == 0 → 10` | full VE per intermediate |
| Tables with > 2 keys | – | independence (IMDB, `n_dim_dist=1` for all keys) | 2-D for 2 keys, independence beyond |
| Sampling | 1% uniform | Bernoulli sample tables materialized once; empty result → unfiltered distribution with table size 1; size capped at the table size | fresh `ORDER BY random() LIMIT n` per call; empty → 0 |

- **The message MFV is the disagreement that matters most on Stats.** The paper's wording leaves it open, the
  reference's choice is unsound (104 violations with exact inputs, worst 0.016) but halves the median
  (5.02 → 2.50). Ours is sound. This is a documented and settled decision.
- **Key order** is the second largest effect (p50 5.98 → 4.74, p99 8,765 → 5,740 with rows). Ordering by
  distinct values makes `postHistory.PostId` the start key of the posts group; 99% of `comments.PostId`'s and
  97% of `votes.PostId`'s rows then lie in bins whose MFV exceeds twice the bin mean.
- **2-D cell MFVs** change nothing measurable (p95 333 → 325 with exact inputs).
- **The sampling fallback** decides whether half of JOB is estimated as 0 (see below).

## Documented deviations: measured impact

These are settled decisions and therefore not issues. Their impact is recorded so that the maintainers can
decide whether the documentation should mention it.

- **Empty samples are estimated as 0** (README "Sampling", `_sampling.py:122`): 49.5% of the JOB joins are 0,
  33,686 of 70,407 joins and 61 of 113 full queries are below the truth. The reference's fallback (unfiltered
  distribution with table size 1) reduces this to 1.6% zeros and 6,523 violations (5 full queries), at a median
  ratio of 1,750. The README calls the zero "inherent to the paper's uniform sampling"; it is, but the paper
  evaluates IMDB only end-to-end with the reference's fallback in place. (The 1-row fallback measured here
  under-states the reference's rule, which assumes about 100 rows; the deviation was removed after the audit,
  see the follow-up.)
  End-to-end on Postgres, JOB takes 1,749 s with the zeros against 552 s with the fallback (native estimates
  524 s, true cardinalities 462 s).
- **Sound message MFVs** (README "MFVs of joined tables"): Stats median 2.0× looser than the reference's rule
  with exact inputs (5.02 vs 2.50), p99 2.3× (6,349 vs 2,770), and 0 instead of 104 violations.
- **Key order by distinct values** (README "GBSA"): Stats median 1.26× looser than ordering by rows (5.98 vs
  4.74), p99 1.53×.
- **1-D MFVs for 2-key factors** (README "MFVs of 2-D factors"): no measurable effect.

## A. Bound inference

Our variable elimination matches the brute-force join count and an independent implementation of the
generalized eq. 5 on all 2,000 synthetic instances whose tables have at most two keys (0 mismatches, 0
violations), including cyclic queries and parallel edges. With exact inputs it has 0 violations on all 1,566
Stats intermediates. MFV capping, 2-D factors, the elimination order (the reference's heuristic including its
tie-break quirk) and cyclic and self joins behave as described. The only soundness gap is issue 1.

**1. The README presents the bound as sound whenever the single-table estimates are not too low, but the
independence split of tables with > 2 keys also breaks it with exact inputs — moderate (documentation).**

- **Where:** `README.md:23-24` ("it is a true upper bound as long as the single-table estimates do not
  under-estimate"), `README.md:222-225`; mechanism in `_factorgraph.py:387-398`.
- **What happens:** a table that joins over three or more keys is split into 1-D factors whose product
  `|Q(T)| · Π P(key_i)` assumes independent keys. If the keys are positively correlated, the joint mass in the
  bins that actually join is underestimated, even with exact marginals.
- **Evidence:** synthetic three-key star: 5 of 400 instances below the truth, worst 0.31. JOB with exact inputs:
  371 of 39,628 intermediates that contain a table with ≥ 3 join keys are below the truth (230 below half,
  worst 2.4·10⁻⁴); 0 of 30,779 without such a table (`results/probe_job_oracle_violations.txt`).
- **Impact:** no change in output; users relying on the documented guarantee (e.g. for bound-based plan
  pruning) get unsafe bounds on JOB.
- **Fix:** state in the README (High-level description and "More than two keys") that the bound is only an
  upper bound for tables with at most two keys in the query, even with exact single-table estimates.

## B. Binning and MFV statistics

GBSA follows the paper with the documented gap fills: unique keys set aside, keys by distinct values, first key
equal-depth over sorted frequencies, unseen values to the closest current-key mean, exact minimum-variance
dichotomies, the last key takes the rest of the budget, one extra bin for values only in unique keys. On Stats
both groups cover every value, have no empty bins and use exactly 100 (+1) bins. MFVs are exact per key and bin,
NULL keys are in no bin. On JOB some groups stay far below the budget (`info_type` 21 bins, because the skewed
first key cannot be cut into more equal-depth chunks and the last key has too little variance to split); the
two-table `it ⋈ mi` bounds are nevertheless exact in the median (1.00), so this has no visible effect.

**2. The README attributes the extra bin for primary-key-only values to the reference, whose GBSA path puts
them into bin 0 — minor.**

- **Where:** `README.md:209-212` ("Gaps of the pseudocode are filled from the reference: … an extra bin"),
  `_binning.py:271-273` ("as in the reference's `Bucket_group.bucketize_PK`"); reference `Join_scheme/binning.py:400-405` (greedy →
  `bin_all_data_with_existing_binning`, which assigns leftovers to bin 0, `binning.py:590-593`) vs
  `Bucket_group.bucketize_PK` (used by `sub_optimal` / `fixed_start_key`).
- **What happens / Evidence:** by inspection. On Stats, 28% of `users.Id` values are never referenced; in the
  reference they land in bin 0 (and are then dropped by the NULL/bin-0 bug, which is harmless for them).
- **Impact:** none on output; our choice is the sound and tighter one.
- **Fix:** say "as in the reference's non-greedy binning paths (`bucketize_PK`); its GBSA path uses bin 0".

## C. Single-table estimators

BayesCard factors use bin-compatible discretizers (NULL code = n_bins, dropped from the key distribution) and
exact inference; on Stats they cause the only violations of the shipped estimator (53, worst 0.61), fewer than
the reference's BayesCard (234 with the NULL fix). Base-table median q-error is 1.0 on both workloads. The
sampler scales correctly by `|T| / sample_size`, uses exact distributions for unfiltered tables, and casts
nothing itself (filters are evaluated in the database). The zero rule for empty samples is documented (see
above).

**3. The README claims the sampler is "consistent within one query", but every call draws a new sample —
minor.**

- **Where:** `README.md:236-237` vs `_sampling.py:16-20` (docstring: "estimates of different calls are not
  consistent with each other") and `_sampling.py:161-173`.
- **What happens:** the per-query cache (`_CachedEstimator`) only reuses results for identical (filters, keys)
  requests. The same table queried with a different key set (one key in a two-table intermediate, two keys in a
  larger one) and every `total_cardinality` call of a table with > 2 keys draw independent samples.
- **Evidence:** by inspection.
- **Impact:** not measured separately; it adds sampling noise between the intermediates of one query.
- **Fix:** replace "(consistent within one query)" by "(cached per query for identical requests)".

## D. Entry points and persistence

`load_or_build` builds and stores, a reload gives identical estimates for all 2,198 Stats intermediates, and
the spec defaults match the paper (k = 100, 1% sampling, BayesCard on Stats).

**4. There is no query-specific `pre_check`, although `IMPLEMENTATION-SCOPE.md` relies on it; a non-equi join
is silently estimated as a cross product — minor.**

- **Where:** `IMPLEMENTATION-SCOPE.md:117` ("rejected by the estimator's `pre_check`"; row 5 marks it "by user
  later"); `_factorgraph.py:138-143`.
- **What happens:** `pre_check()` is PostBOUND's default (database check only). `p.Id < c.PostId` passes
  `all_binary_predicates` but forms no join class, so the two tables become independent factors.
- **Evidence:** `results/probe_unsupported.txt`: non-equi join estimated 1.6·10¹⁰ (cross product; true
  7.8·10⁹), disjunctive, outer and non-key joins raise `ValueError` at estimation time.
- **Impact:** the cross product is still an upper bound, so no unsafe output; the failure modes are late errors
  instead of a rejected query.
- **Fix:** implement the planned `pre_check` (equi-joins between keys of one key group, no outer joins, no
  disjunctive joins).

## F. Other findings

- **Reference bug: NULL keys and bin 0 share code 0 on Stats** (`Join_scheme/data_prepare.py:408-413, 470-474`,
  `BayesCard/Models/BN_single_model.py:54-57`): `id_exist_null` is true even for `posts.Id` and `users.Id`, and
  `query_id_prob` drops state 0, i.e. bin 0. Without filters the BN returns 74% of `posts.Id`'s rows and 70% of
  `users.Id`'s at k = 200 (82% / 72% at k = 100); the fix restores 100% and removes 57 of 291 violations at
  k = 100. Not ours to fix; relevant when comparing against the reference's numbers.
- **Reference environment:** the pomegranate version check is a string comparison (`"0.14.8" < "1.0"` is false),
  `parse_sql` needs sqlparse < 0.5, and evaluating the IMDB model before importing `Evaluation.training` fails
  with a circular import. All three were worked around in the harness without code changes.
- **Environment, Stats schema:** our Stats schema declares `posts.LastEditorUserId` as a foreign key (7 keys in
  the users group; the paper's and the reference's schema have 6). Negligible effect (see the Stats table).
- **Environment, IMDB dump:** ours is a newer, 1.4–1.9× larger IMDB than the JOB snapshot (see the JOB section);
  numbers are not comparable to anything measured on the standard snapshot.
- **Sampling cost:** the sampler sorts the full table by `random()` for every filtered request; JOB estimation
  takes 1,289 s (≈ 18 ms per intermediate) versus milliseconds for BayesCard. Not a fidelity issue.

# Suggested fix order

- [x] Issue 1: state in the README that tables with > 2 join keys make the bound unsafe even with exact inputs.
- [ ] Issue 4: implement the planned query-specific `pre_check` (until then, the README's "Supported Queries"
  describes the current behaviour).
- [x] Minor: README wording on the PK-only extra bin (issue 2) and on sampler consistency (issue 3).

Follow-up decision (not a code fix): whether to keep "empty sample → 0" on IMDB. Decided on 2026-12-09: replaced
by the reference's fallback, see the follow-up section.

## Not addressed

None.

# Follow-up (2026-12-09)

Changes made after the audit, on top of commit `0d45b2b` (not yet committed when measured):

- **README:** issues 1–3 fixed. "Supported Queries" now describes how unsupported joins currently behave
  (issue 4). A new deviation "Empty samples" describes the new rule.
- **Sampler (user decision):** if no sampled row satisfies a table's filters, `RandomSampler` follows the
  reference (`load_sample.py:41-44`): one sampled row (`|T| / sample size` rows, i.e. 100 for large tables at
  1%), distributed like the unfiltered key distribution, keeping the share of NULL keys. Tables that are
  sampled completely (at most `min_sample_size` rows) return an exact 0 instead (user decision: a known 0 is
  used); the reference uses up to 100 rows there. The reference's second zero rule (a zero join step becomes 10,
  `bound.py:421-424`) is part of its progressive estimation and was not ported.

**Correction to the audit:** the variant `emptyfallback` used to measure "the reference's fallback" scales the
unfiltered distribution to 1 row. The reference's `table_len = 1` counts sampled rows and is divided by the
sampling rate afterwards, i.e. it means about 100 rows. The variant's numbers (6,523 violations, 552 s) are
therefore those of a 1-row fallback, not of the reference's rule. They are kept above under that name.

Measured with the repository code (fresh catalog `job-fixed`, same setup as the audit runs):

| Configuration | Below truth (< 0.5) | Joins estimated 0 | p50 | p99 | Full queries below truth | JOB on Postgres |
| --- | --- | --- | --- | --- | --- | --- |
| Before (as shipped) | 33,686 (33,310) | 49.5% | 1.0 | 9.0·10⁷ | 61 | 1,749 s |
| 1-row fallback (`emptyfallback`) | 6,523 (5,549) | 1.6% | 1.8·10³ | 2.7·10⁸ | 5 | 552 s |
| **After: reference's fallback** | **429 (219)** | **0.2%** | **2.2·10⁴** | **6.1·10⁹** | **3** | **1,216 s** |
| Exact single-table inputs (oracle) | 371 (230) | 0% | 2.6·10⁴ | 5.7·10⁹ | 1 | – |
| Postgres native estimates | – | – | – | – | – | 524 s / 602 s (rerun) |

- **Accuracy: the fix works.** The estimates are now almost as safe as with exact single-table inputs (429 vs
  371 violations; median 2.2·10⁴ vs 2.6·10⁴). Of the 150 joins still estimated as 0, 24 are truly empty and 39
  are 0 even with exact inputs. The other 87 have a non-empty sample whose matching rows have no joining key
  value (e.g. 13c: the 5 sampled `title` rows that match have no `kind_id` matching `kind_type`'s filter); the
  fallback deliberately does not apply there, as in the reference.
- **Runtime: worse than the 1-row variant.** JOB takes 1,216 s with one timeout (29c, counted as 300 s),
  against 552 s with the 1-row fallback and 1,749 s before. The cause is the fallback size for very selective
  filters: e.g. `k.keyword = '…'` matches 1–3 rows but is now estimated as 100, which raises every intermediate
  containing `k` about 100× (16b: `k ⋈ mk` 3,347 instead of 33; true 43,700). In 16b, Postgres then no longer
  applies the selective `k ⋈ mk ⋈ t` part first: it joins `cast_info` (63 M rows) with `name` and `aka_name`
  before (49 s instead of 15 s natively); 29c changes from 1.7 s natively to the 300 s timeout. The 1-row
  variant happens to match these filters' true sizes better.
- This is the reference's rule reproduced as intended (paper fidelity). Its runtime cost on JOB is a property of
  the reference's fallback size, not a defect of the port. Not measured: whether the reference itself shows the
  same effect when it estimates its own base tables (in its benchmark configuration, Postgres estimated them).

Artifacts: `data/fixed-sampling.diff` (the sampler change as measured), `results/est-job-fixed.parquet`,
`results/summary-job-fixed.json`, `results/bench-job-fixed.csv`, `results/bench-job-native-rerun.csv`,
`results/bench-job-summary.txt`.
