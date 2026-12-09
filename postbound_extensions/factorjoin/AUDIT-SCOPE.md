# Audit scope: FactorJoin

- **Family:** cardinality-bounds (a probabilistic upper bound: sound whenever the single-table
  estimates are not below the truth)
- **What the optimizer produces:** a cardinality estimate (MFV-based upper bound) per intermediate,
  via `FactorJoinEstimator.calculate_estimate(query, intermediate)`
- **Critical outcome:** (1) bounds below the true cardinality even though the single-table estimates
  are exact, i.e. defects in binning, MFVs or inference rather than in the base estimator; (2) estimates
  that differ from what the paper's method / the reference computes on the same data, in particular
  on Stats with BayesCard and on IMDB with sampling
- **Paper:** `FactorJoin-Paper.pdf` (SIGMOD 2023); appendices (bound derivations, GBSA details) in
  `FactorJoin-Report.pdf` (arXiv:2212.05526)
- **Reference implementation:** `reference-implementation/`; the code path behind the paper's results:
  `run_experiment.py` → `Evaluation/training.py` (`train_one_stats`, `train_one_imdb`) and
  `Evaluation/testing.py` (`test_on_stats` → `Bound_ensemble.get_cardinality_bound_one`,
  `test_on_imdb` → `get_cardinality_bound_all`); core in
  `Join_scheme/{binning,data_prepare,bound,join_graph}.py`, sampling in `Sampling/`

Both are required. If either is missing, the audit stops and the user decides how to proceed.

## Database and workload

- **Database:** Stats (primary, BayesCard single-table estimator) and IMDB (sampling estimator)
- **Workload:** STATS-CEB via `pb.workloads.stats()` (146 queries) and JOB via `pb.workloads.job()`
  (113 queries); all connected sub-queries with ≥ 2 tables
- **Backend for measurements:** DuckDB (`stats.duckdb`, `imdb.duckdb`): building the catalogs, the
  sampler, and true cardinalities only need data, and DuckDB is much faster
- **Benchmarks (if any) run on:** Postgres (`pb.postgres.connect(".pg-connect-<db>.toml")`), only if
  our estimates differ a lot from the reference's; then measure how the difference affects plan
  runtimes. Otherwise no runtime benchmarks (decided 2026-12-08).
- **IMDB measurements:** obtained fresh on our IMDB dump, never taken from the paper. Additional
  question: does the reference on our (newer) dump perform similarly to the paper's IMDB results,
  given that its hard-coded bins were tuned for the authors' dump?

## Focus areas

In priority order. The family checklist adds to these.

1. **Bound inference** (`_factorgraph.py`): factor graph over the query's join classes, eq. 5 inside
   variable elimination, the MFVs of messages, MFV capping, 2-D factors for tables with two keys,
   independence for tables with more keys, elimination order, cyclic queries and self joins. Check
   soundness against an exact oracle with exact single-table distributions, and tightness against
   the reference's `bound.py`.
2. **Binning and MFV statistics** (`_binning.py`): key groups from the schema, GBSA against paper
   Alg. 1 / report App. B and the reference, the documented gap fills (unique keys and the extra bin,
   unseen values, split rule, last key's budget), NULL keys, MFV computation per key and bin.
3. **Single-table estimators** (`_base.py`, `_bayescard.py`, `_sampling.py`, and the parts of
   `postbound_extensions.bayescard` / `preprocessing` they call): the key distribution per bin and
   |Q(T)| including NULL keys, bin-compatible discretizers, column selection of the networks, sample
   size and rate, filters that match no sampled row, the unfiltered exact path, literal casting.
4. **Estimator entry points** (`_estimator.py`, `_core.py`): `calculate_estimate` for base tables and
   intermediates, the per-query cache (`initialize` / `cleanup`), `pre_check`, `FactorJoinSpec`
   defaults against the paper (k = 100, 1% sampling), and `load_or_build` / `store` / `load` giving
   identical estimates to a freshly built estimator.

## Excluded

- Everything listed as a non-goal in the README.
- Everything listed as out of scope in `IMPLEMENTATION-SCOPE.md`; its deviations and decisions are
  settled. In particular: incremental updates (§4.3), binning methods other than GBSA, the
  reference's hard-coded IMDB bins, n-D MFV tables.
- Progressive sub-plan estimation (§5.2, `estimate_cardinalities` with reuse of joined factors):
  building block 9 is still open, and the README states that every intermediate is estimated by a
  full variable elimination.
- Standalone tools (query sampler, training-data generators) and PostBOUND itself, unless listed
  as a focus area above.
- End-to-end runtime benchmarks on Postgres, unless our estimates differ a lot from the reference's
  (see above).

## Notes

- True cardinalities of all intermediates exist in `generated/cardinalities/`
  (`intermediate-cards-stats.csv`, `intermediate-cards-job.csv`; symlinks to an external dataset).
  Access them **only** through `pb.opt.OfflineCardinalities`, which normalizes the queries; otherwise
  only a fraction of them are found. Spot-check them against DuckDB; if they are stale, stop and notify
  the user (no fallback).
- The reference ships Stats artifacts in `reference-implementation/checkpoints/` (STATS-CEB queries,
  ground truth without filters). Its IMDB path depends on the paper's IMDB snapshot, which differs from
  ours (see environments.md); run it on our data instead.
- The implementation's working notes and probe scripts are in `~/.claude/claude-scratch/factorjoin/`
  (`NOTES.md`, `experiments/`). Pointers only, not evidence.
