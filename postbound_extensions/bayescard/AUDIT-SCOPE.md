# Audit scope: BayesCard

- **Family:** learned-cardinality
- **What the optimizer produces:** a cardinality estimate per filtered base table, from one
  Bayesian network (Chow-Liu tree over discretized columns) per table.
- **Critical outcome:** issues that change the base-table estimates, measured as q-error on the
  single-table selections of the target workloads. Pay special attention to predicate-to-evidence
  translation (equality and range predicates on binned columns, NULLs), since it decides which
  probability mass the network is asked for.
- **Paper:** `BayesCard-Paper.pdf` (arXiv 2012.14743v2)
- **Reference implementation:** `reference-implementation/`; the code path behind the paper's
  single-table results: `run_experiment.py --generate_models` / `--evaluate_cardinalities` with
  `--learning_algo chow-liu --max_parents 1 --sample_size 200000 --infer_algo exact-jit`, i.e.
  `Models/BN_single_model.py`, `Models/Bayescard_BN.py`, `Models/tools.py` (discretization),
  `Pgmpy/inference/ExactInference.py` (VE), and `Evaluation/` for query parsing.

## Database and workload

- **Database:** IMDB (primary), Stats (secondary)
- **Workload:** the base-table selections of JOB-light (`pb.workloads.job_light()`) and Stats-CEB
  (`pb.workloads.stats()`): every filtered table of every query, estimated in isolation.
- **Backend for measurements:** DuckDB (`imdb.duckdb`, `stats.duckdb`); cardinality work does not
  need Postgres.
- **Benchmarks run on:** not required

## Focus areas

1. Discretization and predicate-to-evidence weights (`_discretize.py`, `_weights.py`,
   `Predicate2EvidenceWalker`): MCV codes, equal-frequency tail bins, quantile bins, in-bin
   frequencies, range coverage, NULL codes, out-of-range values, type detection.
2. Structure learning and parameter fitting (`_bn.py`): mutual information, Chow-Liu tree and its
   orientation, CPT estimation (sample vs. full table, smoothing, empty parent states).
3. Inference: exact variable elimination and progressive sampling (`_sampling.py`, paper Alg. 1)
   against each other and against the reference.
4. Entry points and persistence: `infer_schema`, `from_schema`, `load_or_build`, store → load
   gives identical estimates.

## Excluded

- Standalone tools (query sampler, training-data generators) and PostBOUND itself.
- Everything multi-table: join estimation (FLAT Theorem 2), fanout attributes, ensemble
  construction (paper Alg. 2), and the reference's per-relationship IMDB ensembles. Our
  implementation is single-table by design.
- The FactorJoin integration (`key_columns`, pre-built discretizers, `key_distribution`) beyond
  checking that it does not break the default single-table path; it belongs to a FactorJoin audit.
- Structure learners other than Chow-Liu (exact/greedy DAG, junction tree) and inference
  back-ends other than exact VE and progressive sampling (BP, JIT/torch compilation as a
  performance feature).
- The reference's hard-coded JOB-light `n_distinct` corrections in `build_meta_info`
  (workload-tuned, deliberately not ported).

## Notes

- There is no BayesCard README yet, so there is no documented list of non-goals; the exclusions
  above stand in for it.
- The paper's single-table datasets (DMV, Census) are not available locally. The reference is run
  on our own IMDB / Stats tables instead, through `Bayescard_BN` directly (bypassing the
  per-relationship IMDB pipeline).
- Our IMDB snapshot is newer than the paper's; true cardinalities are available at
  `generated/cardinalities` via `pb.opt.WorkloadSpecificCardinalities`, so this only matters when
  comparing against numbers printed in the paper.
- Earlier design notes and probes from the implementation phase (discretization review) exist
  outside the repository; their findings are re-verified, not assumed.
- No previous audit.
