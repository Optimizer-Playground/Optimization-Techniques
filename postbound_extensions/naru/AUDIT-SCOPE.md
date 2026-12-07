# Audit scope: Naru

- **Family:** learned-cardinality
- **What the optimizer produces:** a cardinality estimate per filtered base table (selectivity from
  progressive sampling over a per-table MADE/ResMADE model × table size); `Cardinality.unknown()`
  for every intermediate with joins.
- **Critical outcome:** issues that change base-table estimates, measured as q-error, with special
  attention to (a) predicates that are translated into a wrong query region (multi-predicate
  columns, `IN`/`LIKE`/`IS NULL`, disjunctions/negations, NULL handling) and (b) selective filters
  (≤ 0.5% selectivity), where the paper reports Naru's largest advantage.
- **Paper:** `NARU-Paper.pdf`
- **Reference implementation:** `reference-implementation/`; the code path behind the paper's
  results: `train_model.py` → `made.py` (MADE/ResMADE, `--residual --direct-io --column-masking`),
  `common.py` (table/column encoding), and `eval_model.py` → `estimators.ProgressiveSampling`
  (2 000 samples), with the configurations from the reference README.

## Database and workload

- **Database:** Stats only
- **Workload:** filtered base tables of Stats-CEB via `pb.workloads.stats()`; additionally
  paper-style synthetic queries (Section 6.1.3: 5–11 filters, literals drawn from a random tuple)
  over the Stats tables, to cover selective filters.
- **Backend for measurements:** DuckDB (`stats.duckdb`); Naru only needs data and true counts, no
  planner features.
- **Benchmarks run on:** not required (no end-to-end runtimes).

## Focus areas

1. Progressive sampling: equivalence with the reference's `ProgressiveSampling` (sampling order,
   wildcard handling, renormalization, seeding), and the fractional bucket weights of our
   large-domain generalization.
2. Predicate → query region translation (`_predicates.py`, `_domain.py`): dictionary evaluation,
   three-valued logic and NULL token, inclusion-exclusion over multiple columns, unsupported
   predicates.
3. Model and training against paper and reference: input/output encodings, embedding reuse,
   direct-I/O masks and orderings (the README claims fixes there), wildcard-skipping as in the
   paper, learning rate and training budget of `NaruHyperParams.default()`.
4. Column domains: equi-depth bucketing, domain computation on the full table vs. training on a
   sample, data types (text ordering, temporal values).

## Excluded

- Everything listed as a non-goal in the README: join estimation, the Transformer architecture,
  order-agnostic training, incremental updates.
- DMV, IMDB and JOB-light: training on IMDB takes several hours, which is not feasible for this
  audit (decided by the user).
- Standalone tools (query sampler, training-data generators) and PostBOUND itself.
- The README's evaluation scripts (`localtest-naru-*.py`) are not audited themselves; their
  numbers are re-measured instead.

## Notes

- The paper's datasets (DMV, Conviva) are not used. The reference's `dmv-tiny.csv` may be used for
  quick unit-level equivalence checks only.
- Training the reference on exact domains is slow on Stats (87 min per the README, mostly
  `postHistory`); restrict columns or sample where needed and say so.
- Training can run on MPS (Apple Silicon).
- No previous audit exists.
