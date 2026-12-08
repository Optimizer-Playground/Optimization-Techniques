# Implementation scope: FactorJoin

- **Paper:** `FactorJoin-Paper.pdf`, Wu et al., SIGMOD 2023 (PACMMOD 1(1), Art. 41); technical report with appendices
  (bound derivations, GBSA details): `FactorJoin-Report.pdf` (arXiv:2212.05526)
- **Reference implementation:** `reference-implementation/`; code path behind the paper's results:
  `run_experiment.py` → `Evaluation/training.py` (`train_one_stats`, `train_one_imdb`) and `Evaluation/testing.py`
  (`test_on_stats` → `Bound_ensemble.get_cardinality_bound_one`, `test_on_imdb` → `get_cardinality_bound_all`);
  core in `Join_scheme/{binning,data_prepare,bound,join_graph}.py`, sampling in `Sampling/`
- **Kind of optimizer:** cardinality estimator (probabilistic upper bound), implementing PostBOUND's
  `CardinalityEstimator` (`calculate_estimate`, later `estimate_cardinalities`)
- **Closest existing optimizer in the playground:** BayesCard (default single-table model, persistence, spec pattern);
  LpBound / SafeBound for the bound-estimator structure
- **Downstream users:** none. FactorJoin is itself the downstream user of BayesCard's hooks
  (`NetworkSpec.key_columns` + pre-built `discretizers`, `BayesNetwork.key_distribution`)

## Approach in one paragraph

FactorJoin estimates a join query using only single-table statistics. Offline, it groups the join keys that are
connected through PK/FK relationships into key groups and splits each group's values into k bins, shared by all keys of
the group (GBSA). For every key and bin it stores the count of the bin's most frequent value (MFV). Online, the query
becomes a factor graph: one variable per join class, one factor per table. A table's factor is its estimated row count
per key bin under the table's filters, obtained from a pluggable single-table estimator (BayesCard by default for
STATS, 1% sampling for IMDB-JOB). Variable elimination sums out the join classes, and every per-bin sum is replaced by
the MFV bound of eq. 5: the product of the MFV counts times the smallest count/MFV ratio over the joined keys. The
result is an upper bound that can still be wrong, because the counts are estimates. All sub-plans of a query can
be estimated bottom-up by caching joined factors (§5.2).

## Building blocks

Owner "user → Claude": the user designs the interface, Claude implements it. Claude starts a component only when the
user asks for it explicitly.

| # | component | paper / reference | module | owner | status |
| - | --------- | ----------------- | ------ | ----- | ------ |
| 1 | Bin selection: key groups from `DatabaseSchema.join_equivalence_classes()` (`bins_from_schema` → `determine_key_bins`) and GBSA (`greedy_bin_selection` / `gbsa`, paper Alg. 1 / report Alg. 2, gaps filled from the reference) | §3.3, §4.2, report App. B / `binning.py:129, 161-406` | `_binning.py` | user (interface) → Claude (GBSA) | done (GBSA, `Binning` type with `.npz` persistence) |
| 2 | MFV statistics: 1-D per key, 2-D per bin cell for tables with two keys | §4.1 / `data_prepare.py:219-264`, `binning.py:577` | `_binning.py` (`calculate_mfvs`, `KeyStatistics.compute`) | user → Claude | done (1-D MFVs precomputed offline) |
| 3 | Single-table estimator protocol, callback construction, BayesCard adapter | §3.3 / `Bayescard_BN.py:536` | `_base.py`, `_bayescard.py` | user (protocol) → Claude (adapter) | done |
| 4 | Query → factor graph over the query's join classes; bound inference (eq. 5 inside VE, elimination order) | §3.1, §4.1, Lemma 1, report App. A / `bound.py:133-270`, `join_graph.py` | `_factorgraph.py` | user → Claude | done (VE with eq. 5, reference elimination order) |
| 5 | Forward pass: `FactorJoinEstimator.calculate_estimate`, per-query cache in `initialize()` | §3.3 | `_estimator.py` | user → Claude | done (full VE per intermediate, single-table results cached per query; `pre_check` by user later) |
| 6 | Sampling estimator (uniform sample drawn per call via `ORDER BY random() LIMIT n`, exact distribution without filters) | §6.1 / `Sampling/` | `_sampling.py` | user draft, Claude improves | done (`RandomSampler`) |
| 7 | `FactorJoinSpec`: k, estimator kind (`bayescard` / `sampling` / `custom` + callback), sampling rate and minimum sample size, seed | §6.1 | `_core.py` | user → Claude | done (frozen, validated, `describe()`, documented) |
| 8 | Persistence: `from_schema` / `load` / `store` / `load_or_build` | — | `_estimator.py` | user → Claude | done (catalog index + out-of-band `.npz` binnings and network JSON) |
| 9 | `estimate_cardinalities` with progressive reuse of joined factors | §5.2 / `bound.py:325-630` | `_estimator.py` | user → Claude | open |

Build order: 1 → 2 → 3 → 4 → 5 = first end-to-end estimate on BayesCard; then 6, 7, 8, 9.
(Blocks 1 and 2 of the original plan, key groups and GBSA, were merged into one bin-selection step, 2026-12-04.)

Status: open → in progress → in review → done.

## Out of scope

- Incremental model updates (§4.3, `Evaluation/updating.py`): engineering extra, does not change what is computed.
- Binning methods other than GBSA (decided 2026-12-08: no binning-method option in the spec): `naive`, `sub_optimal` and `fixed_start_key` binnings, and the `get_bin_means` variant: ablation baselines and fast
  approximations, not the paper's method. `fixed_start_key` is reconsidered only if GBSA proves too slow on IMDB.
- Reference's hard-coded per-group bin counts for IMDB (`training.py:94-106`, 1550 bins in total, "derived from a
  similar workload"): workload-tuned, contradicts the paper's k=100 with no workload knowledge.
- Sub-plan extraction from a modified Postgres: PostBOUND supplies the intermediates.
- `n_dim_dist` > 2 / n-D MFV tables: neither paper nor reference describe them.

## Interfaces

- `FactorJoinEstimator(pb.CardinalityEstimator)`: `calculate_estimate(query, intermediate)` runs the full bound
  inference for one intermediate; `initialize(db, query)` / `cleanup()` reset the per-query cache of single-table results (key distributions per
  filter and key set, filtered table sizes).
  Later `estimate_cardinalities(query)` with §5.2 reuse.
- `SingleTableEstimator` protocol (`_base.py`, user's draft, still changing). Agreed needs: the requested key columns
  (one result axis per key), and the filtered table cardinality |Q(T)| including NULL keys. Built by a callback that
  receives at least the table, its key binnings and the database.
- Key binnings are compatible with BayesCard's `ColumnDiscretizer`, so they can be passed directly as BayesCard's
  pre-built `discretizers` for `key_columns`.

## Deviations from paper and reference

- Variables are the query's join classes (connected components of the query's join predicates), not schema-level key
  groups as in the reference (`join_graph.py:126`), which merges e.g. `ml.movie_id = t.id` and
  `ml.linked_movie_id = t2.id`. Fixing an obvious error: the paper explicitly supports self joins (decided 2026-12-04).
- Bin budget: uniform k=100 per group as in the paper's experiments, instead of the reference's 200 (STATS README) or
  its hard-coded IMDB bins. The workload heuristic k_i = K·n_i/Σn_j (§4.2) is not implemented (2026-12-08:
  focus on GBSA with a uniform budget; was planned as an option, off by default, on 2026-12-04).
- NULL join keys belong to no bin (inner equi-joins never match them). Sidesteps the reference's suspected collision of
  NULL keys and bin 0 in the STATS data (`data_prepare.py:408-413, 470-474`; not yet verified) (decided 2026-12-04).

- GBSA gaps (documented in the `gbsa` docstring): unique keys (all counts 1) are excluded from the binning and their
  otherwise unbinned values get one extra bin (at most k+1 bins); values new to a key go to the bin with the closest
  mean frequency *of the current key* (the reference compares with the first key's means); the split is the exact
  minimum-SSE dichotomy; the last key uses the whole remaining budget and a single-key group gets all k bins (the
  paper's pseudocode halves the budget per key and never uses half of it); random assignment is seeded
  (`FactorJoinSpec.seed`) (2026-12-04).
- Two reference bugs are not reproduced: `assign_bins_by_var` indexes `assign_nbins[i]` instead of `[idx[i]]`
  (`binning.py:277,280`), and `equal_freq_binning` returns a `Bucket` instead of a tuple when the start key has
  <= n_bins distinct values, which crashes `greedy_bucketize` (`binning.py:163-174, 396`).

- MFV of a message during variable elimination: for every remaining variable, its MFV is multiplied by the largest
  MFV (over all bins) of the eliminated key in each other factor. The paper multiplies "the corresponding MFV counts"
  (Sec. 5.2, eq. 17), but the bin of the eliminated key is undefined once it is summed out; the maximum keeps the
  bound sound. The reference instead keeps the base MFVs of the remaining keys (decided 2026-12-04).
- Elimination order: reference heuristic (`bound.py:210-248`) including its selection-sort quirk, which can let the
  tie-breakers pick a group with a larger maximum key count (paper silent; subtle flaw reproduced, 2026-12-04).

## Decisions

- Single-table estimator is pluggable; defaults BayesCard and sampling, plus a custom callback (2026-12-04).
- The sampling estimator lives inside the FactorJoin module, not as a standalone baseline (2026-12-04).
- GBSA follows the paper; gaps (PK handling, unseen values, split rule, "domain size") are filled from the reference
  and decided component-wise (2026-12-04).
- GBSA orders keys by domain size = number of distinct non-NULL values, as the paper defines D(A.id) (§3.1), not by
  row count as the reference does. Validated on unfiltered key pairs: IMDB geo-mean bound/exact 3.67 vs 4.50 (rows),
  STATS 1.50 vs 1.42. Our GBSA is on par with the reference on STATS and tighter on typical IMDB pairs (2026-12-04).
- Factor dimensionality: 2-D factors (joint bin counts; MFVs per key, see the inference decision below) only for tables with exactly two keys in the query;
  otherwise 1-D per key with independence between the keys of a table, as in the reference's IMDB path (2026-12-04).
- MVP estimates every intermediate with a full VE run; progressive reuse comes later in `estimate_cardinalities`
  (2026-12-04).
- Key groups come from `DatabaseSchema.join_equivalence_classes()` (2026-12-04).
- Inference (2026-12-04): 2-D factors carry the 1-D MFVs of their keys (paper Sec. 4.1), not the reference's
  cell-wise 2-D MFVs; MFVs are capped at the bin count, `min(V*, c)`, and bins whose capped product is 0 contribute 0
  (reference `compute_bound_oned`, accepted as obvious fix: an MFV can never exceed the count).
- Unsupported joins (non-equi, expressions, disjunctions, outer joins) are rejected by the estimator's `pre_check`
  (`EquiJoinPreCheck`, `InnerJoinPreCheck`), not by checks inside the components (2026-12-04).
- Offline/online split (2026-12-08): `KeyStatistics.compute` precomputes the 1-D MFVs of all binned keys (schema) or of
  the keys the workload joins on. Only 1-D MFVs are needed (inference decision above), so no key pairs are
  precomputed. Estimation does not access the database for statistics.
- `min_sample_size` (2026-12-08): minimum sample size of `RandomSampler` (default 1000, tables with fewer rows are used
  completely). Not in the paper; the reference samples tables below 1000 rows completely and all others at the rate
  (`Sampling/create_binned_cols.py:39`), i.e. without a minimum for larger tables.
- Persistence (2026-12-08): BayesCard pattern. `factorjoin-catalog.json[.xz]` holds spec, BayesCard spec, key groups and
  MFVs inline; binnings (`binnings/group-<i>.npz`) and BayesCard networks (`networks/<table>.json[.xz]`) go to
  `<catalog name>-data/` and are linked by path. Samplers are re-created from the spec; custom estimators are not
  stored and are re-built by an estimator factory on `load`.
