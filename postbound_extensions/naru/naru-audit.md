# Audit Scope

- **Date:** 2026-12-03
- **Commit audited:** `7a53227` (Naru introduced in `19ba748`; no Naru code changes since, apart from `@override`
  annotations in `c52f3ac`)
- **Deviations from the scope:** training and inference ran with `device="mps"` (as in the README example; `resolve_device()` would pick the CPU). Otherwise none. As agreed when the scope was confirmed, only Stats was used (no DMV, IMDB or
  JOB-light). The reference was trained on the full Stats tables with exact domains (no sampling or column
  restriction was needed).

> # Audit scope: Naru
>
> - **Family:** learned-cardinality
> - **What the optimizer produces:** a cardinality estimate per filtered base table (selectivity from
>   progressive sampling over a per-table MADE/ResMADE model × table size); `Cardinality.unknown()`
>   for every intermediate with joins.
> - **Critical outcome:** issues that change base-table estimates, measured as q-error, with special
>   attention to (a) predicates that are translated into a wrong query region (multi-predicate
>   columns, `IN`/`LIKE`/`IS NULL`, disjunctions/negations, NULL handling) and (b) selective filters
>   (≤ 0.5% selectivity), where the paper reports Naru's largest advantage.
> - **Paper:** `NARU-Paper.pdf`
> - **Reference implementation:** `reference-implementation/`; the code path behind the paper's
>   results: `train_model.py` → `made.py` (MADE/ResMADE, `--residual --direct-io --column-masking`),
>   `common.py` (table/column encoding), and `eval_model.py` → `estimators.ProgressiveSampling`
>   (2 000 samples), with the configurations from the reference README.
>
> ## Database and workload
>
> - **Database:** Stats only
> - **Workload:** filtered base tables of Stats-CEB via `pb.workloads.stats()`; additionally
>   paper-style synthetic queries (Section 6.1.3: 5–11 filters, literals drawn from a random tuple)
>   over the Stats tables, to cover selective filters.
> - **Backend for measurements:** DuckDB (`stats.duckdb`); Naru only needs data and true counts, no
>   planner features.
> - **Benchmarks run on:** not required (no end-to-end runtimes).
>
> ## Focus areas
>
> 1. Progressive sampling: equivalence with the reference's `ProgressiveSampling` (sampling order,
>    wildcard handling, renormalization, seeding), and the fractional bucket weights of our
>    large-domain generalization.
> 2. Predicate → query region translation (`_predicates.py`, `_domain.py`): dictionary evaluation,
>    three-valued logic and NULL token, inclusion-exclusion over multiple columns, unsupported
>    predicates.
> 3. Model and training against paper and reference: input/output encodings, embedding reuse,
>    direct-I/O masks and orderings (the README claims fixes there), wildcard-skipping as in the
>    paper, learning rate and training budget of `NaruHyperParams.default()`.
> 4. Column domains: equi-depth bucketing, domain computation on the full table vs. training on a
>    sample, data types (text ordering, temporal values).
>
> ## Excluded
>
> - Everything listed as a non-goal in the README: join estimation, the Transformer architecture,
>   order-agnostic training, incremental updates.
> - DMV, IMDB and JOB-light: training on IMDB takes several hours, which is not feasible for this
>   audit (decided by the user).
> - Standalone tools (query sampler, training-data generators) and PostBOUND itself.
> - The README's evaluation scripts (`localtest-naru-*.py`) are not audited themselves; their
>   numbers are re-measured instead.
>
> ## Notes
>
> - The paper's datasets (DMV, Conviva) are not used. The reference's `dmv-tiny.csv` may be used for
>   quick unit-level equivalence checks only.
> - Training the reference on exact domains is slow on Stats (87 min per the README, mostly
>   `postHistory`); restrict columns or sample where needed and say so.
> - Training can run on MPS (Apple Silicon).
> - No previous audit exists.

# Audit Report

As shipped, our Naru works. It computes what the paper describes, and on Stats it is already accurate in the median
(1.00) and at p95 (≤ 1.17). Predicate translation is exact: on all 350 Stats fragments, our query regions reproduce the
true count without a model. Progressive sampling is unbiased against an exact enumeration of the same model. The
bucketization of large domains costs at most 0.03 % on Stats.

One defect accounts for almost all of the remaining error. **The learning rate is never decayed** (issue 2): the
model trains at a constant 5e-3 to the last step. The model's true marginals are fine, but the `[MASK]`-conditionals
that wildcard-skipping queries are left noisy. Single-column filters on skewed columns are estimated from exactly
these outputs. For example, `votes.BountyAmount <= 50` is estimated at 5 824 rows against 1 301 true rows. The
tail therefore changes from seed to seed: workload-model max 1.74–4.48 over three seeds, against 1.34 in the README.
A cosine decay to 0 after the warmup changes nothing else. It brings the workload model to max 1.05–1.13 and
geometric mean 1.004 on all three seeds. It also roughly halves the synthetic low-selectivity tail (p99 77 → 28, max
≈ 750 → ≈ 280). The rest of that tail is the documented bucketization of near-unique key columns, plus model error on
single-tuple queries that more samples do not reduce.

The only translation defect is that `x IN (…, NULL)` is treated as _false_ instead of _unknown_ for non-matching
values (issue 1). This only matters under negation, and Stats never triggers it.

The unmodified reference implementation was trained on the same Stats columns with the same step budget. It lands
between ours as shipped and ours with fix B (geo. mean 1.042, max 2.10; one seed), and its tail comes from the same
`votes.BountyAmount` filters. It needs 72 min of training and 170 M parameters for the 7 tables, against our ≈ 5 min
and 5 M.

I didn't modify the repository. All scripts, trained models and per-query results are in the artifacts directory
`2026-12-03-naru-audit`.

## Results on Stats

Q-error (lower-bounded at 1 as in the paper), mean ± sd over 3 seeds (training and sampling seed 42, 1, 2), max as the
range over seeds. All rows except the reference rows are trained and evaluated through `NaruEstimator.load_or_build` /
`pre_trained(...).calculate_estimate`.

**Stats-CEB base-table fragments (350 distinct filters):**

| configuration                                               | spec              | runs | median | p95           | p99           | max       | geo. mean                                                  |
| ----------------------------------------------------------- | ----------------- | ---- | ------ | ------------- | ------------- | --------- | ---------------------------------------------------------- |
| **ours as shipped**                                         | workload          | 3    | 1.002  | 1.173 ± 0.028 | 2.10 ± 0.46   | 1.74–4.48 | 1.035 ± 0.006                                              |
| + fix A (`IN … NULL`, issue 1)                              | workload          | 1    | 1.002  | 1.190         | 2.59          | 4.48      | 1.039 (seed 42; estimates identical to as shipped seed 42) |
| **+ fix B (cosine LR decay, issue 2)**                      | workload          | 3    | 1.000  | 1.023 ± 0.006 | 1.048 ± 0.006 | 1.05–1.13 | **1.004 ± 0.000**                                          |
| ours as shipped                                             | schema (`online`) | 3    | 1.002  | 1.112 ± 0.028 | 1.55 ± 0.36   | 1.25–2.25 | 1.027 ± 0.009                                              |
| + fix B                                                     | schema (`online`) | 3    | 1.000  | 1.029 ± 0.003 | 1.082 ± 0.019 | 1.11–1.14 | **1.005 ± 0.000**                                          |
| reference, as published (last predicate per column wins)    | workload          | 1    | 1.006  | 1.105         | 2.03          | 2.105     | 1.042                                                      |
| reference, all predicates of a column kept (paper Sec. 2.2) | workload          | 1    | 1.002  | 1.092         | 2.01          | 2.078     | 1.037                                                      |
| bucket oracle (perfect model + our bucket weights)          | workload          | –    | 1.000  | 1.000         | 1.000         | 1.0003    | 1.000                                                      |
| _README "tailored to the workload"_                         | workload          | 1    | _1.00_ | _1.18_        | _1.31_        | _1.34_    | –                                                          |
| _README "entire schema"_                                    | schema            | 1    | _1.00_ | _1.12_        | _1.50_        | _1.77_    | –                                                          |

**Paper-style synthetic queries (1 200 queries, 200 per table on the 6 tables with ≥ 5 modeled columns; schema
spec):**

| configuration                    | selectivity | n     | median | p95         | p99         | max       | geo. mean |
| -------------------------------- | ----------- | ----- | ------ | ----------- | ----------- | --------- | --------- |
| ours as shipped                  | > 2 %       | 98    | 1.034  | 1.16 ± 0.04 | 1.22 ± 0.03 | 1.25–1.45 | 1.050     |
| + fix B                          | > 2 %       | 98    | 1.011  | 1.06 ± 0.01 | 1.12 ± 0.02 | 1.16–1.19 | 1.020     |
| ours as shipped                  | 0.5–2 %     | 31    | 1.119  | 1.50 ± 0.08 | 1.75 ± 0.20 | 1.60–2.15 | 1.163     |
| + fix B                          | 0.5–2 %     | 31    | 1.046  | 1.27 ± 0.04 | 1.40 ± 0.08 | 1.37–1.54 | 1.079     |
| ours as shipped                  | ≤ 0.5 %     | 1 071 | 1.000  | 7.87 ± 0.46 | 77.4 ± 3.1  | 681–802   | 1.377     |
| + fix B                          | ≤ 0.5 %     | 1 071 | 1.000  | 4.44 ± 0.39 | 28.4 ± 1.7  | 258–297   | 1.278     |
| + fix B, 8 000 samples           | ≤ 0.5 %     | 1 071 | 1.000  | 4.00        | 30.7        | 279       | 1.281     |
| bucket oracle                    | ≤ 0.5 %     | 1 071 | 1.000  | 2.84        | 10.3        | 47        | –         |
| _README_                         | ≤ 0.5 %     | 1 057 | _1.00_ | _7.50_      | _53.3_      | _303_     | –         |
| _paper, DMV Naru-2000 (Table 3)_ | ≤ 0.5 %     | –     | _1.03_ | _1.41_      | _2.18_      | _8.00_    | –         |

- **Signal vs noise.** Re-sampling the same model with another inference seed moves p99 by 0.1 (2.50–2.59) and the
  geometric mean by 0.003, so the difference between as shipped and fix B (geo. mean 1.035 → 1.004, p99 2.10 → 1.05)
  is far outside the sampling noise. Model-to-model variation is much larger. On MPS, training is not deterministic
  even with a fixed seed: the same `votes` model retrained gave max 4.48 and max 1.54. With fix B that variation
  disappears (three seeds within 1.05–1.13).
- **Error decomposition** (as shipped, seed 42, the 331 fragments whose region can be enumerated exactly): model error
  p99 2.94 / max 4.48, sampling error p99 1.13 / max 1.32 (converging to max 1.05 with 100 000 samples, signed bias
  0.996). With fix B: model error p99 1.03 / max 1.06.
- **Synthetic queries on Stats are dominated by single tuples.** 908 of the 1 071 low-selectivity queries have a true
  count of 1 or 2: on Stats' small tables, 5–11 literals from one random tuple usually identify that tuple. These
  queries put literals on bucketized near-unique columns (`Id`, `PostId`, `UserId`). Even a perfect model cannot get
  below the bucket-oracle row there. 8 000 samples do not help either, so the residual is model error, not sampling.
  The README's synthetic numbers (p99 53, max 303) did not reproduce as shipped (p99 74–81, max 681–802).
- **Fix A** does not change a single Stats estimate (Stats has no `IN` lists). It is shown for completeness. Its
  effect is measured separately (issue 1).

## How the evidence was produced

- **Data / measurements:** `stats.duckdb` via PostBOUND 0.23.6 (bundled DuckDB 2.0.2), torch 2.14.1, Apple MPS.
  - **Stats fragments:** the 350 distinct filtered base tables of `pb.workloads.stats()`, deduplicated by table +
    sorted conjuncts. Truth is `COUNT(*)` on DuckDB.
  - **Synthetic set:** generated following Section 6.1.3. For each query, f ∈ [5, min(11, #cols)] distinct columns.
    The operator is drawn from {=, ≤, ≥} for columns with ≥ 10 distinct values and is `=` otherwise. Literals come
    from one uniformly drawn tuple, and a NULL literal becomes `IS NULL`.
  - **Noise floor:** measured with two extra inference seeds on one model and three training seeds per configuration.
- **Model-free oracles.** These separate translation, bucketization, model and sampling error without trusting any
  part of Naru:
  - **Translation oracle:** our `predicate_regions()` counted exactly on the raw rows.
  - **Bucket oracle:** a perfect model with our fractional bucket weights.
  - **Exact enumeration:** the mass that the trained MADE assigns to each region.
  - **Fuzzer:** 2 100 random `AND`/`OR`/`NOT` predicate trees on Stats with `IN`, `NOT IN`, `BETWEEN`, `LIKE`,
    `IS [NOT] NULL`, `<>` and NULL literals, against DuckDB.
- **Ours:** `NaruEstimator.load_or_build(..., workload=stats)` (workload spec) and `load_or_build(...)` without a
  workload (`online`, schema spec).
  - **Hyperparameters:** `NaruHyperParams.default()` with `device="mps"` (as in the README example) and the seed. All
    other values are defaults.
  - **Estimates:** `pre_trained(...).calculate_estimate(query, table)` on the original Stats-CEB query objects.
  - **Fix B:** a monkeypatch of `NaruTableModel.fit` that differs only in the learning rate after the warmup (cosine
    from 5e-3 to 0 over the remaining steps).
  - **Fix A:** a monkeypatch of `ColumnDomain.evaluate`.
- **Reference:** the files in `reference-implementation/` were imported unmodified.
  - **Patch:** one in-memory patch of `ProgressiveSampling._sample_n`, replacing the final product loop that crashes
    for regions with one constrained column (README bug 4). Without it, 190 of the 350 fragments crash.
  - **Model:** ResMADE 5 × 256 with `--direct-io --column-masking`, binary input / one-hot output and embedding size
    32, as recommended by the reference README.
  - **Training:** `RunEpoch()` of `train_model.py` with `--warmups 8000`, batch 1 024 and ≥ 6 000 steps / 20 epochs,
    the same budget as ours. All tables trained for 6 000–6 420 steps, so the reference never left its warmup: its
    learning rate rose linearly to ≈ 1.5e-3 at the last step and never decayed.
  - **Data:** the same columns as our workload spec, on full tables with exact domains (NULL as NaN/NaT at bin 0, as
    in `common.py`).
  - **Evaluation:** `ProgressiveSampling(…, 2000, shortcircuit=True)` as in `eval_model.py --column-masking`.
  - **Extra variant:** the "all predicates kept" variant uses the same models, with one harness-defined operator that
    ANDs all of a column's predicates on the dictionary.
  - One seed only, because of the training time.
- **Not done:**
  - No end-to-end runtimes (not required by the scope).
  - No DMV, IMDB or JOB-light (scope).
  - The reference ran with one seed only.
  - The synthetic set was not run on the reference: its last-predicate-wins semantics is irrelevant there, and the
    synthetic tail is dominated by our bucketization, which the reference does not have.

## Where the paper and the reference disagree

| topic                            | paper                                                                   | reference                                                                                                                        | ours                                                              |
| -------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| several predicates on one column | one valid region R_i per column (Sec. 2.2)                              | the last predicate per column wins (`FillInUnqueriedColumns`)                                                                    | region per column, evaluated on the dictionary                    |
| operators                        | =, ≠, <, ≤, >, ≥, ranges, `IN`                                          | =, <, ≤, >, ≥ only                                                                                                               | all static predicates incl. `LIKE`, `IS NULL`, three-valued logic |
| disjunctions                     | inclusion-exclusion (Sec. 2.2)                                          | not supported                                                                                                                    | inclusion-exclusion (incl. negation)                              |
| joins                            | model on a materialized/sampled join (Sec. 4.1)                         | single tables only                                                                                                               | single tables only (README non-goal)                              |
| input encoding                   | one-hot for domains ≤ 64, embeddings h = 64 otherwise (Sec. 4.2)        | default `binary`; `embed` with size 32                                                                                           | paper's (threshold tied to h = 64)                                |
| output decoding                  | embedding reuse for large domains (Sec. 4.2)                            | default one-hot over the exact domain                                                                                            | paper's                                                           |
| column masking                   | per tuple: each column masked with prob. w/n, w ~ Unif[0, n) (Sec. 5.2) | one p per column and batch, Bernoulli(p) per tuple                                                                               | paper's                                                           |
| orderings                        | Natural default; MutInfo, PMutInfo (Sec. 5.3)                           | natural or a manual `--order`                                                                                                    | all three + random                                                |
| architecture                     | DMV: MADE 512-256-512-128-1024; Conviva-A: MADE 4×128                   | README recommends ResMADE 5×256 (`--layers=0` gives the paper's MADE)                                                            | ResMADE 5×256 (reference README)                                  |
| learning rate                    | not stated                                                              | Adam(2e-4) overwritten each step: constant 1e-2, or with `--warmups` (the README's recipes) linear warmup then **1/√step decay** | linear warmup, then **constant** 5e-3 (issue 2)                   |
| estimate                         | selectivity × \|T\|; out-of-domain equality → 0                         | `ceil` and cast to `int32`                                                                                                       | unrounded                                                         |
| q-error                          | lower-bounded at 1                                                      | not bounded; queries with truth 0 are skipped                                                                                    | (harness) lower-bounded at 1                                      |
| entropy gap                      | H(P, P̂) − H(P) as a training monitor                                    | `table_bits` computed after `fillna(0)` (NULLs merged with 0)                                                                    | exact joint entropy of the tokens                                 |

- **Several predicates on one column** is the disagreement that changes results on Stats: 177 of the 350 fragments
  constrain a column twice (mostly two-sided ranges). On the reference, this matters less than expected: most second predicates on Stats are loose bounds such as `>= 0`. Only 17 of the 177 fragments change by more than 5 %, at most by 12 % (`postLinks.CreationDate`). The geometric mean over these fragments goes from 1.054 to 1.044.
- **Learning rate:** the README describes the reference's schedule as "constant 1e-2 unless a warmup is specified".
  That is correct, but every training recipe in the reference README specifies `--warmups`. With warmup, the
  learning rate decays as 1/√step after the warmup. In the README's DMV recipe (`--warmups=8000`, 20 epochs of
  batch 2 048 ≈ 113 000 steps), it peaks at ≈ 2e-3 and ends at ≈ 5e-4, a quarter of the peak. Ours keeps a constant
  rate to the end; issue 2 shows that this matters. The paper itself states no optimizer settings beyond "a standard
  gradient descent optimizer".

## A. Progressive sampling

Progressive sampling matches Algorithm 1 and the reference's `ProgressiveSampling`:

- **Sampling order:** columns are walked in model order, and columns after the last constrained one are skipped.
- **Wildcard-skipping:** wildcards stay at `[MASK]` and get no forward pass.
- **Renormalization:** the mass of the valid region is stored, then the next value is sampled from the restricted
  distribution. Dead paths are refilled with ones exactly as in the reference.
- **Seeding:** the generator is seeded once per region, so estimates are deterministic.
- **Verified by measurement:** against an exact enumeration of the same trained model on 331 fragments, the signed
  bias is 0.996 at 2 000 samples and 1.000 at 100 000 samples. The error shrinks with more samples (max 1.32 → 1.05).
  The fractional bucket weights are correct: the bucket oracle has max error 1.0003 on Stats.
- **Reference bug confirmed:** the reference's sampler crashes on single-column regions under wildcard-skipping, as
  the README states.

No issues in this area.

## B. Predicate translation

The translation is exact on everything Stats contains: 350/350 fragments match `COUNT(*)` without a model.
Three-valued logic, the NULL token, inclusion-exclusion across columns, `LIKE`, `BETWEEN`, `IS [NOT] NULL` and
`NOT IN (…, NULL)` all agree with DuckDB on 2 100 fuzzed predicate trees, except for one case.

**1. `x IN (…, NULL)` is _false_ instead of _unknown_ for non-matching values — moderate.**

- **Where:** `_domain.py:452-453` (`ColumnDomain.evaluate`), since `19ba748`.
- **What happens:**
  - In SQL, `x IN (2, NULL)` is true for `x = 2` and unknown for every other value; it is never false.
  - The code returns `false=~matches` and ignores `has_null_literal`, which it computes two lines earlier and uses
    correctly for `NOT IN`.
  - `IN` alone is unaffected (only _true_ counts). Under negation, the _false_ set becomes the result. Example:
    `NOT (v.VoteTypeId IN (2, 2, 2, 2, NULL))` is estimated over a region containing every non-2 vote (65 948 rows);
    the true result is 0.
- **Evidence:** measured. The fuzzer gives 5 mismatches in 2 100 trees, all with this pattern, e.g.
  `NOT (c.Score IN (0, NULL))`: 39 418 rows vs 0. With fix A: 2 100 / 2 100 match.
- **Impact:** none on Stats (no `IN` lists). It affects any workload that negates an `IN` list containing NULL, for
  example generated or ORM queries. The error is unbounded there (any count instead of 0).
- **Fix:** for `In`, return `false=no_values if has_null_literal else ~matches`.

## C. Model and training

The model follows the paper:

- one-hot for ≤ 64 tokens, embeddings with h = 64, embedding reuse for the output;
- per-tuple w/n column masking;
- Natural, MutInfo and PMutInfo orderings.

Our `MADE` passes a gradient check of the autoregressive property: 112 column checks over all encodings,
MADE/ResMADE, direct I/O and random orderings, with no violation. The three reference bugs that the README lists
for `made.py` all reproduce on the unmodified reference:

- **Direct I/O:** with the natural ordering, column 2's output receives only input units 0–3 instead of 0–7.
- **Embedding size:** a domain of exactly `embed_size` values crashes with `TypeError`.
- **Fixed ordering:** with `fixed_ordering=[2, 1, 0]` and `natural_ordering=True`, the first column's output depends
  on an input.

**2. The learning rate is never decayed, which leaves the `[MASK]`-conditionals under-converged — high.**

- **Where:** `_table_model.py:259-273` (`fit`: after `warmup_steps`, the rate stays at `learning_rate` until the last
  step); `_hyperparams.py:111-112` (`learning_rate = 5e-3`, `warmup_steps = 200`) and its docstring (lines 131-135).
- **What happens:**
  - Wildcard-skipping estimates a single-column filter from P(X_c | `[MASK]` for every preceding column). That is one
    point of the network, while the model's true marginal averages over many prefixes.
  - At a constant 5e-3, the last updates keep moving the logits of rare tokens, and nothing averages this noise out
    in the masked outputs.
  - Example: `votes` (as shipped, seed 42), ordering `VoteTypeId, CreationDate, BountyAmount`.

    | P(BountyAmount = 50)               | value       |
    | ---------------------------------- | ----------- |
    | data                               | 0.00373     |
    | model's true marginal (enumerated) | 0.00505     |
    | `[MASK]`-conditional               | **0.01730** |

    So `v.bountyamount <= 50` is estimated at 5 824 rows against 1 301 true rows (q-error 4.48). The same happens
    for `<= 100` (3.79) and `<= 200` (3.64).

  - The hyperparameters were chosen by the entropy gap (`NaruHyperParams.default()` docstring). That metric is
    evaluated _without_ masking, so it does not measure these outputs.
- **Evidence:** measured.
  - **One-table experiment** (`votes`, 3 seeds each, everything else identical):

    | schedule                                      | max q-error   | geo. mean       |
    | --------------------------------------------- | ------------- | --------------- |
    | as shipped                                    | 1.50–2.14     | 1.08–1.24       |
    | constant 1e-3                                 | 1.21–2.12     | 1.04–1.29       |
    | reference-style per-batch masking             | 1.29–2.82     | 1.07–1.26       |
    | 1/√step decay after our warmup (5e-3 → 9e-4)  | 1.14–2.00     | 1.02–1.26       |
    | reference formula, warmup 425 (6e-3 → 1.6e-3) | 1.17–2.27     | 1.03–1.30       |
    | **cosine decay**                              | **1.04–1.05** | **1.006–1.010** |

    The cosine decay lowers the total-variation distance of every masked marginal 10–20×. Both 1/√step variants
    lower the entropy gap almost as much (0.015 → 0.006 bits, cosine 0.004), but leave the masked marginals noisy:
    seed 1 still overestimates `bountyamount <= 50` 2×. The warmup of 425 steps applies the README DMV recipe's
    warmup-to-total ratio (8 000 / ≈ 113 000) to our ≈ 6 000 steps.

  - **Full estimator:** see the results tables above.
  - **Reference:** with our step budget, the reference never left its 8 000-step warmup, so its learning rate never
    decayed either. It shows the same overestimate on these filters (`bountyamount <= 50`: q-error 2.08; one seed).
    The one-table experiment above suggests that its 1/√step decay would not remove it within this budget.
- **Impact:**
  - Stats workload spec: geo. mean 1.035 → 1.004, p99 2.10 → 1.05, max 1.74–4.48 → 1.05–1.13.
  - Schema spec: Stats max 1.25–2.25 → 1.11–1.14; synthetic ≤ 0.5 % p99 77 → 28 and max 681–802 → 258–297;
    synthetic 0.5–2 % geo. mean 1.163 → 1.079.
  - Training time is unchanged (same number of steps).
  - The README's evaluation tables (e.g. workload max 1.34) are therefore one favourable draw, not the typical
    outcome as shipped.
- **All Stats tables** (follow-up after the audit; one-table experiment on all 7 tables with filters, 3 seeds each,
  max q-error / geo. mean pooled over tables):

  | schedule                                                      | max q-error | geo. mean   |
  | ------------------------------------------------------------- | ----------- | ----------- |
  | constant (as shipped)                                         | 1.23–2.05   | 1.019–1.036 |
  | reference formula, `--warmups 8000` (never leaves the warmup) | 1.29–1.81   | 1.018–1.034 |
  | reference formula, warmup 425                                 | 1.24–2.19   | 1.014–1.035 |
  | 1/√step after our warmup                                      | 1.27–1.99   | 1.012–1.030 |
  | linear decay to 0                                             | 1.09–1.12   | 1.004–1.006 |
  | cosine decay to 0                                             | 1.08–1.17   | 1.004–1.005 |

  What matters is that the rate reaches 0; the shape does not (linear and cosine are within seed noise).

- **Fix:** decay the learning rate to 0 after the warmup. Linear decay is the minimal schedule that does so and
  performs like cosine; the reference's 1/√step schedule does not fix the issue within our budget. Retrain stored
  models. Consider reporting a masked NLL next to the entropy gap.

## D. Column domains

- **Domains:** computed exactly from `PreciseStatistics` on the full table. NULLs are excluded from the values and
  counted as `n_rows − Σ counts`.
- **Buckets:** equi-depth buckets never split a value. The token weights are the exact fraction of each bucket's rows
  inside the value set.
- **Temporal literals:** Stats timestamp literals arrive as strings out of `CAST(... AS timestamp)` and are coerced
  correctly.
- **Bucketization cost:**
  - On the Stats fragments: at most 0.03 % (bucket oracle, both specs).
  - On the synthetic single-tuple queries: p99 10.3, max 47, from equality predicates on bucketized near-unique
    columns.

  This is the README's documented generalization ("within a bucket, the predicate is independent of all other
  columns"), and its description is accurate.

- **Text ordering:** text ranges use Python's ordering. This was not exercised on Stats; the README documents it.

No issues in this area.

## E. Other findings

- **`load_or_build` does not document that it ignores `hyper_params` when a catalog exists** (`_estimator.py:386`,
  minor). Only `device` is passed on. A different `num_samples` (measured: 50 requested, 2 000 used) is silently
  dropped. This is by design: a stored estimator keeps the hyperparameters it was built with, so a model cannot be
  combined with an incompatible configuration. Only the documentation is missing. (Asserting that the given
  configuration equals the stored one would be cleaner, but the maintainers consider it out of scope for now.)
- **Default device** (`_hyperparams.py:152`, minor). `resolve_device()` picks CUDA or the CPU, never MPS, so on a Mac
  training runs on the CPU unless `device="mps"` is given (the README example does give it).
- **Training is not reproducible on MPS** despite `seed` (minor). The same seed gave a `votes` model with max error
  4.48 once and 1.54 another time. Estimates from a fixed model are deterministic, and a store/reload reproduces
  them bit for bit on MPS (CPU vs MPS: sampling noise, max 4.4 %). The `seed` docstring promises deterministic
  estimates, which holds, not deterministic training.
- **README wording** (minor). The README says the reference's direct-I/O mask is "always derived from the natural
  ordering". It is derived from the `natural_ordering` flag, which `train_model.py` sets for the default seed 0, so
  the bug occurs on the training script's default path but not always. All other README claims about the reference
  were confirmed.
- **Outside Naru, not investigated:**
  - The DuckDB build bundled with PostBOUND (2.0.2) miscounts `WHERE NOT (x IS NOT NULL)` on persisted tables
    (`votes.BountyAmount`: 2 411 instead of 326 320; `CASE` and `= false` forms are correct).
  - PostBOUND's conjunct order in `str(predicate)` differs between processes, so deduplicating fragments by their
    string gives 350–352 "distinct" fragments.

# Suggested fix order

- [x] Issue 2: decay the learning rate linearly to 0 after the warmup; document it in
      `NaruHyperParams.default()`.
- [x] Issue 1: `IN` with a NULL literal must not produce a _false_ set (`_domain.py:453`).
- [x] Minor: document that `load_or_build` keeps the hyperparameters of an existing catalog (only `device` is used).
- [x] Minor: consider MPS in `resolve_device()`.
- [x] Minor: correct the README wording about the reference's direct-I/O mask.

Afterwards, retrain all stored Naru models (`models/naru/*`) and re-run the README's evaluation, whose tail numbers
were not reproduced as shipped.

## Not addressed
