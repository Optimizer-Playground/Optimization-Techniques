# Guidelines: fidelity, scope and design

These are soft rules, settled while implementing and auditing LpBound and BayesCard. They are
defaults for recommendations, not laws: when a case does not fit, say so and let the user decide.
Rules marked **project-wide** were stated by the user as applying to every optimizer, and the audit
treats them the same way.

Add a rule here when the user states a new project-wide one, with the optimizer and the date where it
was decided.

## Fidelity

**The playground reproduces approaches; it does not improve them.** The purpose is a fair comparison
of what the papers propose. A deviation that would drastically improve on the paper or the reference is
a reason for caution, not a selling point.

1. **Paper first, then reference.** Where the paper specifies something, follow the paper. Where it
   is vague or silent (common for papers that describe the approach abstractly, e.g. BayesCard's
   "probabilistic programs"), follow the reference implementation. Where both are silent, choose the
   simplest reasonable option, and do not invent anything elaborate. Python's sort order for string ranges
   was fine for BayesCard.
2. **Mistakes in the paper's algorithm (project-wide; BayesCard audit, 2026-12-03).** First decide
   whether the mistake is fatal or subtle:
   - _obvious, fatal errors_ (crash, nonsense output, clearly a typo) are corrected;
   - _subtle shortcomings_ (an overlooked case that introduces a bias) are **reproduced exactly** and
     documented in the docstring and the README. They are genuine properties of the approach:
     related approaches may fix them and legitimately perform better. "It is not our job to be
     judges, we are mere messengers."
   - A correct variant may be offered as a non-paper option, or even as the default if the user agrees,
     as long as the paper's behaviour stays available and documented (BayesCard: `hard_sample=True` is
     the default, `hard_sample=False` gives Algorithm 1 with its bias).
3. **Quirks and bugs in the reference.** When the reference does something that has no logical
   justification and is not in the paper, it is probably a bug, not a design choice. Deviate
   deliberately and list it as a deviation (BayesCard: the reference's 10k-distinct-values rule applied
   in practice only to float columns because of an `isinstance` check, so we apply both thresholds to
   all numeric types). When the quirk is plausibly intended, follow it.
4. **Workload-tuned hacks are never ported.** Hard-coded corrections for specific literals,
   tables or queries of a benchmark (BayesCard's reference multiplied equality estimates for exactly
   the `keyword_id`/`company_id` values in JOB-light) are not part of the method. If they patch a real
   weakness, solve it with a general mechanism that the paper allows (MCV codes plus in-bin frequencies), or
   leave the weakness in.
5. **"Meaningful implementation" tolerance.** A natural extension of a mechanism that already exists
   is acceptable and documented (BayesCard: NULL gets its own code, so `IS [NOT] NULL` works for free).
   **New capabilities are not invented**: predicates or features the paper/reference do not support
   (e.g. `LIKE`, `OR`) are ignored with a warning, and treated as if they did not filter. The visitor
   still has a method for them, but it does not guess.
6. **Filter literals are cast to the column type (project-wide; BayesCard audit, 2026-12-03).** Convert
   every filter value once, up front, with `postbound_extensions.preprocessing.cast_value(value,
datatype=<column type>, null_placeholder=None)`. Do not emulate SQL type promotion (`int_col < 3.5`,
   `DATE` column vs. `TIMESTAMP` literal): systems disagree, and small errors on such predicates are
   accepted. `cast_value` raises `TypeError` on an unknown combination on purpose: never catch it, and
   never add local fallback conversions. Extend `cast_value` instead.
7. **Hyperparameter defaults** come from the paper's experimental section, or from the reference's
   configuration that produced the paper's results. Note where the two disagree.

## Scope

Scope is decided early (phase 2) and written down with a reason for every exclusion. Typical
reasons for leaving a building block out:

1. **A follow-up paper by the same authors covers it better.** BayesCard's multi-table ensembles
   were left out because FactorJoin targets joins with Bayesian networks explicitly. The hooks the
   follow-up needs (join-key columns with pre-built binnings) are designed in now, so integration does not
   need a redesign later.
2. **It is an orthogonal optimization, best handled at the schema level.** Pre-computed PK/FK joins
   ("predicate propagation" in LpBound, the same in SafeBound) are materialized views. Leave them out,
   but **quantify what it costs** when the paper relies on it heavily (LpBound on Stats: median accuracy
   30.80 → 109.85) and say so in the README.
3. **No relevant workload needs it.** `GROUP BY` support in LpBound: none of the common
   query-optimization workloads contains such queries.
4. **Engineering extras that do not change what is computed**: JIT compilation, incremental model
   updates, alternative structure-learning algorithms besides the paper's recommended one, prefix
   sharing. List them as not implemented.

Additions that broaden the set of supported workloads at small cost are acceptable when documented
(LpBound: half-open range predicates).

## Design

1. **Follow the playground's existing patterns** before inventing new ones, and look at the
   sibling optimizer closest to this one first (LpBound reuses SafeBound's structure):
   - a `PredicateVisitor`-based walker translates SQL predicates into the internal representation
     (SafeBound, LpBound, BayesCard), with a method for every predicate type;
   - a frozen `...Spec` with `default()` and validation as the **single point of truth** for all
     hyperparameters; internal constants (numerical limits, smoothing epsilons) stay module-level
     and are not configuration;
   - a schema/catalog object, the estimator, and the factory methods `from_schema` /
     `infer_from` / `load` / `load_or_build` / `store`;
   - JSON persistence through PostBOUND's `pb.util.to_json` and `__json__` methods, values restored with
     `util.make_json_parser`, tables/columns with `pb.parser.load_*_json` (pickling should not be part
     of the final optimizer, but is fine for experimentation), optional LZMA for `.xz`
     paths, and registries for custom component types that downstream optimizers add.
2. **Dependencies: hand-roll when the paper's scope is small.** BayesCard's networks are NumPy CPTs
   and `einsum`, not pgmpy or Pyro. A heavyweight library is acceptable as a dev-only test oracle.
   Before adopting a library component, probe its behaviour on realistic data (edge cases, NULLs,
   strings, determinism). If in doubt, describe why a library might be usefull and ask the user
   whether should be added.
3. **Push counting work into the database** (`GROUP BY ... COUNT(*)`) instead of fetching rows.
   Fetch only samples, and make sure they are row-aligned (one query for all columns) and
   deterministic (`ORDER BY`, seeds). First-come-first-serve assignment over unordered results is not
   reproducible. Prefer using PostBOUND's _qal_ abstractions and helpers (`pb.qal.as_predicate`, etc.)
   over literal SQL snippets.
4. **Keep separate concepts separate**, even if they share some code (BayesCard: discretizer =
   value → code, weights = predicate → per-code mass). Point out the drawbacks of separating them, if
   there are any, and let the user decide.
5. **Downstream integration** (another optimizer that will consume this one) shapes the interfaces,
   not the scope: accept pre-built inputs where the downstream optimizer will supply them (a value→bin
   partition, not only interval edges, if that is what the downstream needs), and expose the output it
   needs. Do not implement the downstream part itself.
6. **NULLs, empty inputs, out-of-range values and unknown values** are part of every component's
   design. Decide explicitly how each is represented, and do not leave them to whatever the code happens to do.
7. **Schema-wide and workload-specific construction.** In general, a model of the whole schema is
   preferred over a workload-specific one: it serves every workload on the same schema for free. For
   resource-intensive models this is often unrealistic (some IMDB columns, e.g. `imdb_index`, are
   never filtered on, yet costly to model). Ideally, offer both code paths, like SafeBound's catalog:
   a schema-based construction (which may be impractical for some databases) and a workload-specific
   one that models only what the workload uses (`from_schema` / `infer_from`). Decide per optimizer
   which paths make sense: some models are inherently workload-specific, others are so cheap that a
   workload-specific path brings no real advantage. A workload-specific model can remove whole problem
   classes (BayesCard: no huge text columns like `title.title` or `posts.body`, so all strings can be
   categorical); if the implementation relies on that, document it as a deviation.
