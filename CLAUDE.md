# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A collection of query optimizers from research papers (BAO, BayesCard, FactorJoin, FASTgres, LpBound,
MSCN, Naru, SafeBound, TONIC, UES, ...), reimplemented on top of the
[PostBOUND](https://github.com/rbergm/PostBOUND) framework (`import postbound as pb`). The package is
`postbound_extensions` (conventionally `import postbound_extensions as pbx`). Components plug into PostBOUND
optimization pipelines (`pb.MultiStageOptimizationPipeline(db).use(...).build()`), so techniques can be
combined, e.g. UES join ordering + TONIC operator selection.

## Commands

Tooling is `uv` (Python 3.12). Ruff and ty versions are pinned in `pyproject.toml`; always run them via `uv run`.

```bash
uv sync                         # install incl. dev group
uv run pre-commit install       # once after cloning (hooks: ruff check --fix, ruff format, ty)
uv run ruff check --fix .
uv run ruff format .
uv run ty check                 # type-checks the whole project
uv build                        # sdist/wheel via uv_build
```

- There is no test suite. Correctness is established by audits against the paper and reference
  implementation (see below) and by running estimators on real databases.
- ty enforces `missing-override-decorator = "error"`: every overriding method needs `@override`.
- Ruff line length is 120. `fastgres/` is excluded from ruff; `ceb/` and `reference-implementation/` from ty.
- Databases: `.pg-connect-imdb.toml` / `.pg-connect-stats.toml` are Postgres connection configs for
  `pb.postgres.connect(...)`; `imdb.duckdb` / `stats.duckdb` are local DuckDB copies. Typical workloads:
  `pb.workloads.job()` (IMDB), Stats.

## Architecture

- **Lazy top-level package.** `postbound_extensions/__init__.py` uses `lazy_loader.attach_stub`, so the
  submodule list lives in `postbound_extensions/__init__.pyi`. A new optimizer module must be added there
  (import and `__all__`).
- **One subpackage per optimizer**, with private `_*.py` modules and a public API re-exported through
  `__init__.py`'s `__all__`. Each has a `README.md` (usage, hyperparameters, documented deviations from
  the paper). Ported code ships its own `LICENSE`.
- **Shared building blocks:** `preprocessing` (featurizers/encoders and `cast_value`), `sampler` and
  `ceb` (query/workload/cardinality generation), `rdc`, `meta`, `util.py`. `tools/` holds standalone
  CLI scripts around the samplers.
- **Recurring optimizer structure** (follow the closest sibling before inventing new patterns; LpBound
  mirrors SafeBound, BayesCard and FactorJoin are related):
  - a `PredicateVisitor`-based walker translating SQL predicates into the internal representation,
    with a method for every predicate type (unsupported ones warn and are treated as non-filtering);
  - a frozen `...Spec` with `default()` and validation as the single source of hyperparameters
    (registered in ruff's `extend-immutable-calls` so it can be a default argument);
  - a catalog/model object plus the estimator (subclassing e.g. `pb.CardinalityEstimator`), with factory
    methods `from_schema` / `infer_from` / `load` / `load_or_build` / `store`;
  - JSON persistence via `pb.util.to_json` / `__json__`, optional LZMA for `.xz` paths.
- **Local-only material per optimizer** (gitignored and/or excluded from the build): the paper PDF,
  `reference-implementation/`, `AUDIT-SCOPE.md`, `IMPLEMENTATION-SCOPE.md`, `*-audit.md`.
  Generated models go to `generated/`, benchmark output to `results/`.

## Project rules

- **Paper fidelity (project-wide).** Reproduce the approach, do not improve it. Paper first, reference
  implementation where the paper is silent. Obvious fatal errors are fixed; subtle flaws are reproduced
  exactly and documented in docstring and README. Workload-tuned hacks from reference code are never
  ported. No new capabilities (e.g. `LIKE`, `OR`) are invented.
- **Literal casting (project-wide).** Cast every filter literal once, up front, with
  `postbound_extensions.preprocessing.cast_value(value, datatype=<column type>, null_placeholder=None)`.
  Never catch its `TypeError` or add local fallbacks; extend `cast_value` instead. No emulation of SQL type
  promotion.
- Full rules: `.claude/skills/optimizer-implementation/guidelines.md`. New optimizers are built with the
  `/optimizer-implementation <dir>` skill (pair programming: the user writes most code, Claude writes
  only explicitly delegated components). Existing ones are checked with `/optimizer-audit <dir>`.
- Scratch work for audits/implementations (probe scripts, notes) goes in
  `~/.claude/claude-scratch/<optimizer>/`, never `/tmp`.
