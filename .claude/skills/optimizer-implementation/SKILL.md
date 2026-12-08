---
name: optimizer-implementation
description: Implement a new optimizer in postbound_extensions/ in pair-programming style with the user, from its original paper and reference implementation. Claude supervises, reviews each component against paper and reference, and writes code only for components the user explicitly delegates.
argument-hint: <optimizer directory, e.g. bayescard>
disable-model-invocation: true
---

# Optimizer implementation (pair programming)

Implement the optimizer in `postbound_extensions/$ARGUMENTS/` together with the user.

The roles are fixed:

- **The user writes most of the code.** Claude reads the paper and the reference implementation,
  proposes structure, reviews what the user wrote, and flags every point where it is unsound or
  departs from the paper or the reference.
- **Claude writes code only when explicitly asked to**, one named component at a time ("please
  implement `build_network`", "sketch the network", "propose a fix for 5"). Asking a question,
  describing a design or confirming a decision is not such a request. When unsure, describe the
  change in prose and ask.
- **The user decides.** Claude recommends, with reasons; the user's decision is final and is recorded.

The goal is an implementation that follows the paper and the reference "as far as realistically
possible", with every deviation deliberate and documented. Read [guidelines.md](guidelines.md)
before the scope discussion: it holds the soft rules for fidelity, scope and design that earlier
implementations (LpBound, BayesCard) settled on.

## 0. Setup

1. Check that the optimizer directory contains the paper (a PDF) and the reference implementation
   (`reference-implementation/`). If either is missing, **stop and ask the user how to proceed.**
2. Create the working directory `~/.claude/claude-scratch/$ARGUMENTS/` (never `/tmp`, never the
   session scratchpad: the work spans several sessions and at least one restart is likely). It holds
   - `NOTES.md`, Claude's working notes (structure in [notes-template.md](notes-template.md)),
   - `paper.txt`, a text extract of the paper (`pdftotext`), so later sessions can grep it,
   - `experiments/`, every probe script with its output next to it (`<name>.py`, `<name>.out`).
3. If `NOTES.md` already exists, this is a resumed session: read it and
   `postbound_extensions/$ARGUMENTS/IMPLEMENTATION-SCOPE.md` first, re-read the code that changed
   since the last entry (`git status`, `git diff`), then summarize where the work stands in a few
   lines and continue with step 3. Do not repeat phases 1 and 2.

## 1. Understand the approach

Read, in this order:

1. the paper, fully, including the experimental section (defaults and hyperparameters are often
   only stated there);
2. the reference implementation, following the code path that produced the paper's results
   (entry scripts, flags, the modules they call), not every script in the repository;
3. the existing skeleton in the optimizer directory, if any, and the sibling optimizers it is meant
   to resemble or integrate with (e.g. SafeBound for LpBound, FactorJoin for BayesCard).

Then give the user **a short summary of the approach (about one paragraph)**, so both sides agree on
what is being built, and stop for their reaction. Record paper and reference summaries in `NOTES.md`,
including where the reference actually departs from the paper (it often does: different hyperparameters,
a different join strategy, workload-specific hacks). Do not substitute recollection of the paper for its text.

## 2. Scope and structure

Together with the user, decompose the approach into its **building blocks** (e.g. for BayesCard:
discretization, network structure, structure learning and CPT fitting, predicate-to-evidence
translation, exact inference, progressive sampling, configuration, persistence) and decide

- which blocks are in scope and which are not, with the reason (see guidelines.md, "Scope");
- the module layout and the main interfaces, following the patterns the playground already uses
  (see guidelines.md, "Design");
- hooks needed by known downstream users (another optimizer that will build on this one);
- the order in which components are built, and who writes each one (user or Claude, or open).

Scope questions usually come up one at a time in conversation. Answer the question that was asked, give
a recommendation, and let the user decide before drafting anything. When the picture is complete,
write `postbound_extensions/$ARGUMENTS/IMPLEMENTATION-SCOPE.md` from
[scope-template.md](scope-template.md) and **stop and ask the user to confirm it.**

## 3. Component loop

Work through the components in the agreed order, **one at a time.** Do not run ahead to the next
component before the current one is discussed and closed. For each component:

1. **Clarify** what the paper and the reference do for this component. Look it up in the reference
   code with `file:line` references; do not answer from the summary. If the user is choosing between
   options (a library, an encoding, an interface), check the options empirically with a probe instead of
   arguing from documentation (example: probing `KBinsDiscretizer` showed it merges distinct
   categorical values and silently drops bins, which ruled it out).
2. **Implement**, by whoever was assigned:
   - _The user implements it:_ wait until they ask for a review. Then review it following
     [review-standards.md](review-standards.md). The review answers two questions: **(a) is the
     logic sound, (b) does it match the paper and the reference.** Do not fix the code yourself.
     Propose a fix (prose or a short snippet in the reply) when asked to.
   - _Claude implements it:_ write it in the repository, following the existing code style and the
     skeleton's names. Changing a signature or a neighbouring type is fine when the user allowed it.
     Explain every change to existing interfaces and why it was needed. Verify the component with a
     probe against an independent oracle (brute force, a reference function replayed on the same input)
     before reporting it as done, and report what was _not_ exercised.
3. **Discuss** the open points: findings, deviations, decisions the user has to make. Present each
   as a short numbered item with a recommendation.
4. **Record** the outcome in `NOTES.md` (what was built, probe paths and results, decisions with
   dates) and update the component's status in `IMPLEMENTATION-SCOPE.md`. Deliberate deviations also go
   into the scope document's deviation list, so the README can be written from it later.

Settled points stay settled: if the user kept something deliberately (e.g. "the minimum value keeps its
own bucket"), do not raise it again in later reviews. Re-raise it only when new evidence changes the
trade-off, and say what changed.

A user detour (e.g. "what are these JOB corrections you mentioned?") is answered fully, recorded in the
notes, and then the loop resumes where it was.

## 4. Integration and finish

Experience from earlier implementations suggests this order once the core components exist:

1. **A complete forward pass early**, even with stub components: SQL query → internal representation
   → estimate/plan. Later tests only mean something end to end.
2. **A smoke test on a real database and workload** (see
   [../optimizer-audit/environments.md](../optimizer-audit/environments.md)), through the public
   entry points. Report accuracy and latency, and look for silent failures (ignored predicates,
   NaN, warnings that never appear when they should).
3. **Configuration in one place**: one frozen spec object as the single point of truth for all
   hyperparameters, defaults taken from the paper/reference (see guidelines.md).
4. **Persistence**: `store` / `load` / `load_or_build`, tested by building in one process and loading in a
   fresh one and comparing every output.
5. **README** in the format of the other optimizers (SafeBound, LpBound, BayesCard), with the
   faithful features, the deliberate deviations, and what is not implemented, written from the scope
   document's lists. Draft it when the user asks.
6. Suggest running `/optimizer-audit $ARGUMENTS` as the independent check. The scope document's decisions
   and deviations become settled items for the audit.

Do not commit unless the user asks.

## Throughout

- **Persist as you go.** After every component, decision or experiment, update `NOTES.md`. A
  restart must not lose anything that took more than a minute to find out.
- **Project-wide rules.** When the user states a rule that clearly applies beyond this optimizer ("this
  is probably a project-wide rule"), record it in `NOTES.md` and suggest adding it to
  [guidelines.md](guidelines.md), so later implementations and audits follow it.
- **Problems outside the repository** (PostBOUND, a third-party library): do not patch them. Work
  around them minimally in probes, and tell the user with a precise `file:line` and a reproduction.
- **Standalone tools** (query sampler, training-data generators) are out of scope unless the scope
  document lists them.
