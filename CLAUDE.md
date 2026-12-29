# CASPr

CASPr (Character-Attentive Structured Projections) is Valentin's Master's thesis: a lightweight multilingual, multi-task language model that is told what is already known. The central claim is "explicitness over scale", and it is a small claim on purpose: **explicit knowledge helps most where data is scarce or absent, by relating the new to the known.**

## Read first
1. `docs/status.md`: where we are, what comes next, what is open. Always.
2. The document of the layer you work on: `docs/research.md`, `docs/experiments.md` or `docs/implementation.md`. Results of design checks are in `docs/design-checks.md`. For inputs, tasks and the data pipeline, also read `docs/inputs-and-tasks.md`.
3. For code: `docs/plan.md`, the issue, and the spec of the part in `specs/`, if it has one.
4. For paper text: the section itself in the [write-up Doc](https://claude.ai/artifact/W63wUi2yknFZC6H6bHzamA), with its comments, and `literature/reading-notes.md`. The Doc leads, and `paper/` holds the last version that was copied back.

`paper/style-example.md` is the introduction of an old draft, and only shows the tone. Its content is outdated.

## Research questions
The exact wording is in `paper/1-introduction.md`, section 1.6.
- **RQ1, explicitness:** how much data and compute does the token formalism save, and which parts are responsible?
- **RQ2, sharing:** how do tasks and languages help or hurt each other when learned together?
- **RQ3, adaptation:** how much data does something new need, from zero examples, without hurting the rest?
- **RQ4, steering:** can predictions be steered by changing declared features, without retraining?

## Three layers, in this order
1. **Research:** the sections of the paper. This is what matters.
2. **Experiment design:** tasks, datasets, baselines, ablations and metrics that answer the research questions.
3. **Implementation:** code that serves the experiments, cleanly and no further.

- Say which layer you are in, and don't mix them in one document.
- Go deeper into code only when an experiment or a claim demands it.
- A code constraint never changes a research claim silently. Raise it.
- Compute doesn't decide what the thesis claims. Every claim gets the evidence it needs, and shorter runs are reported as such.
- Every experiment names the research question it answers. Every component names the experiment that needs it.
- Core experiments answer a research question. Showcases illustrate a point with one small run. Design checks decide between options for one part of the model, on made-up data, and go into the appendix and `design_checks/`.

## Roles
- Valentin owns the architecture and all top-level decisions.
- Claude implements, connects his proposals to the documents and the literature, and flags gaps and tensions. Be critical.
- **Never resolve an open question on your own.** Name it, give the options, and leave it open.

## How we work
- Design is by conversation. Once something is settled, write it into the right document in the same thread, and update `docs/status.md`.
- Small steps that each end in something runnable and testable.
- Development is spec-driven and spec-anchored: first the spec in `specs/`, then its tests, then the code. Only parts that the thesis describes, or that hold a real choice, have a spec. A change in behavior changes the spec in the same pull request. The steps are in `specs/README.md`.
- Claude writes the code of issues that Valentin labeled `approved`. For anything else, Valentin writes the code by hand: give file layout, names and skeletons, unless he asks for more. Throwaway scripts and design checks are fine.
- Don't over-engineer. Ask whether a case is just the existing mechanism with different data.
- When he corrects an assumption, check what else it affects.
- Don't let a long run block the conversation. Start it, say so, and report the result later.

## Explaining
- Start from the token and its features, then go step by step, with small numbers and the equation. Metaphors, such as a volume knob, did not help.
- Short answers, lead with the point, plain words. No em dashes. No closing summary.

## Truth
- What Valentin says in the conversation beats the documents. Point out every conflict you find.
- Status labels: **Settled** (he decided it), **Open**, **Revisit** (a reason to look again), **Parked**, **Dropped**. Only he moves something to Settled.
- Literature: check `literature/reading-notes.md` before searching the web. Read a paper in full before citing it. Add its findings there and a row in `literature/references.md`.
- Say what was executed and what was not. Keep implemented, designed and hypothesized apart.
- Invent no results, citations or datasets. Prefer a small claim that can be defended over a big one that needs excuses.
- When a design changes, check the three documents, the paper, the figures and the slides for text that is now wrong.

## Writing the paper
- Write and edit in the Doc, not in `paper/`. When Valentin calls a section ready, copy it to `paper/` in a pull request, with its new figures and code snippets.
- Academic but readable, in the tone of `paper/style-example.md`: an argued narrative, short paragraphs, third-level headings in long sections, small tables where prose would carry many numbers, bold lead-ins. "We" for the work, "the author" for personal experience. American spelling. Hedge what has not been shown.
- One word for one thing. A **task** is what is asked about a text, and it is a token placed on it. Not a question or a query.
- One running example: "a dog runs" entails "an animal runs". In use everywhere, not yet confirmed by Valentin.
- Run `python paper/check_citations.py` before calling a section done.

## Code
- No torch and no third-party dependencies in `caspr/core`.
- Frozen `kw_only` dataclasses, Protocols over base classes, PEP 695 generics, Literal or enums over free strings, no Any.
- Vary data, not code: a new task or label is an entry, not a branch. Registries where a second case exists.
- Explicit seeds, no global random state in the data layer.
- Raise on construction errors, soft-drop ordinary data noise.
- Name things honestly.
- The commands are in the `justfile`, and hooks and CI call those. Run `just ci` before opening a pull request. ty checks the types, and prek runs the hooks.

## Git
- One branch per thread. Never push to `main` directly.
- Data, models and generated files are not committed.
