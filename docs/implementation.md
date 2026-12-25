# CASPr implementation

The code serves the experiments. State as of 25 December 2026. Nothing of the model is built yet, apart from the throwaway pilot. The code starts from scratch.

Labels as in the research doc. **Test for anything added here:** which experiment needs it? If none, leave it out.

## 1. What to build, and when

| Stage | Build | Needed for |
|---|---|---|
| 1 | Token types, embedder, small encoder, projection, hinge. One in-memory dataset | One task overfits ten examples |
| 2 | Real data loading, splits, metrics, run config, seeds | The pilot on SICK, and any reported number |
| 2b | Two-segment inputs, word spans with features from a lexical resource, pairs with hard negatives | NLI and all pair tasks |
| 3 | Several tasks with uniform sampling, features on/off | Experiments A and B |
| 3b | Load a trained model, add a task or language, place tokens by averaging, freeze the model or not, re-test old tasks | Experiment C |
| 3c | Random query features and candidate sets in training. Ask one encoded input many queries | Experiment D |
| 3d | Spans without text, template expansion, a redaction step in pre-processing | Experiment E |
| 4 | Attention between queries, separate heads, target-to-target loss, as switches | Showcases |
| 5 | Adaptive sampler | Only if it becomes a contribution |

Stage 1 needs a choice for the margin.

**Merging (Settled).** Group features by role and key, multiply features by their polarity, average each group by weight, multiply each average by its gates (one per number), add to the identity, normalize. The identity is half key, half value. Details and open points in the research doc, section 3.1.

**Queries (Settled).** A query is an embedded task token with a start and an end. The cross-attention uses the same rotary code as the encoder. There is no combine function.

**Positions (Settled).** Each input token has a start and an end, end exclusive. Rotary attention uses half of the dimensions of each head for the start and half for the end.
- Pass start and end to the attention explicitly. Standard code uses the index in the array, which is wrong once spans are in the sequence.
- There is one input type: a token with a start and an end. Characters come from the text, spans are declared. No separate classes for segments and spans, and no tree.
- Spans may be declared relative to their own sentence, as long as the offset is added when the input is built.
- Checks such as "sentences are in order and don't overlap" belong to the code that builds an input for a task.

**Pilot.** `pilot/pilot.py` is one file that trains a small model on SICK, without features, and measures the speed of the machine. It is meant to be thrown away. It shows what stage 1 and 2 have to do, not how the code should look.

**Design checks (Settled).** The small tests behind design decisions are part of the repo, in their own folder `design_checks/`, one script per decision. Each script runs on its own, on a CPU, with fixed seeds. The results are in the experiments doc, section 8.
- `positions.py`: start and end against the alternatives.
- `query.py`: ways to combine the task and the anchor.
- `fusion.py`: ways to merge key, value and features.
- `spans.py`: whether words have to be declared to ask about them. Uses the attention code in `query.py`.
- `dropout.py`: leaving out groups of features during training. Uses the model in `groups.py`.
- `sampling.py`: whether adaptive mixing of tasks helps, and with which signal.
- `generate.py`: all at once, in rounds, or one character at a time.
- `combine.py`: whether two expectations combine without being trained together.
- `spectrum.py`: sentiment as one feature from -1 to 1.
- `negation.py`: whether "not" is needed in a question, and in which form.
- `amount.py`: whether features matter less with more data. Uses the model in `fusion.py`.
- `identity.py`: how key and value form the identity.
- `depth.py`: how many levels of features.
- `groups.py`: grouping by role and key, with a gate per group.
- `roles.py`: ways for a role to reach the merged vector.
- `feature_count.py`: whether many features drown a token's own value.
- `placeholders.py`: how long a placeholder should be. Uses the attention code in `query.py`.
- Now they hold a small copy of the attention code. Once the real model exists, they should import it, so that they test what we use.

## 2. Principles worth keeping

- No torch in core, so types and data logic can be tested alone.
- Vary data, not code: a new task or label is an entry, not a branch.
- Protocols over base classes. Frozen dataclasses. No Any.
- Explicit seeds passed down. No global random state in the data layer.
- Raise on construction errors, soft-drop messy data.
- Name things honestly.

**Revisit: registries everywhere.** Useful for tasks and ablation switches. Elsewhere, wait for a second case.

## 3. Data pipeline

Source, Adapter, Filter, Annotator, Example, Provider, Sampler. The separation is good: a new dataset touches the source or adapter, a new task touches the annotator.

**Keep**
- Hash-based splits, with the identity key chosen per dataset. See the experiments doc for official test sets and leakage.
- An annotator yields zero, one or many examples, and gives the label plus optional precedence tiers.
- Caching of deterministic steps.
- One pair annotator, configured by relation, for translation, synonym, same kind, is a and NLI. It should not become five annotators.

**Keep it small**
- A local-file source and a Hugging Face source are probably enough. No live feeds.
- One stable content key per example is enough for tracing.

## 4. Model code

- Use one embedder for inputs, tasks and targets. No separate label encoder.
- Keep labels out of the task token.
- Let the annotator hide any feature that gives away the answer.
- Make sure tagging uses the projected vector.
- One symbol table with qualified names. Separate key and value tables would learn a concept twice.
- Return loss per example as well as the mean.

## 5. Training loop

Lightning or a plain loop is **Open**. If Lightning:
- Hide task choice inside one training stream, so Lightning sees an ordinary dataloader.
- Do not rely on callback order. Keep sampler updates in one place.
- Store sampler state in the checkpoint.

**Parked:** introducing, pausing and resuming tasks by rule, per-example loss logs, embedding movement callback, multi-GPU. No core experiment needs them.

## 6. Decide at repo start

Python version, Lightning or a plain loop, experiment tracking, tooling. Keep CI to lint, types and tests.

## 7. What we take from the old code (Settled, 25 December 2026)

The old code is on the `legacy` branch. Its structure went in the right direction, but its model code implements an earlier design, so that is not reused.

| What | When | What changes |
|---|---|---|
| `LICENSE` | Done | Nothing. It covers everything in the repository, also the paper text |
| Automatic checks | Citation check: done. Lint, types and tests: with the first real code | One Linux job |
| Ruff, mypy, pytest, pre-commit, `pyproject.toml` | With the first real code | Trimmed. `design_checks/`, `pilot/` and `slides/` are excluded |
| Property tests for tokens (`tests/strategies/token.py`, `tests/unit/token.py`) | Stage 1 | Add weight, start and end. The role becomes a token |
| Import rules (`.importlinter`, only in the history of `legacy`, commit 7d5c7a2) | With `caspr/core` | Rewritten to enforce "no torch in core" |
| `Sampler` | When several tasks are trained together | Minimum share per task, and a state that can be saved |
| Ideas for signal tasks (`docs/tasks.md`, only in the history of `legacy`, commit 2f8acbe) | When choosing signal tasks | Nothing chosen yet |

Not carried over: the documentation site.
