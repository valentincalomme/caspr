# CASPr implementation

The code serves the experiments. State as of 25 December 2026. Nothing of the model is built yet, apart from the throwaway pilot. The code starts from scratch.

Labels as in the research doc. **Test for anything added here:** which experiment needs it? If none, leave it out.

## 1. What to build, and when

| Stage | Build | Needed for |
|---|---|---|
| 1 | Token types, embedder, small encoder, projection, hinge. One in-memory dataset | One task overfits ten examples |
| 2 | Real data loading, splits, metrics, run config, seeds | The pilot on SICK, and any reported number |
| 2b | Two-segment inputs, word spans with features from a lexical resource, pairs with hard negatives | NLI and all pair tasks |
| 3 | Several tasks, with the mix as a switch: adaptive, uniform or by size. Features on/off | Experiments A and B |
| 3b | Load a trained model, add a task or language, place tokens by averaging, freeze the model or not, re-test old tasks | Experiment C |
| 3c | Random query features and candidate sets in training. Ask one encoded input many queries | Experiment D |
| 3d | Spans without text, template expansion, a redaction step in pre-processing | Experiment E |
| 4 | Attention between queries, separate heads, target-to-target loss, as switches | Showcases |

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

## 2. Principles

**What the code has to be (Settled, 25 December 2026, in Valentin's words):**
- thoroughly tested: 100% coverage, with well-documented tests
- modular and reusable, on SOLID principles. Different approaches are tried by injecting another component or changing a flag, not by writing code per experiment
- experiments that can be tracked and reproduced
- data handling that is explicit, transparent and reproducible
- ideally, easy to connect to the part of the research it implements

Section 8 proposes how. **Also:**

- No torch in core, so types and data logic can be tested alone.
- Vary data, not code: a new task or label is an entry, not a branch.
- Protocols over base classes. Frozen dataclasses. No Any.
- Explicit seeds passed down. No global random state in the data layer.
- Raise on construction errors, soft-drop messy data.
- Name things honestly.

**Revisit: registries everywhere.** Useful for tasks and ablation switches. Elsewhere, wait for a second case. This limits "modular" on purpose: a part becomes replaceable when an experiment replaces it (8.2).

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

**Mixing tasks (Settled).** Adaptive by default, as in the research doc, 3.7. One setting switches it off and gives uniform sampling, which the other documents also call equal. Experiment B needs a third choice, by size. The design is in 8.3.

**Lightning or a plain loop: Open.** Valentin called PyTorch Lightning and MLflow "a great way" to get trackable and reproducible runs. Proposal: use both. If Lightning:
- Hide task choice inside one training stream, so Lightning sees an ordinary dataloader.
- Do not rely on callback order. Keep updates of the mix in one place.
- Store the state of the mix in the checkpoint.

**Parked:** introducing, pausing and resuming tasks by rule, per-example loss logs, embedding movement callback, multi-GPU. No core experiment needs them.

## 6. Decide at repo start

| Question | Options | Proposal |
|---|---|---|
| Training loop | Lightning, or a plain loop | Lightning, only inside `caspr/training` |
| Experiment tracking | MLflow, or plain files per run | MLflow with a local SQLite file, only inside `caspr/tracking` |
| Python version | 3.13 or 3.14 | 3.13. Lightning 2.6.6 lists support up to 3.13. It also ran on 3.14 in our small test (8.3) |
| How an experiment is written down | A TOML file, Python code, or a tool such as Hydra | TOML, read into frozen dataclasses. No extra dependency, and a file can be compared and logged as it is |
| What 100% coverage covers | Only `src/caspr`, or every script | Lines and branches of `src/caspr`. Not `design_checks/`, `pilot/`, `slides/` and `paper/` |

Keep CI to lint, types and tests. The import rules and the thesis links of 8.6 run as tests.

## 7. What we take from the old code (Settled, 25 December 2026)

The old code is on the `legacy` branch. Its structure went in the right direction, but its model code implements an earlier design, so that is not reused.

| What | When | What changes |
|---|---|---|
| `LICENSE` | Done | Nothing. Whether it covers the paper text is open |
| Automatic checks | Citation check: done. Lint, types and tests: with the first real code | One Linux job |
| Ruff, mypy, pytest, pre-commit, `pyproject.toml` | With the first real code | Trimmed. `design_checks/`, `pilot/` and `slides/` are excluded |
| Property tests for tokens (`tests/strategies/token.py`, `tests/unit/token.py`) | Stage 1 | Add weight, start and end. The role becomes a token |
| Import rules (`.importlinter`, only in the history of `legacy`, commit 7d5c7a2) | With `caspr/core` | Rewritten to enforce "no torch in core" |
| `Sampler` | When several tasks are trained together | Minimum share per task, and a state that can be saved |
| Ideas for signal tasks (`docs/tasks.md`, only in the history of `legacy`, commit 2f8acbe) | When choosing signal tasks | Nothing chosen yet |

Not carried over: the documentation site.

## 8. Design of the codebase (proposal, 25 December 2026)

Nothing here is built. Names and skeletons are a starting point for writing the code by hand. They follow the stages of section 1, so a file is only made when its stage needs it.

### 8.1 Layout

```
src/caspr/
  core/          Token, Feature, Input, Example, schema of keys and roles. Standard library only
  data/          sources, adapters, filters, annotators, splits, feature sources, task mix. No torch
  model/         merge, encoder, reader (the cross-attention), comparison with candidates
  objective/     ranking hinge
  evaluation/    metrics, and the reference scores such as word overlap
  training/      the only place that imports Lightning
  tracking/      the only place that imports MLflow
  experiments/   settings, build.py, run.py
experiments/     one TOML file per experiment
data/            manifest.toml is committed, the data itself is not
tests/           same folders as src/caspr
```

- **Imports point one way:** `core` knows nothing of the rest. `data` and `model` know only `core`, and not each other. Only `experiments/build.py` knows every concrete class.
- So Lightning or MLflow can be replaced without touching the model or the data.
- **`.gitignore` has to change first.** Its line `data/` hides every folder with that name, so also `src/caspr/data/`. It should be `/data/*`, with an exception for the manifest.

### 8.2 Switches

A component receives its parts in the constructor and only knows their Protocol. `build.py` reads the settings and picks the parts. **Something becomes a switch only if an experiment compares it:**

| Switch | Choices | Needed for |
|---|---|---|
| `features` | none, declared, shuffled. And per place: words, segments, labels | A |
| `layout` | segments, separator, both. Order of the texts fixed or shuffled | A |
| `merge` | gates, gates without roles, R-GCN | A |
| `levels` | 0, 1, 2 | A, parts |
| `tasks`, `languages`, `amount` | lists and numbers | A, B, C |
| `mix` | adaptive, uniform, by size | B |
| `adapt` | declare, average, tokens only, all, from scratch. Share of old data | C |
| `hints` | none, correct, irrelevant, wrong | D |
| `placeholders` | marker, type, type with features, removed | E |
| `producer` | one at a time, all at once, in rounds | Generation |

**Not a switch,** because it is Settled and no experiment on real data varies it: start and end positions, how a query is formed, half key and half value, polarity on the value half. The alternatives stay in `design_checks/`.

```python
class Merge(Protocol):
    """Turns tokens and their features into one unit vector each."""
    def __call__(self, tokens: TokenBatch) -> Tensor: ...

class FeatureSource(Protocol):
    """Says what is declared about a token."""
    def features(self, token: Token) -> tuple[Feature, ...]: ...

@dataclass(frozen=True, kw_only=True)
class NoFeatures: ...                       # the model without explicit knowledge

@dataclass(frozen=True, kw_only=True)
class ShuffledFeatures:                     # the control of experiment A
    inner: FeatureSource
    seed: int
```

### 8.3 The task mix

```python
class TaskMix(Protocol):
    def shares(self) -> Mapping[TaskName, float]: ...
    def observe(self, answers: Mapping[TaskName, Sequence[Answer]]) -> None: ...
    def state(self) -> MixState: ...
    def restore(self, state: MixState) -> None: ...

class UniformMix: ...     # observe does nothing
class BySizeMix: ...      # observe does nothing
class AdaptiveMix: ...    # minimum_share, smoothing
```

```toml
[mix]
kind = "adaptive"      # or "uniform", or "by_size"
look_every = 50        # steps. The values of the design check (8.19), not tuned on real data
minimum_share = 0.33   # of an equal share
```

- **Everything else stays the same** when the mix changes: same stream, same seeds, same steps, and the held-out examples are looked at in every case. So the cost of looking doesn't differ between versions, and the share of each task can be compared.
- **One round between two looks is one Lightning epoch.** At the start of a round, the batches of the whole round are drawn from the shares. At the end, the answers on the held-out examples update the mix, and a checkpoint is saved. The mix never changes halfway a round.
- **Randomness belongs to a round.** Every round gets its own seeds, made from the seed of the run and the number of the round. The dataloader has a generator of its own.
- **Tried on made-up data, with a throwaway script that is not in the repository** (Lightning 2.6.6, PyTorch 2.16.0, processor only, 12 rounds, Python 3.13 and 3.14, adaptive and uniform): a run that stopped after 6 rounds and continued ended with exactly the same weights as an unbroken one, also with two loading processes. Without the seeds per round it did not, not even with uniform sampling. Not tested on a graphics card.

**Open, for the experiment design:**
- **B compares two things at once with an adaptive mix.** If a task is left out, the others get more batches. A gain can then come from sharing or from more training. Options: report the share of each task, repeat the main comparison with uniform sampling, or replay a recorded mix.
- **Looking needs examples.** In C with 10 examples, 64 held-out texts of the new task are extra data, even without labels. Options: take them from the 10, look at the old tasks only, or use uniform sampling in C.

### 8.4 Runs that can be tracked and repeated

An experiment is one file. It names what it varies, and every combination becomes one run:

```toml
name = "a-features"
answers = "RQ1"
depth = "full"                # decided beforehand, see the experiments doc, section 4

[data]
languages = ["en"]

[vary]
tasks = [["nli"]]             # the second task is still open
features = ["none", "declared", "shuffled"]
amount = [100, 500, 2000, "all"]   # made-up amounts
seed = [0, 1, 2, 3, 4]
```

- **Unknown or missing settings stop the run.** No silent defaults for anything an experiment varies.
- **Every run records:** the full settings, the commit, a hash of `uv.lock`, the fingerprint of the data, the machine, the number of steps, the hours, every score per seed, and the share of each task per round.
- **A run with uncommitted changes is marked as a trial** and never gets into a table of the thesis.
- **Finished runs are skipped,** found by a hash of settings, code and data. So a long series can be stopped at night and continued.
- **Tables and figures of Section 5 are made from the recorded runs** by a script, never typed over.
- **What "reproducible" means here:** the same result on the same machine with the same versions. On another machine, a result within the spread between seeds. The thesis should say it that way.
- Tracking sits behind a small Protocol (`settings`, `score`, `file`), with a version in memory for the tests.

### 8.5 Data

- **`data/manifest.toml`** lists every source: address, version, SHA-256, licence, and the source to cite. A file with another checksum stops the run.
- **Raw files are never changed.** Each step (adapter, filter, annotator, feature source) is a pure function with a name and settings. Its result is cached under a hash of its input, its settings and its code version.
- **Nothing disappears silently.** A filter returns the example or a reason. Every run gets a report: how many examples came in, how many were dropped per reason, how many are left per task, language, label and split.
- **Every example can be traced** to its source and line, by one stable key. The split follows from a key that all translations of one sentence share.
- **Tests on the real files,** run separately because they need downloads: no sentence in two splits, no answer among the input features, counts equal to those in the thesis.

```python
class Filter(Protocol):
    def __call__(self, record: Record) -> Record | Dropped: ...

@dataclass(frozen=True, kw_only=True)
class Dropped:
    key: ExampleKey
    reason: DropReason     # a Literal, so every reason is known beforehand
```

### 8.6 From code to thesis and back

Two lines in the docstring of every module that implements a part of the design:

```python
"""Merges a token and its features into one vector.

Thesis: 3.2.3 Gates
Needed for: A
"""
```

A test reads the headings in `paper/` and fails if number and title don't match, so a renumbered section shows up right away. The same script prints a table of section, module, tests and experiments. Experiment files do it with `answers`.

### 8.7 Tests

- **100% of lines and branches,** checked in CI. An exception needs a reason next to it. Coverage shows what ran, not what was checked, so it is the lower limit and not the goal.
- **Every test says in one sentence which promise it checks,** and names the section if it comes from the thesis.

| Kind | Example |
|---|---|
| Worked examples | The table of 3.2.5 as a test: gates given, final vector 0.50, 0.23, 0.81, 0.20 |
| Properties, with Hypothesis | The order of features doesn't matter. A weight alone in its group has no effect. Every vector has length 1 |
| Every choice of a switch | One set of tests per Protocol, run on all its versions |
| Learning | A tiny model learns ten examples by heart |
| Repeating | Same seed, same weights. Stop and continue, same weights |

- All of these run on a processor, with tiny models and without downloads.
- To test the worked example, the merge must accept given gates. That is what injecting components is for.
