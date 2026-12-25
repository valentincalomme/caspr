# CASPr implementation

The code serves the experiments. State as of 25 December 2026. Built: the model without features, the loss, and ten made-up examples in memory. That is stage 1 without the merge of features. What each part promises is in `specs/`.

Labels as in the research doc. **Test for anything added here:** which experiment needs it? If none, leave it out.

## 1. What to build, and when

| Stage | Build | Needed for |
|---|---|---|
| 1 | Token types, embedder, small encoder, projection, hinge. One in-memory dataset | One task overfits ten examples |
| 2 | Real data loading, splits, metrics, run config, seeds | The pilot on SICK, and any reported number |
| 2b | Two-segment inputs, word spans with features from a lexical resource, pairs with hard negatives | NLI and all pair tasks |
| 3 | Several tasks, with a sampler that can be replaced: adaptive, uniform or by size. Features on/off | Experiments A and B |
| 3b | Load a trained model, add a task or language, place tokens by averaging, freeze the model or not, re-test old tasks | Experiment C |
| 3c | Random query features and candidate sets in training. Ask one encoded input many queries | Experiment D |
| 3d | Spans without text, template expansion, a redaction step in pre-processing | Experiment E |
| 4 | Attention between queries, separate heads, target-to-target loss, each in its own class | Showcases |

**Built of stage 1:** tokens and features as data, inputs from segments, one vocabulary, the identity half of the merge, encoder, reader, nearest candidate and hinge. `caspr.experiments.first_prediction` learns ten made-up pairs by heart and predicts them. A token with features is refused until the merge can use them.

Stage 1 still needs a choice for the margin. It uses 0.2 for now, the untuned value of the pilot.

**Merging (Settled).** Group features by role and key, multiply features by their polarity, average each group by weight, multiply each average by its gates (one per number), add to the identity, normalize. The identity is half key, half value. Details and open points in the research doc, section 3.1.

**Queries (Settled).** A query is an embedded task token with a start and an end. The cross-attention uses the same rotary code as the encoder. There is no combine function.

**Positions (Settled).** Each input token has a start and an end, end exclusive. Rotary attention uses half of the dimensions of each head for the start and half for the end.
- Pass start and end to the attention explicitly. Standard code uses the index in the array, which is wrong once spans are in the sequence.
- There is one input type: a token with a start and an end. Characters come from the text, spans are declared. No separate classes for segments and spans, and no tree.
- Spans may be declared relative to their own sentence, as long as the offset is added when the input is built.
- Checks such as "sentences are in order and don't overlap" belong to the code that builds an input for a task.

**Pilot.** `pilot/pilot.py` is one file that trains a small model on SICK, without features, and measures the speed of the machine. It shows what stage 1 and 2 have to do, not how the code should look. The real code should replace it as soon as possible, and then it is deleted (Settled, 25 December 2026). That is when stage 2 can train on SICK and measure the speed.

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
- modular and reusable, on SOLID principles. Different approaches are tried by injecting another component, with a clear protocol for every part, not by writing code per experiment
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

**Revisit: registries everywhere.** Useful for tasks and ablation switches. Elsewhere, wait for a second case. This is about registries only. Every main part does have a Protocol, also with one implementation (8.2).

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

**Mixing tasks (Settled).** Adaptive by default, as in the research doc, 3.7. Another class gives uniform sampling, which the other documents also call equal. Experiment B needs a third one, by size. The design is in 8.3.

**PyTorch Lightning and MLflow (Settled, 25 December 2026).** Lightning runs the training, MLflow records the runs. Both stay in one folder each (8.1). With Lightning:
- Hide task choice inside one training stream, so Lightning sees an ordinary dataloader.
- Do not rely on callback order. Keep updates of the sampler in one place.
- Store the state of the sampler in the checkpoint.

**When training ends (Settled, 25 December 2026).** The only real end is that no training example gives any loss. Everything else is early stopping: on time, on the number of training examples, or on something else. The design is in 8.4.

**Reported weights (Settled, 25 December 2026).** Always those at the end of training, never the best ones along the way. If a task is expected to peak early and then get worse, that calls for a stopping rule about that task, chosen before the run.

**Parked:** introducing, pausing and resuming tasks by rule, per-example loss logs, embedding movement callback, multi-GPU. No core experiment needs them.

## 6. Decide at repo start

**Settled, 25 December 2026**
- **Training and tracking:** Lightning and MLflow (section 5).
- **Python 3.15.** Lightning 2.6.6 lists support up to 3.13 only, but it ran on 3.15.3 in our small test (8.3), as did MLflow 3.19.0 and PyTorch 2.16.0. On the beta 3.15.0b4 MLflow failed, so use a final version.
- **An experiment is a TOML file,** read into frozen dataclasses. No extra dependency, and a file can be compared and logged as it is.

- **Tests cover everything,** not only `src/caspr`. Design checks become tests as well (8.7).

Keep CI to lint, types and tests. The import rules and the thesis links of 8.6 run as tests.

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

## 8. Design of the codebase (proposal, 25 December 2026, Settled where marked)

Only the parts of stage 1 listed in section 1 are built. The other names and skeletons are a starting point. They follow the stages of section 1, so a file is only made when its stage needs it.

### 8.1 Layout

```
src/caspr/
  core/          Token, Feature, Input, Example, schema of keys and roles. Standard library only
  data/          sources, adapters, filters, annotators, splits, feature sources, samplers. No torch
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
- `tests/test_import_rules.py` checks this on every run. It also keeps PyTorch out of `core` and `data`.
- So Lightning or MLflow can be replaced without touching the model or the data.

### 8.2 Protocols and injection

**Settled, 25 December 2026:**
- **Every main part has a clear Protocol,** even if there is only one implementation.
- **A variant is a class, not a flag.** A component receives its parts in the constructor and only knows their Protocol. It never asks which variant it has.
- **Not everything is configurable.** A second class is written when an experiment compares it.

| Protocol | Implementations | Needed for |
|---|---|---|
| `Source`, `Adapter`, `Filter`, `Annotator` | one per dataset or task | All |
| `FeatureSource` | `DeclaredFeatures`, `NoFeatures`, `ShuffledFeatures` | A |
| `InputBuilder` | `SegmentInput`, `SeparatorInput`, both together | A |
| `Sampler` | `AdaptiveSampler`, `UniformSampler`, `SizeSampler`, `ReplaySampler` | B |
| `Merge` | `GatedMerge`, `RGCNMerge` | A |
| `Encoder`, `Reader`, `Objective` | one each | All |
| `StopRule` | `NothingLeftToLearn`, `MaxExamples`, `MaxCompute`, `MaxHours` | All |
| `Producer` | one at a time, all at once, in rounds | Generation |
| `Adaptation` | declare, average, tokens only, all, from scratch | C |
| `Tracker` | `MLflowTracker`, `MemoryTracker` for tests | All |

Three things are not classes:
- **Plain values:** tasks, languages, amount of data, seed, number of levels, share of old data.
- **Data:** hints (D) and placeholders (E) are other tokens in the input or the task, so the code stays the same.
- **Settled parts of the design,** such as start and end positions or half key and half value. The alternatives stay in `design_checks/`.

**One place turns names into classes.** The TOML file is text, so somewhere `kind = "uniform"` has to become a `UniformSampler`. That is a small factory in `experiments/build.py`, and the only place that knows the names. In a test or a notebook, you pass the object yourself:

```python
trainer = CasprTrainer(model=model, sampler=UniformSampler(tasks=tasks, seed=0), tracker=MemoryTracker())
```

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

### 8.3 The sampler

```python
class Sampler(Protocol):
    """Decides which tasks fill the batches of the next round."""
    def plan(self, round: int) -> Plan: ...          # per step, which task fills each place
    def observe(self, answers: Mapping[TaskName, Sequence[Answer]]) -> None: ...
    def state(self) -> SamplerState: ...
    def restore(self, state: SamplerState) -> None: ...

class AdaptiveSampler: ...   # tasks whose answers still change are drawn more often
class UniformSampler: ...    # observe does nothing
class SizeSampler: ...       # observe does nothing
class ReplaySampler: ...     # repeats a recorded plan, and can skip tasks
```

```toml
[sampler]
kind = "adaptive"      # or "uniform", "by_size", "replay"
look_every = 50        # steps. The values of the design check (8.19), not tuned on real data
minimum_share = 0.33   # of an equal share. Also the fixed share of a small task
watch_from = 640       # tasks with fewer training examples are not watched
```

- **Every task keeps a minimum share (Settled),** so that it isn't forgotten.
- **A task with little data gets a fixed share, equal to that minimum (Settled).** It is not watched. Both numbers are a starting point and can be adjusted. What matters is that there is a floor. The 640 comes from watching 64 examples, which is a tenth of it.
- **Watched examples come out of the task's own amount.** A task with 1,000 examples trains on 936 and watches 64, so "1,000 examples" is the whole truth.

- **The sampler picks tasks, not examples.** Every task has its own fixed order of examples, made from the seed. The tenth NLI example is the same one in every run with that seed, whatever the sampler does.
- **Every plan is recorded,** so a run can be repeated with some tasks skipped (experiments doc, B).
- **One round between two looks is one Lightning epoch.** At the start of a round, the batches of the whole round are planned. At the end, the answers on the held-out examples go to the sampler, and a checkpoint is saved. The shares never change halfway a round.
- **Randomness belongs to a round.** Every round gets its own seeds, made from the seed of the run and the number of the round. The dataloader has a generator of its own.
- **Skipping leaves gaps.** A step can end up without examples. Lightning leaves out such a step and calls no hooks for it, so its step counter falls behind. The learning rate has to follow the step of the plan instead.
- **Skipping makes batches smaller.** Divide the summed loss by the planned size of the batch, not by what is left. Otherwise an example counts more when other tasks are skipped.

**Tried on made-up data,** with throwaway scripts that are not in the repository (Lightning 2.6.6, PyTorch 2.16.0, processor only, Python 3.15.3):
- A run that stopped after 6 of 12 rounds and continued ended with exactly the same weights as an unbroken one, with the adaptive and the uniform sampler, and also with two loading processes. Without the seeds per round it did not, not even with uniform sampling (seen on Python 3.13 and 3.14).
- A plan recorded with the adaptive sampler and repeated with tasks skipped gave the other tasks the same examples at the same steps.
- Not tested on a graphics card.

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

- **A run can stop and continue without changing its result (Settled).** It continues from the last finished round, so at most one round is done again. How is in 8.3.
- **A run stops for a reason, and the reason is recorded.** Several rules can be active, and the first one that applies stops the run:

```python
class StopRule(Protocol):
    def check(self, progress: Progress) -> StopReason | None: ...

class NothingLeftToLearn: ...   # no training example gives any loss
class MaxExamples: ...
class MaxCompute: ...           # characters read, the same on every machine
class MaxHours: ...
```

- **"No loss" has to be checked with care.** Loss is measured without dropout, over the whole training set. To keep that cheap, remember per example whether it gave loss the last time, and only do the full check when none did. This is one yes or no per example, not the per-example logs that are Parked.
- **At zero loss, the run has to be stopped actively.** The gradient is zero, but weight decay and the momentum of the optimizer would still move the weights.
- **Always set a second rule.** Zero loss may never come, for example if two equal texts have different labels. In the training part of SICK this does not occur (4,439 pairs, English and Dutch, checked). Whether a small model gets there is unknown.
- **A rule about one task** is one more class, written when an experiment needs it. If it looks at held-out examples, those count as data of that task.
- **Hours differ per machine and per day.** A run that stopped on time records its last step, and a repeat stops at that step.
- **Unknown or missing settings stop the run.** No silent defaults for anything an experiment varies.
- **Every run records:** the full settings, the commit, a hash of `uv.lock`, the fingerprint of the data, the machine, the number of steps, the hours, why it stopped, every score per seed, and the plan of the sampler.
- **A run with uncommitted changes is marked as a trial** and never gets into a table of the thesis.
- **Finished runs are skipped,** found by a hash of settings, code and data. So a long series can be stopped at night and continued.
- **Tables and figures of Section 5 are made from the recorded runs** by a script, never typed over.
- **What "reproducible" means here:** the same result on the same machine with the same versions. On another machine, a result within the spread between seeds. The thesis should say it that way.
- MLflow keeps its records in one local SQLite file, without a server. Its older way, a folder of files, no longer gets updates.
- Tracking sits behind a small Protocol (`settings`, `score`, `file`), with a version in memory for the tests.

### 8.5 Data

- **`data/manifest.toml`** lists every source: address, version, SHA-256, licence, and the source to cite. A file with another checksum stops the run.
- **Raw files are never changed.** Each step (adapter, filter, annotator, feature source) is a pure function with a name and settings. Its result is cached under a hash of its input, its settings and its code version.
- **Nothing disappears silently.** A filter returns the example or a reason. Every run gets a report: how many examples came in, how many were dropped per reason, how many are left per task, language, label and split.
- **Every example can be traced** to its source and line, by one stable key. The split follows from a key that all translations of one sentence share.
- **Tests on the real files,** run separately because they need downloads: no sentence in two splits (SICK breaks this, see the open questions in `specs/data/sick.md`), no answer among the input features, counts equal to those in the thesis.

```python
class Filter(Protocol):
    def __call__(self, record: Record) -> Record | Dropped: ...

@dataclass(frozen=True, kw_only=True)
class Dropped:
    key: ExampleKey
    reason: DropReason     # a Literal, so every reason is known beforehand
```

### 8.6 From code to thesis and back

Every part has a spec in `specs/`: what it promises, which section of the thesis it implements, and which experiments need it. Every promise has a number, and its tests name that number. The rules are in `specs/README.md`. The module only says where its spec is:

```python
"""Merges a token and its features into one vector.

Spec: specs/model/merge.md
"""
```

`specs/check_specs.py` reads the headings in `paper/` and fails if number and title don't match, so a renumbered section shows up right away. It also fails if a built part has a promise without a test. Experiment files name their research question with `answers`.

### 8.7 Tests

- **100% of lines and branches, of everything (Settled):** `src/caspr`, `design_checks/`, and the scripts in `paper/` and `slides/`. Checked in CI. An exception needs a reason next to it. Coverage shows what ran, not what was checked, so it is the lower limit and not the goal.
- **Every test says in one sentence which promise it checks,** and names the section if it comes from the thesis.

| Kind | Example |
|---|---|
| Worked examples | The table of 3.2.5 as a test: gates given, final vector 0.50, 0.23, 0.81, 0.20 |
| Properties, with Hypothesis | The order of features doesn't matter. A weight alone in its group has no effect. Every vector has length 1 |
| Every Protocol | One set of tests per Protocol, run on all its implementations |
| Learning | A tiny model learns ten examples by heart |
| Repeating | Same seed, same weights. Stop and continue, same weights |

- All of these run on a processor, with tiny models and without downloads.
- To test the worked example, the merge must accept given gates. That is what injecting components is for.

**Design checks as tests (Settled as an idea, 25 December 2026).** A check passes if the design idea holds:

```python
@pytest.mark.design_check
def test_groups_beat_a_plain_sum_on_new_labels() -> None:
    """Features in groups reach new labels better than one big sum. Thesis: 3.2.2, results: 8.7."""
    scores = compare(merges=[GatedMerge, PlainSum], seeds=range(5))
    assert scores["GatedMerge"].mean > scores["PlainSum"].mean + MARGIN
```

- **It tests the real model code,** no longer a copy. If a later change breaks an assumption of the design, a test fails.
- **The margin is written down before running,** and is larger than the spread between seeds. A failing check is a finding. Don't adjust the margin until it passes.
- **Some checks found no difference, or a small advantage for the other option,** such as R-GCN in 8.15. Their test says what the decision rests on, such as "not clearly worse", and not that ours wins.
- **They run apart from the fast tests,** because each takes minutes: when the code they use changes, and before results go into the thesis. For coverage, each also runs in a tiny version of a few steps, without judging the result.
- **To settle:** section 7 excludes `design_checks/` and `slides/` from the lint and type rules. Now that they are tested code, that may have to change.
- **The pilot gets no tests (Settled).** The real code replaces it as soon as possible, and then it is deleted.
