# CASPr implementation

The code serves the experiments. State as of 25 December 2026. Built: stage 1, and from later stages the feature sources, the samplers and the word pairs. No run was long enough yet to compare anything. What the main parts promise is in `specs/`.

Labels as in the research doc. **Test for anything added here:** which experiment needs it? If none, leave it out.

## 1. What to build, and when

| Stage | Build | Needed for |
|---|---|---|
| 1 | Token types, embedder, small encoder, projection, hinge. One in-memory dataset | One task overfits ten examples |
| 2 | Real data loading, splits, metrics, run config, seeds | Any run on SICK, and any reported number |
| 2b | Two-segment inputs, word spans with features from a lexical resource, pairs with hard negatives | NLI and all pair tasks |
| 3 | Several tasks, with a sampler that can be replaced: adaptive, uniform or by size. Features on/off | Experiments A and B |
| 3b | Load a trained model, add a task or language, place tokens by averaging, freeze the model or not, re-test old tasks | Experiment C |
| 3c | Random query features and candidate sets in training. Ask one encoded input many queries | Experiment D |
| 3d | Spans without text, template expansion, a redaction step in pre-processing | Showcases S8 and S9 |
| 4 | Attention between queries, separate heads, target-to-target loss, each in its own class | Showcases |

**Built of stage 1:** tokens and features as data, inputs from segments, one vocabulary, the merge with groups and gates, encoder, reader, nearest candidate and hinge. `caspr.experiments.first_prediction` learns ten made-up pairs by heart and predicts them.

**Built of later stages,** but not yet used in any experiment:
- **Features** declared from a file, left out, or shuffled as a control (`specs/data/features.md`). What CASPr knows from the start is in `src/caspr/data/known/` and is used if nothing else is passed. An experiment asks for them with `[features.files]`.
- **The samplers:** adaptive, uniform and by size (`specs/data/samplers.md`). They are connected to training (`specs/data/mix.md`). Repeating a recorded plan is not built.
- **Words in a text** can get a token of their own, with their meaning in WordNet if that is certain (`specs/data/words.md`). An experiment asks for them with `words = "certain"` in its features. English and Dutch.
- **Placeholders and templates** (`specs/data/placeholders.md`). A task about a label can take words out of its training texts with `redact`: a typed or generic placeholder, nothing, or another word with the same label. Templates are read from text and filled in by code. Templates are for showcase S8, and redacting is for S9.
- **Writing a text** one character at a time, all at once or in rounds (`specs/model/producer.md`). A task that writes names its way with `producer`.
- **Adding something new to a trained model** (`specs/training/adapt.md`).
- **Word pairs:** translation, same kind and "is a" as data for one piece of code (`specs/data/word_pairs.md`). The words come from Wordnet and ConceptNet (`specs/data/lexicon.md`), or from a made-up list of nine concepts to try things out.

There is no margin (Valentin, 26 December), only an `epsilon` of 0.001 that says when two distances count as separated (27 December). Specs: `specs/objective/hinge.md`.

**Merging (Settled).** Group features by role and key, multiply features by their polarity, average each group by weight. The result is a weighted average of the token itself and its groups, with gates as weights (one per number), and a tanh at the end. Changed on 26 December 2026. The identity is half key, half value. Details and open points in the research doc, section 3.1.

**Queries (Settled).** A query is an embedded task token with a start and an end. The cross-attention uses the same rotary code as the encoder. There is no combine function.

**Positions (Settled).** Each input token has a start and an end, end exclusive. Rotary attention uses half of the dimensions of each head for the start and half for the end.
- Pass start and end to the attention explicitly. Standard code uses the index in the array, which is wrong once spans are in the sequence.
- There is one input type: a token with a start and an end. Characters come from the text, spans are declared. No separate classes for segments and spans, and no tree.
- Spans may be declared relative to their own sentence, as long as the offset is added when the input is built.
- Checks such as "sentences are in order and don't overlap" belong to the code that builds an input for a task.

**Design checks (Settled).** The small tests behind design decisions are part of the repo, in their own folder `design_checks/`, one script per decision. Each script runs on its own, on a CPU, with fixed seeds. The results are in `docs/design-checks.md`, with what each one tests.
- Most still hold a small copy of the attention code. What happens to each of them is in 8.12.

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

Valentin's design of 26 December 2026, built on 27 December. The full text, with code that runs, is in `docs/inputs-and-tasks.md`, sections 7 to 15. **Each difference between datasets or tasks is handled in one place.**

| Step | Takes | Gives | In the library |
|---|---|---|---|
| **Source** | A list, a table, a file with lines of JSON, or anything that can be polled | Raw records | `data/sources.py` |
| **Adapter** | One raw record | One record: segments and labels | `data/adapters.py` |
| **Filter** | One record | A reason to drop it, or nothing | `data/adapters.py`. `Corpus` puts the first three together |
| **Annotator** | One record and one or more tasks | Examples | `data/tasks.py`, with steps that make labels from the text in `data/prepare.py` |
| **Chain** | A dataset and an annotator | Examples | `data/chains.py`. Every named task in the settings is one |
| **Sampler** | Chains and their weights | A mixed stream | `data/samplers.py`: uniform, by size with an exponent, given weights, adaptive |

Before, this list had a Provider between Example and Sampler, without saying what it does. The chain stands in that place.

**Settled (from Valentin's document)**
- The chain is what gets scheduled. Tasks group chains for reporting.
- The sampler doesn't care whether a weight is given, inferred or adaptive.
- Seeds come from outside the source.
- Live feeds are valid sources, even though they can't be repeated. The protocol allows them, and none is built.

**Where the library differs from the document**

| In the document | In the library | Why |
|---|---|---|
| Split by a hash of the first segment | Percentages, with texts that belong together in one split | Settled on 26 December. The hash can put a sentence in two splits (its question 30) |
| Loss divided per example, margin of 0.05 | No division, and only a tiny epsilon | Valentin, 26 and 27 December |
| A place in the input as an answer | Not built | Which vectors the places would have is not worked out |
| Samplers per chain can mix kinds of weights | One kind for all chains | No experiment needs the mix |
| A recorder makes a live feed repeatable | Not built | There is no live feed |

**What the library answers of the document's questions**
- Texts that belong together share a split, also when they are a hypothesis or a translation (30): `specs/data/splits.md`.
- Data starts again every round, in a new order, and self-supervised tasks make new examples (31).
- Adaptive weights, with a minimum share (32): `specs/data/samplers.md`.
- A record knows its source and position (33). An example doesn't.
- Batches with different lengths, numbers of segments and numbers of targets (35): `specs/model/caspr.md`. An input with several targets is read once.
- How a new text is asked for (23 to 26) has a proposal that is built: three places after the end, whose answer is the end too, and a segment number of its own that only the reader sees. All characters are those in the labels of the training data. Still open, see `specs/model/producer.md`.

**Open**
- **Which tasks are asked together (29).** An annotator can ask several, and the settings give every task its own. `specs/data/tasks.md`.
- **Minimum share.** Per chain or per task? With one chain per language, a floor per chain gives a task with many languages more.

**Keep**
- An annotator yields zero, one or many examples.
- One pair annotator, configured by relation, for translation, synonym, same kind, is a and NLI. It should not become five annotators. The word pairs have their own code (`data/word_pairs.py`), because their unit is a concept.

## 4. Model code

- Use one embedder for inputs, tasks and targets. No separate label encoder.
- Keep labels out of the task token.
- Let the annotator hide any feature that gives away the answer.
- Make sure tagging uses the projected vector.
- One symbol table with qualified names. Separate key and value tables would learn a concept twice.
- Return loss per example as well as the mean.

## 5. Training loop

**Mixing tasks (Settled).** Adaptive by default, as in the research doc, 3.7. Another class gives uniform sampling, which the other documents also call equal. Experiment B needs a third one, by size. The design is in 8.3.

**Plain PyTorch and MLflow (Settled, 25 December 2026).** A loop of our own runs the training, MLflow records the runs. Both stay in one folder each (8.1). Lightning was settled first and used until the evening of the same day. Valentin prefers plain PyTorch as long as it takes little extra code, and the file became shorter: 250 lines instead of 281. What he wanted from Lightning comes from:

| Wanted | Where it is |
|---|---|
| Logging | MLflow, in `tracking/` |
| Same seed, same weights | A seed per round, in `training/fit.py` |
| Stop and continue | A checkpoint after every round, with the state of the sampler, in `training/fit.py` |
| Data linked to a run from the start | `data/manifest.toml` with checksums, and the data report that is recorded when a run starts |

**When training ends (Settled, 25 December 2026).** The only real end is that no training example gives any loss. Everything else is early stopping: on time, on the number of training examples, or on something else. The design is in 8.4.

**Reported weights (Settled, 25 December 2026).** Always those at the end of training, never the best ones along the way. If a task is expected to peak early and then get worse, that calls for a stopping rule about that task, chosen before the run.

**Parked:** introducing, pausing and resuming tasks by rule, per-example loss logs, embedding movement callback, multi-GPU. No core experiment needs them.

## 6. Decide at repo start

**Settled, 25 December 2026**
- **Training and tracking:** plain PyTorch and MLflow (section 5).
- **Python 3.15.** MLflow 3.19.0 and PyTorch 2.16.0 ran on 3.15.3 in our small test. On the beta 3.15.0b4 MLflow failed, so use a final version.
- **An experiment is a TOML file,** read into frozen dataclasses. **Files can be shared (Valentin, 26 December 2026):** every part of a run has a folder with files, and an experiment names one of each (8.13). Pydantic checks the settings. It was already installed, because MLflow needs it. Hydra was the alternative. It would have replaced parts that already work, and its stable version doesn't list our version of Python.

- **Tests cover everything,** not only `src/caspr`. Design checks become tests as well (8.7).

Keep CI to lint, types and tests. The import rules and the thesis links of 8.6 run as tests.

## 7. What we take from the old code (Settled, 25 December 2026)

The old code is on the `legacy` branch. Its structure went in the right direction, but its model code implements an earlier design, so that is not reused.

| What | When | What changes |
|---|---|---|
| `LICENSE` | Done | Nothing. It covers everything in the repository, also the paper text |
| Automatic checks | Citation check: done. Lint, types and tests: done | One Linux job |
| Ruff, ty, pytest, `pyproject.toml` | Done | Trimmed. `design_checks/` and `slides/` are excluded. ty replaced mypy on 29 December 2026 (Valentin) |
| Git hooks and commands | Done | prek runs the hooks. All commands for working on the code are in the `justfile`, and hooks and CI call them (Valentin, 29 December 2026) |
| Property tests for tokens (`tests/strategies/token.py`, `tests/unit/token.py`) | Stage 1 | Add weight, start and end. The role becomes a token |
| Import rules (`.importlinter`, only in the history of `legacy`, commit 7d5c7a2) | Done | Rewritten to enforce "no torch in core" |
| `Sampler` | When several tasks are trained together | Minimum share per task, and a state that can be saved |
| Ideas for signal tasks (`docs/tasks.md`, only in the history of `legacy`, commit 2f8acbe) | When choosing signal tasks | Nothing chosen yet |

Not carried over: the documentation site, which showed working notes. Valentin asked for a tutorial of the library on 25 December 2026, and that is separate from the notes: section 8.8.

## 8. Design of the codebase (proposal, 25 December 2026, Settled where marked)

What a built part promises is in its spec, if it has one (8.6). This section has the decisions behind the parts, and what is not built yet.

### 8.1 Layout

```
src/caspr/
  core/          tokens, features, inputs, requests, vocabulary, writing tokens out. Standard library only
  data/          sources, datasets, splits, features, word pairs, samplers. No torch
  model/         merge, connector, encoder, reader (the cross-attention), projector, comparison with candidates
  objective/     ranking hinge
  evaluation/    metrics, and the reference scores such as word overlap
  training/      the training loop, checkpoints and the rules that end a run
  tracking/      the only place that imports MLflow
  experiments/   settings, build.py, train.py, run.py, table.py
experiments/     one TOML file per experiment
  features/ model/ tasks/ training/    the four parts of a run, one file per version
data/            manifest.toml is committed, the data itself is not
tests/           same folders as src/caspr, and usage/ for the examples in tutorial/
```

- **Imports point one way:** `core` knows nothing of the rest. `data` and `model` know only `core`, and not each other. Only `experiments/` knows them all, and only its `build.py` turns names from a settings file into classes. `tests/test_import_rules.py` checks the imports.
- So the training loop or MLflow can be replaced without touching the model or the data.

### 8.2 Protocols and injection

**Settled, 25 December 2026:**
- **Every main part has a clear Protocol,** even if there is only one implementation.
- **A variant is a class, not a flag.** A component receives its parts in the constructor and only knows their Protocol. It never asks which variant it has.
- **Not everything is configurable.** A second class is written when an experiment compares it.

**Not built yet:**

| Protocol | Still to come | Needed for |
|---|---|---|
| `InputBuilder` | With a separator, and with separator and segments together | A |
| `Merge` | R-GCN (issue 26) | A |
| `Sampler` | One that repeats a recorded plan (`specs/data/replay.md`) | B |

Four things are not classes:
- **Plain values:** tasks, languages, amount of data, seed, number of levels, share of old data.
- **The steps of experiment C:** declare, average, tokens only, all, from scratch. They differ in which model a run starts from and what is frozen, so they are versions in one settings file (`specs/training/adapt.md`).
- **Data:** hints (D) and placeholders (E) are other tokens in the input or the task, so the code stays the same.
- **Settled parts of the design,** such as start and end positions or half key and half value. The alternatives stay in `design_checks/`.

### 8.3 The sampler

Specs: `specs/data/samplers.md` and `specs/data/mix.md`.

```toml
[tasks.sampler]
kind = "adaptive"      # or "uniform", "by size", "everything", and later "replay"
steps = 50             # between two looks, which is one round. The values of the design check (8.19), not tuned on real data
minimum_share = 0.33   # of an equal share. Also the fixed share of a small task
watched = 64           # examples per task that are kept apart
watch_from = 640       # tasks with fewer training examples are not watched
```

- **Every task keeps a minimum share (Settled),** so that it isn't forgotten.
- **A task with little data gets a fixed share, equal to that minimum (Settled).** It is not watched. Both numbers are a starting point and can be adjusted. What matters is that there is a floor. The 640 comes from watching 64 examples, which is a tenth of it.
- **Watched examples come out of the task's own amount.** A task with 1,000 examples trains on 936 and watches 64, so "1,000 examples" is the whole truth. The other samplers leave out the same 64 (proposal), so that all of them train on the same examples.
- **The sampler picks tasks, not examples.** The tenth NLI example is the same one in every run with that seed, whatever the sampler does.
- **Everything happens between rounds,** and every round has its own seeds, made from the seed of the run and the number of the round. That is what makes a run that was continued equal to one that wasn't.

**Not built yet: repeating a plan with some tasks skipped** (experiments doc, B)
- Every plan has to be recorded with its run.
- **Skipping leaves gaps.** A step without examples still counts as a step, because the learning rate follows the step of the plan.
- **Skipping makes batches smaller.** Divide the summed loss by the planned size of the batch, not by what is left. Otherwise an example counts more when other tasks are skipped.
- Tried on made-up data with throwaway scripts: a plan recorded with the adaptive sampler and repeated with tasks skipped gave the other tasks the same examples at the same steps.

Nothing here was tested on a graphics card.

### 8.4 Runs that can be tracked and repeated

Specs: `specs/experiments/` and `specs/training/`. An experiment is a file that names its parts and what it sweeps, and every combination becomes one run. `experiments/sick.toml` is a working example.

- **A run can stop and continue without changing its result (Settled).** It continues from the last finished round, so at most one round is done again.
- **A run stops for a reason, and the reason is recorded.** Several rules can be active, and the first one that applies stops the run.
- **At zero loss, the run has to be stopped actively.** The gradient is zero, but weight decay and the momentum of the optimizer would still move the weights.
- **Always set a second rule.** Zero loss may never come, for example if two equal texts have different labels. In the training part of SICK this does not occur (4,439 pairs, English and Dutch, checked). Whether a small model gets there is unknown.
- **A rule about one task** is one more class, written when an experiment needs it. If it looks at held-out examples, those count as data of that task.
- **No silent defaults** for anything an experiment varies.
- **A run with uncommitted changes is a trial** and never gets into a table of the thesis.
- **Tables and figures of Section 5 are made from the recorded runs** by a script, never typed over. Runs of different versions of the code or the data are never in one table.
- **What "reproducible" means here:** the same result on the same machine with the same versions. On another machine, a result within the spread between seeds. The thesis should say it that way.

**Not built yet**
- The tasks of an experiment beyond the word pairs.
- Recording the plan of the sampler, and with it files that belong to a run.
- **Repeating a run up to a given step.** Hours differ per machine and per day, so a run that stopped on time has to be repeated up to its last step.

### 8.5 Data

Specs: `specs/data/`.

- **`data/manifest.toml`** lists every source: address, version, SHA-256, licence, and the source to cite. A file with another checksum stops the run.
- **Raw files are never changed,** and each later step is a pure function.
- **Nothing disappears silently.** What is left out has a reason, and every run records how many examples came in, were dropped and are left.
- **Every example can be traced** to its source and line. All translations of one sentence are in the same split.

**Not built yet**
- **A general cache,** under a hash of input, settings and code version. Only what is read from ConceptNet is kept so far.

### 8.6 From code to thesis and back

Parts that the thesis describes, or that hold a real choice, have a spec. It names its section of the thesis and the experiments that need it. Every promise has a number, and its tests name that number. The rules, and what `specs/check_specs.py` checks, are in `specs/README.md`. The description of an experiment names its research question.

### 8.7 Tests

- **100% of lines and branches, of everything (Settled):** `src/caspr`, `design_checks/`, and the scripts in `paper/` and `slides/`. An exception needs a reason next to it. Coverage shows what ran, not what was checked, so it is the lower limit and not the goal. **So far only `src/caspr` is measured.**
- **Every test says in one sentence which promise it checks.**
- Next to worked examples and plain cases: properties with Hypothesis, one set of tests per Protocol for all its implementations, learning ten examples by heart, and the same weights after stopping and continuing.
- All of these run on a processor, with tiny models and without downloads. Tests on the real files run separately, because they need downloads.

**Design checks as tests (replaced on 26 December 2026 by 8.12, comparisons as experiments).** The first idea was that a check passes if the design idea holds:

```python
@pytest.mark.design_check
def test_groups_beat_a_plain_sum_on_new_labels() -> None:
    """Features in groups reach new labels better than one big sum. Thesis: 3.2.2, results: 8.7."""
    scores = compare(merges=[GatedMerge, PlainSum], seeds=range(5))
    assert scores["GatedMerge"].mean > scores["PlainSum"].mean + MARGIN
```

- **It tests the real model code,** no longer a copy. If a later change breaks an assumption of the design, a test fails.
- **The margin is written down before running,** and is larger than the spread between seeds. A failing check is a finding. Don't adjust the margin until it passes.
- **Some checks found no difference, or a small advantage for the other option,** such as R-GCN in design check 8.15. Their test says what the decision rests on, such as "not clearly worse", and not that ours wins.
- **They run apart from the fast tests,** because each takes minutes: when the code they use changes, and before results go into the thesis. For coverage, each also runs in a tiny version of a few steps, without judging the result.
- **To settle:** section 7 excludes `design_checks/` and `slides/` from the lint and type rules. Proposal: leave both out. What is worth keeping moves into the library, where the rules hold.

### 8.8 The tutorial

**Asked by Valentin, 25 December 2026:** the library should be easy to explain, with a tutorial that shows code from the tests. It is in `tutorial/`, from creating a token to running an experiment.

- **Every example is a test** in `tests/usage/`. The pages hold copies of marked parts of those files, so that they can be read on GitHub (Valentin, 25 December 2026: no separate HTML file). `python tests/test_tutorial.py` writes the copies, and as a test it fails if a copy is out of date, a page has code of its own, a marked part is not shown, or a command is not explained.
- **It is built with Zensical** (`zensical.toml`) into `out/tutorial`, and the build is part of the automatic checks. It is not published anywhere. Working notes stay in `docs/`, outside of it.
- **A change to the interface changes the tutorial** in the same pull request.

**Steps that were awkward to explain, with proposals.** Valentin answered on 25 December 2026.

| Was awkward | State |
|---|---|
| A trained model couldn't be saved for later use | Asked by Valentin and built: `specs/experiments/saved.md`. Every finished run keeps its model |
| To see the vector of a token, it had to become a candidate of a made-up request | Asked by Valentin and built: `TokenEmbedder`, `specs/model/embedder.md` |
| A model trained with features gives other distances if a new request has none, and nothing says so | Open. Whatever is chosen, features stay optional and a prediction always comes out (Valentin) |
| Tokens and features took long lines of code, which Valentin found ugly | Built as Valentin chose: `Token(language="dutch")` or `Token("language:dutch")`, one method per common role such as `.similar_to(language="german", weight=0.8)`, a dictionary as the general form, and `Key("language")` to fill in the key once. `specs/core/tokens.md` |
| `levels` was given to `Declare` and to `GatedMerge`, and nothing checked that they agree | Built, after Valentin's answer that embedding is recursive: the merge follows whatever a token holds, and only `Declare` limits it, with a maximum depth, see 8.10 |

Since 26 December there is one merge for tokens with and without features, so no model refuses a token anymore.

### 8.9 New symbols: an unknown value that is learned (Settled, 25 December 2026)

Valentin: "There should always be a special "unknown" embedding. If during training, a new value, like Spanish, occurs, it should be assigned the unknown embedding, which will then learn from the signal of that training example. At the same time, a new entry in the language embedding table should be made for spanish, with the value of the unknown value as the starting value. Next time Spanish occurs, it has a value, and it works as usual. The whole point is that an unknown value may mean something specific and shouldn't be fully random."

Also: "there is no replacing known values with unknown. This isn't a dropout situation", and "during training, we should allocate slots to values as we encounter them". And: "there should be a way to differentiate different unknown values. We might not know what Spanish and Portuguese are yet, but we know they are different."

**Built.** The vector of an unknown value is `row of "unknown language" + part of its own`. The part of its own is made from the name, so it is always the same and never has to be stored or learned. With a table that knows French, Dutch and German:

| Step | Spanish uses | What learns |
|---|---|---|
| First training example with Spanish | "unknown language" + its own part | that vector |
| Right after that step | its own row, which starts with exactly that vector | |
| Next example with Spanish | its own row | its own row |

**"Unknown language" is the average of the known languages** (chosen by Valentin from three options, 25 December 2026). It is set again after every step, also when Spanish has joined. So it follows everything that is learned about languages. The reason: with only first examples to learn from, it changed by about 1% of its length in the runs below, and rows of known values by 4 to 9%. A value is new only once, and most are new in the first steps, where the learning rate is near zero. Whether the average improves predictions for something new was not measured.

Every experiment starts with an empty table, so all values get their row in this way. Features count all along: Frisian declared as similar to Dutch is nearer to Dutch than a language without features. Checkpoints and saved models keep the added rows.

**Filled in by Claude, and easy to change:**
- **All symbols are in one table,** and every key has its own unknown row in it. A key keeps the same embedding as its concept (IDENTITY-3).
- **A new key is an unknown concept.** Its values are looked up there too, until the key is added.
- **Values that are known in a feature file but don't occur in training get no row.** Before, they had a random row that never learned anything.
- **The part of its own is as large as a random row** (`APART` in `src/caspr/model/identity.py`). Checked on the ten made-up pairs, with and without features, 4 seeds each, at most 900 steps. A small check, not a design check:

| Start | Runs that learned all ten | Steps they took |
|---|---|---|
| Own part 0.03 | 3 of 8 | 438 to 672 |
| Own part 0.1 | 5 of 8 | 237 to 669 |
| Own part 0.3 | 7 of 8 | 198 to 501 |
| Own part 1 | 8 of 8 | 132 to 273 |
| **Own part 1, and "unknown" is the average, as built** | 8 of 8 | 132 to 285 |
| Every value its own random row before training, as it was | 8 of 8 | 90 to 144 |

### 8.10 Recursive embedding, and what ends a loop (Settled, 25 December 2026)

Valentin, 25 December 2026: tokens are recursive, so embedding them with their features should be recursive too, with a fallback against infinite loops.

**Built:** a feature is embedded in the same way as the token itself (MERGE-10). The recursion ends at a token without features, which is its plain identity, as in the worked example of the paper. The vectors are those of the paper: the levels pass on plain averages, and the tanh comes once, at the end. A token holds its features, so it can't contain itself. Only what is known can run in circles, such as Dutch that is similar to German and the other way around. The fallback is therefore in `Declare`, where features are looked up: a **maximum depth** (`levels`).

**Valentin chose the maximum depth** from three options, 25 December 2026. The count is the number of features that one language pulls in, if 10 languages are all similar to each other.

| Option | Features | Consequence |
|---|---|---|
| **Maximum depth of two, chosen** | 90 | A loop is followed once and then cut off: Dutch, German, Dutch |
| Stop at a token that was already passed on the way | 986,409 | Every fact counts, but the number explodes, and "leave out levels" is no longer an ablation of experiment A |
| Both | 81 | No token comes back to itself, and the size stays limited. The vectors differ slightly from those in the design check (8.9 of `docs/design-checks.md`) |

### 8.11 A merge that keeps the scale (26 December 2026)

**Settled by Valentin:** the merge of 3.1 in `docs/research.md`. **Built with it, as consequences that he has not decided on separately:**

- **The table of embeddings starts evenly spread.** Its numbers are drawn so that they lie evenly between -1 and 1 after the tanh (IDENTITY-2). Before, an identity had a length of about 1.
- **The token has gates from the same equation.** It counts as one more source, with a learned vector where a group has its role (MERGE-15). No second set of weights.
- **Vectors are no longer multiplied before the encoder and the reader.** That was there because a vector of length 1 has very small numbers. They now have a normal size.
- **Distances are divided by the square root of the size** (MODEL-5). Two random vectors are about 0.8 apart, at any size. Before, that was 1.4.
- **The projection has no limit.** See the table. Later that day it did get one, see 8.13.

Ten made-up pairs with their features, a margin of 0.2, two levels, a table that starts empty, at most 900 steps, eight seeds. "Learned" means that no pair gives any loss:

| Projection | Learned, with a step size of 0.001 | With 0.003 |
|---|---|---|
| Earlier merge, everything at length 1 | 8 of 8 (183 to 372 steps) | 6 of 8 |
| New merge, tanh on the projection | 6 of 8 | 1 of 4 |
| New merge, projection at a fixed length | 8 of 8 (219 to 678 steps) | 3 of 8 |
| **New merge, projection without a limit, as built** | 8 of 8 (192 to 675 steps) | 5 of 8 |

So the new merge learns the ten pairs, but not faster. With the larger step size all versions become unreliable. This says nothing about language or about new labels.

### 8.12 Design decisions as experiments (26 December 2026)

**Settled by Valentin:** design checks become part of the library instead of one-time scripts. Every part can be swapped for another version, so that a design decision is an explicit experiment. Made-up data is not always the best way to find out whether something works.

**What there is already.** Every part has a protocol, and `[sweep]` in a settings file gives one run for every combination of its lists. So a comparison needs no new machinery, only more versions to choose from. It looks like this:

```toml
name = "merge"
description = "RQ1: which merge learns best from few pairs? Short."
features = "default"
model = "small"
tasks = "sick"
training = "until_learned"

[sweep]
features.merge = [{ kind = "gated" }, { kind = "added" }, { kind = "r-gcn" }]
seed = [0, 1, 2, 3, 4]
```

The first one was `experiments/projection.toml`, on SICK without features, with three seeds. The margin is not compared: there shouldn't be any (Valentin, 26 December).

**What it takes (proposal):**

- **Every version is a named class next to the others,** with a setting that chooses it. All versions of a part pass the same tests for what the part promises.
- **Real data decides which version works better.** The result is a table from recorded runs, and the rule for the decision is written in the settings file before running.
- **Made-up data only for what can be known exactly.** That a token which its features explain keeps its vector is a promise in a spec, with a test.
- **A script in `design_checks/` is deleted** once its comparison is a settings file or its claim is a test. The results stay in `docs/design-checks.md`, because the paper refers to them. Until a comparison has run on real data, the paper says that the evidence is made-up data.

**Built on 28 December (issue 27).** Four comparisons are settings files, each with a proposed rule for the decision in its description. None of them has run: they need the laptop.

| Decision | Versions | File | Scripts it replaces |
|---|---|---|---|
| Merge | Gated average, the same without groups, added and scaled to length 1. R-GCN comes with issue 26 | `experiments/merge.toml` | `fusion`, `feature_count`, and with R-GCN also `groups` and `scale` |
| Levels of features | 1, 2 | `experiments/levels.toml` | `depth` |
| How a task is placed | Token with a position, mixed with what the encoder made of its place | `experiments/task_place.toml` | `query` |
| Tokens on words | None, bare, with a certain meaning, with shuffled meanings | `experiments/words.toml` | `spans` |
| Range of the projection | No limit, tanh | `experiments/projection.toml` | |
| Mixing tasks | Adaptive, uniform, by size | `tasks.sampler`, compared in experiment B | `sampling` |

**The other scripts (proposal, nothing is deleted yet):**

| Script | What it is about | Proposal |
|---|---|---|
| `identity` | Half key and half value, or added | No second version. The check found no difference (8.8), and a polarity needs the value half |
| `positions` | A start and an end tell overlapping spans apart | Delete. POSITIONS-1 and 2 are the exact part |
| `roles` | Whether a role rotates a feature | Delete. Roles only reach the gates now, and MERGE-8 tests that |
| `amount` | Whether features matter less with more data | Delete after experiment A, which asks this on real data |
| `negation`, `spectrum`, `combine` | Minus signs, a scale, and two expectations at once | Keep until experiment D has its protocol (issues 32 and 33) |
| `dropout` | Leaving out features during training | Keep. It is future work, and the script is its only evidence |
| `placeholders` | How long a placeholder should be | Keep. The lengths are settled and built, and the script is the evidence in Appendix A.5 |
| `templates` | Whether templates carry over to real words | Keep. It is the run of showcase S8 |
| `generate` | The three ways to produce characters, with a model of its own | Delete. `produce` does the same with the library (8.21), and the choice is made on real data |
| `produce` | The three ways, with the library | Keep until issue 37 compares them on real data |
| `kinds_of_tasks`, `segments` | Many tasks, and telling segments apart | Keep. They use the library already |

**Open: which real data is quick enough.** SICK without a graphics card takes about 1.6 minutes per round for one run. In 8 rounds, no version got clearly past always giving the same answer, before or after the changes of 26 December. So a comparison on SICK needs the laptop. Word pairs from Wordnet are much shorter texts, and could serve for a first look.


### 8.13 The configuration of a run (26 December 2026)

Spec: `specs/experiments/configuration.md`. Built on 26 December, and the warm start at the end on 28 December.

**Settled by Valentin:**

- **A run has four parts:** the model (its architecture), the features (as data), the tasks with the way they are sampled, and the training (how long, when it stops, logging, checkpoints and metrics).
- **Features and model can start from a checkpoint.** A new one is the default. With a checkpoint, the other settings of that part are not needed.
- **Any part can be frozen,** such as the encoder or the reader.
- **Features have their own size.** A dense layer always connects them with the model, as a connector. Targets are compared at the size of the features, so that embeddings can be compared without the model. See the research doc, 3.3.
- **Features say how many levels are followed.** Later they may also set a limit on new values. No experiment needs one yet, and predictions are open to any value either way.
- **Subtables for the details,** such as `[model.encoder]`, and one for every file with features.
- **Override changes a value,** and `[sweep]` makes several runs.
- **The task says which metric to use,** and the training how often to measure.
- **The projection is limited by a tanh,** so that it can be turned back into an embedding.
- **MLflow stays (proposal of Claude).** It runs locally, exports charts as PNG or SVG and runs as CSV. Weights & Biases needs its web application to look at runs, as far as its documentation says. Trackio is lighter and local too, but still in beta. The tracker is a protocol, so another one is one class. Figures of the thesis are made from the recorded runs by our own script.

One file with everything in it:

```toml
seed = 0

[features]
size = 64
levels = 2

[features.merge]
kind = "gated"

[features.files.characters]    # comes with CASPr, so it needs no path

[features.files.languages]
shuffled = true           # the control of experiment A, for this file only

[features.files.mine]
path = "my_features.toml"

[model]
size = 128
dropout = 0.2
projection = "tanh"       # or "no limit", to compare
segments = "numbered"     # or "related" or "running on", to compare

[model.encoder]
kind = "transformer"
layers = 4
heads = 4

[model.reader]
kind = "attention"
layers = 2
heads = 4

[tasks.sampler]
kind = "adaptive"
steps = 50
watched = 64
watch_from = 640
minimum_share = 0.33

[tasks.named.entailment]
kind = "label"
data = "sentences"
concept = "entailment"
space = "relation"        # answers are relation:neutral, and so on
metric = "accuracy"
train_records = "all"     # or a number, and the same for dev_records and test_records

[tasks.data.sentences]
source = "sick"
language = "en"
split = { train = 60, dev = 20, test = 20, seed = 0 }  # percent

[training]
rounds = 100
batch_size = 32
learning_rate = 1e-3
weight_decay = 0.05
epsilon = 0.001           # two distances that differ by less are not told apart

[training.stop.learned]
kind = "nothing left to learn"

[training.metrics]
every = 5                 # rounds

[training.checkpoints]
every = 1

[training.logging]
kind = "mlflow"
file = "runs/runs.db"
```

An experiment names a file per part, and says what differs:

```toml
name = "projection"
description = "Does it hurt to keep projections in the range of the candidates?"
features = "none"         # experiments/features/none.toml
model = "small"
tasks = "sick"
training = "until_learned"

[override]
model.dropout = 0.1

[sweep]
model.projection = ["tanh", "no limit"]
seed = [0, 1, 2]
```

A new model on features that were learned earlier, where only new values learn:

```toml
[features]
checkpoint = "runs/models/3f2a.pt"
frozen = "known"          # or "all", or "no"
```

A trained model, of which two parts stay as they are. It only fits the features from the same checkpoint:

```toml
[features]
checkpoint = "runs/models/3f2a.pt"

[model]
checkpoint = "runs/models/3f2a.pt"
frozen = ["encoder", "reader"]
```

**What follows from it:**

- **The merge belongs to the features,** because its gates are learned together with the embeddings.
- **There is one merge.** Without files there are no features, and it then gives the plain identity (MERGE-3).
- **A list in double brackets has no names,** so files with features and rules to stop are tables with a name. An override can then point at one of them.
- **A model from a checkpoint only fits its own features,** because the dense layers were learned for that space.
- **Logging, metrics and checkpoints don't count** for whether a run was already done. The content of your own files with features and of a checkpoint does.
- **What is frozen is one list,** because a model from a checkpoint has no tables such as `[model.encoder]`. A new part can't be frozen.

**Added later that day by Valentin:**

- **An experiment has a name and a description.** The research question and the depth are no settings anymore, and the description can mention them.
- **Every run has an ID,** a UUID of version 7, so that runs sort by time. Next to it, a fingerprint of settings, code and data says whether a run was already done.
- **Every record is in training, development or test, by percentages.** Random, or stratified by a label. After that, each task can limit them to a number of records, and asking for more than there are is an error. So the amount of training data can change while the test stays the same. See `specs/data/splits.md` and 8.14.

**A warm start for a new value (idea of Valentin, belongs to experiment C, step 2).** Pass German texts through the model, average the projections, and start the embedding of `language:german` from there. Built as `new_answers = "averaged"`, see `specs/training/adapt.md`. Two things to solve:

- A target is what comes out of the merge and the tanh. To get the embedding itself, both have to be undone. That only works for numbers between -1 and 1, so the projection is limited. **Solved exactly for half of the vector:** the merge is a weighted average, so each number of the target is a straight line in the same number of the embedding. The other half says which key it is, such as language, and is shared with all other languages. So it stays, and only the half of the value is placed. Projections beyond 0.998 are cut off there.
- Without a margin, a projection only has to be nearest to the right target, not close to it. So the average may be some way off. On ten made-up pairs, with a tanh and eight seeds each, a projection ended up at 1.3 from its own target without a margin, and at 0.3 with a margin of 0.2, while targets were 0.5 apart. A margin is not an option (Valentin, 26 December), so a warm start has to work without one. **Open:** whether the average is a good enough start. Experiment C has to show it.

The tanh itself did no harm there: without a margin, 8 of 8 runs learned the ten pairs with it (153 to 336 steps) and 8 of 8 without it (153 to 288). The runs that got stuck in 8.11 had a margin of 0.2, and one of eight did so again.

### 8.14 Data and tasks in general (26 and 27 December 2026)

Specs: `specs/data/records.md`, `tasks.md`, `prepare.md` and `pipeline.md`.

**Settled by Valentin:**

- **SICK is a task like any other.** The design has to work for all tasks, supervised and self-supervised.
- **Every task yields the same type of example,** which goes into CASPr in the same way.
- **The split is made on the data.** A record is for training, development or test, whatever tasks use it.
- **Self-supervised tasks:** hidden characters, shuffled or reversed characters and words, missing spaces, random texts, typos and dropped words. One about two halves of a text was removed, because it often has no right answer (Valentin, 26 December).

**How it works, from source to model:**

| Step | Type | Example |
|---|---|---|
| A corpus gives records | `Record`: segments of text, and labels, also none | "wake me at nine", intent: set_alarm |
| Records get a split | `Dataset` | training |
| An annotator asks tasks about them | `Annotator`, `Task` | was a typo made? |
| CASPr gets examples | `Example`: input, and per target a task token, candidates and what is right | "wkae me at nine", `task:typo`, yes or no, yes |
| The loss gets comparisons | `compare` | nearer to `answer:yes` than to `answer:no` |

**Adding something**
- **A dataset:** one adapter, and one line in `CORPORA` in `experiments/train.py`.
- **A supervised task:** a few lines in a settings file.
- **A change to a text:** one function and one name.

The model, the loss and training stay as they are.

```toml
[data.requests]
source = "massive"              # built: specs/data/massive.md
language = "en"
split = { train = 60, dev = 20, test = 20, seed = 0 }

[named.intent]                  # supervised: one label per text
kind = "label"
data = "requests"
concept = "intent"
metric = "accuracy"
train_records = 100             # other ones for every seed

[named.typo]                    # self-supervised: uses all training texts
kind = "changed or not"
data = "requests"
change = "typo"
metric = "accuracy"

[named.hidden_character]
kind = "hidden character"
data = "requests"
share = 0.15
metric = "accuracy"
```

**Checked on made-up data:** one model learned thirteen tasks together, the removed one included (design check 8.22), and the library can produce text (8.21).

**A text is one example (28 December).** Every character is a target of its own, and says which others it sees. So a text is read once, in training and in use, and what is written never enters the encoder. Before, every character was an example in which the text was read again, with the written part as an extra segment. That went against the settled choice that a generated text is a prediction and not an extra segment. How: `specs/model/producer.md`.

**Not built yet**
- **More sources.** Every dataset that Section 4 names can be read, see `docs/by-heart.md`.
- **A place in the text as an answer.** Questions about a paragraph are asked of every word instead (`specs/data/reading.md`).
- **Candidates that differ per record,** such as only the meanings that this word can have (`specs/data/meanings.md`).

**New examples in every round (Settled, 26 December).** A sentence gives many self-supervised examples: another typo, other hidden characters. So every round makes new ones.

- **Seeded:** the examples follow from the seed of the run, the name of the task and the number of the round. The same settings give the same examples, also when a run is broken off and goes on.
- **Development and test are made once,** from the seed of the split, and are the same for every run.
- **An example is only made when a batch needs it.**
- **"Nothing left to learn" never applies** in a run with such a task, because the next round has other examples. Another rule or the last round ends it.
- **The examples that the adaptive sampler watches stay the same,** because it looks at which answers change.

Whether new examples score better than the same ones in every round has not been measured. `design_checks/kinds_of_tasks.py` can compare them.

**Open:** see both specs. The largest one: the same text in two sources.
