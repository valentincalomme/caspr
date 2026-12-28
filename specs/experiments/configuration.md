---
id: CONFIG
built: yes
code: src/caspr/experiments/settings.py
thesis: none
needed for: all
---
# Configuration of a run

## Purpose
Describes a whole training run as four parts that can be saved, exchanged and compared: the features, the model, the tasks and the training. It also reads experiments from files. The reasons and a complete example are in `docs/implementation.md`, 8.13.

## Promises

**The parts**
- **CONFIG-1** A run is its features, its model, its tasks, its training and a seed. Every setting belongs to exactly one of them.
- **CONFIG-2** Every part can be written to TOML and read back, and is then equal to what it was.
- **CONFIG-3** A missing, unknown or wrong setting is an error that names its place. Only what marks an exception may be left out: `longest`, `frozen`, `new_answers`, `words`, for a file with features `path` and `shuffled`, for a split `stratified_by`, and for a task the numbers of records, `known`, `hidden_keys`, `segments`, `references`, `redact` and what is explained at `Task` in `src/caspr/data/tasks.py`.
- **CONFIG-4** What describes a part has no torch in it. One place turns it into the part itself.

**Files, overrides and sweeps**
- **CONFIG-5** An experiment names a file for each part, or gives the part itself.
- **CONFIG-6** `[override]` changes single settings of those files, and can add what was left out, such as another task. A setting that doesn't exist is an error.
- **CONFIG-7** `[sweep]` gives one run for every combination of its lists, always in the same order. A list can hold single settings or names of files.
- **CONFIG-8** What is swept can't be given in the same file as well, also not in `[override]`.
- **CONFIG-26** `[versions.<name>]` holds settings that change together. Every version is combined with everything in `[sweep]`. As with a sweep, what differs per version can't be given anywhere else in the same file.
- **CONFIG-19** Data and tasks are described apart. A task names the data that it is about, and several tasks can name the same. Data that no task names is not read.
- **CONFIG-18** An experiment has a name and a description. The description says what it is for, and is recorded with every run.
- **CONFIG-20** Data can have a `longest` text. A record with a longer one is dropped before the split is made, so another limit gives other splits.
- **CONFIG-21** The language of data can be `"all"`. Then every language that the source has is read as one dataset, as in PIPELINE-9.
- **CONFIG-27** A task with 0 records for training is only tested. A run in which every task is, has 0 rounds.
- **CONFIG-22** A task that writes a text can `combine` groups of properties, such as tenses with persons. It asks for one text per combination, and only for those that a record has.

**Versions of a part**
- **CONFIG-29** A task that writes a text says with `producer` in which of the three ways that is done.
- **CONFIG-30** A task about a label can `redact` its training texts: which words, by their label, what takes their place, and which `share` of them (`specs/data/placeholders.md`).
- **CONFIG-25** `kind` chooses the version of the merge and of the reader. A model with any of them can be trained, saved and loaded.

**Features**
- **CONFIG-9** Features have their own size. The model has another one, and neither depends on the other.
- **CONFIG-10** Every file with features has a name of its own, and settings of its own.
- **CONFIG-23** `words` says what is declared on the words of a text: `"no"` spans at all, `"bare"` ones, those with a `"certain"` meaning, or the same with meanings that were `"shuffled"`. Every seed shuffles in another way. Without it, there are none. What WORDS-8 counts is recorded with every task.
- **CONFIG-24** `hidden_keys` of a task names the keys of features that would give its answer away (FEATURES-21).
- **CONFIG-11** Dropped. A limit on new values comes when an experiment needs it (Valentin, 26 December).

**Starting from something trained**
- **CONFIG-12** Features and model can each start from a checkpoint. What it fixes, such as sizes, can't be given as well. Files with features and the number of levels can, because they are data. Without them, those of the checkpoint are used.
- **CONFIG-13** Features from a checkpoint can be used with a new model of any size.
- **CONFIG-14** A model from a checkpoint only fits the features from the same checkpoint. Others are an error.
- **CONFIG-15** A part from a checkpoint can be frozen, and then has the same weights after training as before. That holds for the features, the connector, the encoder, the reader and the projector.
- **CONFIG-16** Features can be frozen apart from new values: what was known stays the same, and what is new learns. Only what is unknown under a key still moves, because it is the average of all known values.
- **CONFIG-28** With `new_answers = "averaged"`, an answer that the checkpoint doesn't know is placed by the average of its training examples, before any training (ADAPT-2). Otherwise it starts from what is declared about it.

**Records**
- **CONFIG-17** How often to log, measure and save doesn't change which run it is. A finished run isn't done again because of it.

## Not included
- Going on after a run was broken off, which needs no setting: `specs/experiments/run.md`.

## Open questions
- How is a checkpoint named: by a path, or by the name of an experiment and a seed? A path is simpler. A name can be found again on another machine.
- "Doesn't change which run it is" also holds for how often a run is measured. That is right as long as no rule for stopping looks at those scores.
