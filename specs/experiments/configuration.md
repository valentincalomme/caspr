---
id: CONFIG
built: no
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
- **CONFIG-3** A missing, unknown or wrong setting is an error that names its place. Only what marks an exception may be left out: `frozen`, and for a file with features `path` and `shuffled`.
- **CONFIG-4** What describes a part has no torch in it. One place turns it into the part itself.

**Files, overrides and sweeps**
- **CONFIG-5** An experiment names a file for each part, or gives the part itself.
- **CONFIG-6** `[override]` changes single settings of those files, and can add what was left out, such as another task. A setting that doesn't exist is an error.
- **CONFIG-7** `[sweep]` gives one run for every combination of its lists, always in the same order. A list can hold single settings or names of files.
- **CONFIG-8** What is swept can't be given in the same file as well, also not in `[override]`.

**Features**
- **CONFIG-9** Features have their own size. The model has another one, and neither depends on the other.
- **CONFIG-10** Every file with features has a name of its own, and settings of its own.
- **CONFIG-11** Dropped. A limit on new values comes when an experiment needs it (Valentin, 26 December).

**Starting from something trained**
- **CONFIG-12** Features and model can each start from a checkpoint. Then nothing that is already fixed by it can be given, such as sizes, and that is an error.
- **CONFIG-13** Features from a checkpoint can be used with a new model of any size.
- **CONFIG-14** A model from a checkpoint only fits the features it was trained with, or a later version of them. Other features are an error.
- **CONFIG-15** A part that is frozen has the same weights after training as before. That holds for the features, the encoder, the reader and the layers in between.
- **CONFIG-16** Features can be frozen apart from new values: what was known stays the same, and what is new learns.

**Records**
- **CONFIG-17** How often to log, measure and save doesn't change which run it is. A finished run isn't done again because of it.

## Not included
- Placing a new value by averaging projections. That is a step of its own in experiment C, before training starts.
- Going on after a run was broken off, which needs no setting: `specs/experiments/run.md`.

## Open questions
- How is a checkpoint named: by a path, or by the name of an experiment and a seed? A path is simpler. A name can be found again on another machine.
- The amount of training data is not a setting yet. It comes with experiment A, together with the choice of which pairs are left out.
- "Doesn't change which run it is" also holds for how often a run is measured. That is right as long as no rule for stopping looks at those scores.
