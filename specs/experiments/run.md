---
id: RUN
built: yes
code: src/caspr/experiments/run.py
thesis: none
needed for: all
---
# Running an experiment

## Purpose
Does every run of an experiment file, one after another, and records them. It can be broken off at any time, and started again with the same command.

## Promises
- **RUN-1** A run that is finished is not done again. Whether it is the same run follows from its settings, the code and the data.
- **RUN-2** A run that was broken off goes on where it was.
- **RUN-3** Every run records its settings, the versions of code and data, the machine, why it stopped, what it took, and its scores.
- **RUN-4** A run with uncommitted changes to the code, the experiments or the data is a trial. It is recorded, but never goes on, is never skipped, and never gets into a table.
- **RUN-5** The references are recorded with every run, so that no score stands alone.
- **RUN-6** The test pairs are scored once, with the weights at the end.
- **RUN-7** Every finished run keeps its trained model, also a trial. It gives the score that was recorded.
- **RUN-8** Every run gets an ID when it first starts, a UUID of version 7 (Valentin, 26 December 2026). It starts with the time, so sorted by ID the oldest run comes first. A run that goes on keeps its ID. The trained model and its settings are kept under it.

The ID says which run it was. Whether a run was already done follows from a fingerprint of its settings, code and data (RUN-1), because an ID is new every time.

## Not included
- Files that belong to a run, such as the plan of a sampler. They come with experiment B (issue 34).
- What is in the file of a model: `specs/experiments/saved.md`.

## Open questions
- Only changes in `src`, `experiments`, `uv.lock` and `data/manifest.toml` make a run a trial or another run. A change in a document doesn't. Is that right?
