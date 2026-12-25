---
id: MIX
status: proposed
built: yes
code: src/caspr/data/mix.py
thesis: 3.7 Training on Many Tasks
needed for: A, B, C
---
# Mixing tasks

## Purpose
Connects a sampler to training. A sampler knows examples by task and number, training knows one list of examples. Which tasks come when is up to the sampler: `specs/data/samplers.md`.

## Promises
- **MIX-1** Every batch holds exactly the examples that the sampler planned, so it can have several tasks.
- **MIX-2** Watched examples are never in a batch to train on.
- **MIX-3** Everything there is to train on can be asked for, each example once. That is what the check for loss needs.
- **MIX-4** The answers on the watched examples reach the sampler per task, always in the same order.
- **MIX-5** The state can be saved as plain values, and going on from it gives the same next round.

## Not included
- That an example is only compared with the labels of its own task: `src/caspr/model/batch.py`.
- Repeating a recorded plan with tasks left out: `specs/data/replay.md`.

## Open questions
- **Texts of different lengths end up in one batch,** and short ones are filled up. With words next to sentences that costs time, but not accuracy. Putting similar lengths together would mostly separate the tasks again. Leave it like this?
