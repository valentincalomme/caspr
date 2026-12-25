---
id: SETTINGS
status: proposed
built: yes
code: src/caspr/experiments/settings.py
thesis: none
needed for: all
---
# Settings

## Purpose
Reads an experiment from one TOML file in `experiments/`, and gives one set of settings per run. See `docs/implementation.md`, 8.4.

## Promises
- **SETTINGS-1** A missing or unknown setting is an error that says where it is. There are no silent defaults.
- **SETTINGS-2** A value of the wrong kind is an error, such as text for a number or a name that doesn't exist.
- **SETTINGS-3** `[vary]` gives one run for every combination of its lists, always in the same order.
- **SETTINGS-4** Something that is varied is not given a second time, and no list is empty or has the same value twice.
- **SETTINGS-5** An experiment says which research question it answers and how deep it goes.
- **SETTINGS-6** Every file in `experiments/` can be read.

## Not included
- Turning names into parts of the model: `src/caspr/experiments/build.py`, the only place that does so.

## Open questions
- The amount of training data is not a setting yet. It comes with experiment A, together with the choice of which pairs are left out.
