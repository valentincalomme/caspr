---
id: SETTINGS
built: yes
code: src/caspr/experiments/settings.py
thesis: none
needed for: all
---
# Settings

## Purpose
Reads an experiment from a TOML file in `experiments/`, and from the files that it uses, and gives one set of settings per run. See `docs/implementation.md`, 8.4.

## Promises
- **SETTINGS-1** A missing or unknown setting is an error that says where it is. There are no silent defaults.
- **SETTINGS-2** A value of the wrong kind is an error, such as text for a number or a name that doesn't exist.
- **SETTINGS-3** `[vary]` gives one run for every combination of its lists, always in the same order.
- **SETTINGS-4** Something that is varied is not given a second time, and no list is empty or has the same value twice.
- **SETTINGS-5** An experiment says which research question it answers and how deep it goes.
- **SETTINGS-6** Every file in `experiments/` can be read.
- **SETTINGS-7** A run says which features it gets: none, the defaults, or the defaults shuffled. Features with a merge that can't use them are an error. It also says how many levels are followed, in that one place.

- **SETTINGS-8** `use` names files in `parts/`, next to the experiment, and their settings count as if they were written in the experiment. What the experiment gives itself comes before what these files give. The same setting in two of them is an error. Where a setting was written makes no difference for a run.
- **SETTINGS-9** Files can be varied like any other setting: one run for each. What the experiment shows as varied are the settings that differ between them. The experiment can't give such a setting itself.

## Not included
- A file in `parts/` that uses others.
- Turning names into parts of the model: `src/caspr/experiments/build.py`, the only place that does so.

## Open questions
- A file with other features than the defaults can't be named in an experiment yet, and neither can a part of the defaults, such as letters only. That comes when an experiment needs it. The file then has to count for the name of a run as well, or a changed file would look like a finished run.
- The amount of training data is not a setting yet. It comes with experiment A, together with the choice of which pairs are left out.
