# Status

Where the thesis is, what comes next, and what is still open. Update this page whenever something here changes. State as of 26 December 2026.

**Deadline:** about three months from now, and loose. **Machine:** Valentin's own laptop, a Dell XPS 15 with 32 GB of memory and a graphics card, probably with 4 GB.

## Where we are

| Part | State |
|---|---|
| 1. Introduction | Draft 13. Draft 11 was accepted, changes since are small |
| 2. Related work | Draft 13, after a wider search. Waits for comments |
| 3. CASPr | Draft 7, with a new merge in 3.2 and twelve figures. Waits for comments |
| 4. Experimental setup | Not written. The main choices are made, so it can start |
| 5 to 7. Results, conclusions, future work | Only the shape, in `docs/research.md` |
| Appendix A. Design checks | Results are in `docs/design-checks.md`. Not yet written as an appendix |
| Literature | 129 sources, 128 read with a reading tool that can't see figures |
| Design | Settled, apart from the open points below. Not built yet: features with their own size, and the new configuration of a run (`docs/implementation.md`, 8.13) |
| Code | A first prediction works: a small model without features learns ten made-up sentence pairs by heart. That shows that the parts fit together, and nothing about language. Several tasks can be trained at once, mixed uniformly, by size or adaptively. Word pairs come from Wordnet and ConceptNet, for English and Dutch. An experiment can ask for features: none, those that CASPr knows by default, or the same ones shuffled. No run was long enough yet to say whether word pairs or features help. The library can also load SICK, train on it, and put the result next to the references. An experiment is a settings file. Its runs are recorded, can be broken off and continued, and end up in a table. Next to it are the design checks. The code from before the thesis restart is kept on the `legacy` branch. What we take from it is in `docs/implementation.md`, section 7 |
| Tutorial | Eleven pages in `tutorial/`, from creating a token to running an experiment. All code in it is tested. Not published |
| Slides | 37 slides with notes: https://claude.ai/artifact/8dXvHi4GeXBa6PjV43dwUX (private). The merge on it is the earlier one, until it is published again |

## The first real result
On SICK, a neural network is not needed to get 74.5%: counting shared words and negations is enough. Always guessing the most common label gets 56.5%. **The bar is 74.5%.** Our model got 60.3% after 12 rounds without a graphics card, which is too short to say where it ends. These numbers are on our own split, in which no sentence is in both training and test. Details in `docs/experiments.md`, section 4.

## What comes next

**Code:** the milestones in `docs/plan.md`, with the work itself in the issues on GitHub. Milestones 1 and 3 are built, and milestone 2 apart from a full run on SICK. In milestone 4, issues 19 to 21 are built. Issue 22, whether word pairs help SICK, now needs the long runs. Specs of the parts are in `specs/`.

**Next to the code:**
1. **Run on the laptop.** First `caspr.experiments.speed`, then `caspr.experiments.run experiments/sick.toml`, which does 100 rounds and can be broken off and continued. See `README.md`. After that `experiments/margin.toml` and `experiments/projection.toml`, the first two design decisions as experiments: six runs each.
2. **Write a one-page protocol for experiment A.** The other experiments reuse its setup.
3. **Write Section 4.** It can start now.

Getting clearly above 74.5% with word pairs, and then with WordNet, is now in milestones 4 and 5.

## Open questions

| Question | Options or proposal | Decides |
|---|---|---|
| Second task for RQ1, next to NLI | Proposal: intents in MASSIVE, because it has all languages and 60 labels that can be described by features | Experiment A |
| Are the three depths of evidence and the order of experiments right? | `docs/experiments.md`, section 4 | The whole plan |
| Is "a dog runs" the running example? | It is used everywhere, but not confirmed | Paper, figures and slides |
| Which graphics card, and how fast? | Run `caspr.experiments.speed` | Size of the models |
| How are characters produced? | One at a time, all at once, or in rounds. By experiment | Generation |
| Do two expectations combine? | Train on some combinations and test on others, or ask in two steps | Generation, RQ4 |
| Our merge or R-GCN? | R-GCN only if it is better by more than the spread between seeds, on NLI and one other task | Section 3 |
| Should the projection stay between -1 and 1, like the labels? | Built without a limit, because runs got stuck with a tanh. `docs/research.md`, 3.6 | Section 3, the objective |
| Does a margin help on new examples? | There is none now. It is a setting, to be compared on real data | Experiment A |
| SICK or MultiNLI as main training set? | Depends on the first long runs on SICK | Experiment A |
| Licences of SIB-200 and Breaking NLI | To be looked up | Experiments A and C |
| Is the list of languages of MASSIVE and XNLI right? | From general knowledge, to be checked | Section 4 |
| Does the design of the codebase hold? | Proposal in `docs/implementation.md`, section 8 | Implementation |
| Leave texts of different lengths in one batch? | Built that way. It costs time and no accuracy. `specs/data/mix.md` | Speed of several tasks |
| Which changes make a run a trial? | Built with code, experiments, `uv.lock` and the data manifest. Documents don't count. `specs/experiments/run.md` | Every table |
| Which awkward steps of the library do we smooth out? | Saving and the token embedder are built. The rest is in `docs/implementation.md`, section 8.8 | Implementation |
| Keep all texts in lower case? | It hides features such as `case:upper` | `specs/data/sick.md` |
| Do the development plan and the structure of the specs hold? | `docs/plan.md` and `specs/README.md` | Implementation |
| Which meaning does a noun with several get? | Built with the most common one, and leaving such nouns out as the other setting. `specs/data/lexicon.md` | Milestone 4 |
| Does the adaptive sampler look at the last look only, or also at the history? | Built with half history, as in the design check. `specs/data/samplers.md` | Experiment B |
| What is the name for settings that make several runs? | Proposal: `[sweep]`, next to `[override]` for changing a value. `specs/experiments/configuration.md` | Building the configuration |
| Where does a metric belong, and how is a checkpoint named? | Proposal: the metric belongs to the task. `specs/experiments/configuration.md` | Building the configuration |
| Which experiment needs a limit on new values? | None so far. `docs/implementation.md`, 8.13 | Building the configuration |
| Is hiding every feature with the key of the answer too strict? | `specs/data/features.md` | Experiments A and D |
| Which real data is quick enough to compare versions of a part? | SICK needs a graphics card. Word pairs may do for a first look. `docs/implementation.md`, 8.12 | Every design decision |
| Do `design_checks/` and `slides/` get the lint and type rules, now that they are tested? | `docs/implementation.md`, 7 and 8.7 | Implementation |

## Known limits of what we have
- The merge was changed on 26 December. The new one ran on ten made-up pairs only. The earlier one ran on SICK for twenty steps. The samplers and the word pairs ran on real data for three rounds.
- The design checks use made-up data and few seeds. They decide between options, and prove nothing about language.
- `design_checks/generate.py` ran with one seed. In `combine.py` one variant was never finished.
- The code ran without a graphics card only. It is not tested on one.
- The transitions of the slides have never been played, only looked at as pictures.
