# Status

Where the thesis is, what comes next, and what is still open. Update this page whenever something here changes. State as of 25 December 2026.

**Deadline:** about three months from now, and loose. **Machine:** Valentin's own laptop, a Dell XPS 15 with 32 GB of memory and a graphics card, probably with 4 GB.

## Where we are

| Part | State |
|---|---|
| 1. Introduction | Draft 13. Draft 11 was accepted, changes since are small |
| 2. Related work | Draft 13, after a wider search. Waits for comments |
| 3. CASPr | Draft 6, with twelve figures. Waits for comments |
| 4. Experimental setup | Not written. The main choices are made, so it can start |
| 5 to 7. Results, conclusions, future work | Only the shape, in `docs/research.md` |
| Appendix A. Design checks | Results are in `docs/experiments.md`, section 8. Not yet written as an appendix |
| Literature | 117 sources, 116 read with a reading tool that can't see figures |
| Design | Settled, apart from the open points below |
| Code | A first prediction works: a small model without features learns ten made-up sentence pairs by heart. That shows that the parts fit together, and nothing about language. The merge with features, the samplers and word pairs as tasks are built as well, but only tested on made-up data and not used in an experiment. The library can also load SICK, train on it with Lightning, and put the result next to the references. Next to it are the design checks and a throwaway pilot. The code from before the thesis restart is kept on the `legacy` branch. What we take from it is in `docs/implementation.md`, section 7 |
| Slides | 37 slides with notes: https://claude.ai/artifact/8dXvHi4GeXBa6PjV43dwUX (private) |

## The first real result
On SICK, a neural network is not needed to get 74.5%: counting shared words and negations is enough. Always guessing the most common label gets 56.9%. **The bar is 74.5%.** The pilot model got 58.8% after 12 rounds without a graphics card, which is too short to say where it ends. Details in `docs/experiments.md`, section 4.

## What comes next

**Code:** the milestones in `docs/plan.md`, with the work itself in the issues on GitHub. The first prediction is being built. Specs of the parts are in `specs/`.

**Next to the code:**
1. **Run on the laptop.** First `caspr.experiments.speed`, then `caspr.experiments.sick` with 100 rounds. See `README.md`. They replace the pilot.
2. **Write a one-page protocol for experiment A.** The other experiments reuse its setup.
3. **Write Section 4.** It can start now.

Getting clearly above 74.5% with word pairs, and then with WordNet, is now in milestones 4 and 5. The plan assumes that this happens in the real code and not in the pilot (Open, see below).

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
| SICK or MultiNLI as main training set? | Depends on the pilot | Experiment A |
| Licences of SIB-200 and Breaking NLI | To be looked up | Experiments A and C |
| Is the list of languages of MASSIVE and XNLI right? | From general knowledge, to be checked | Section 4 |
| Does the design of the codebase hold? | Proposal in `docs/implementation.md`, section 8 | Implementation |
| Sentences of SICK return across its official splits. Is that fine? | 4,787 of the 4,906 test pairs have a sentence that is also in training. Keep the splits and say so, or also report the pairs with new sentences. See `specs/data/sick.md` | Section 4, all results on SICK |
| Keep the lower case of the pilot? | It hides features such as `case:upper` | `specs/data/sick.md` |
| Do word pairs and WordNet go straight into the real code, and not into the pilot? | Proposal: yes, since the pilot is to be deleted. Issue 22 | Milestones 4 and 5 |
| Do the development plan and the structure of the specs hold? | `docs/plan.md` and `specs/README.md` | Implementation |
| Which source of word pairs, and what about words with several meanings? | `specs/data/word_pairs.md` | Milestone 4 |
| Does the adaptive sampler look at the last look only, or also at the history? | Built with half history, as in the design check. `specs/data/samplers.md` | Experiment B |
| Is hiding every feature with the key of the answer too strict? | `specs/data/features.md` | Experiments A and D |
| Do `design_checks/` and `slides/` get the lint and type rules, now that they are tested? | `docs/implementation.md`, 7 and 8.7 | Implementation |

## Known limits of what we have
- The merge, the samplers and the word pairs are tested on made-up data only. The samplers are not connected to training.
- The design checks use made-up data and few seeds. They decide between options, and prove nothing about language.
- `design_checks/generate.py` ran with one seed. In `combine.py` one variant was never finished.
- The pilot and the real code ran without a graphics card only. Neither is tested on one.
- The transitions of the slides have never been played, only looked at as pictures.
