# Status

Where the thesis is, what comes next, and what is still open. Update this page whenever something here changes. State as of 28 December 2026.

**Deadline:** about three months from now, and loose. **Machine:** Valentin's own laptop, a Dell XPS 15 with 32 GB of memory and a graphics card, probably with 4 GB.

## Where we are

| Part | State |
|---|---|
| 1. Introduction | Draft 13. Draft 11 was accepted, changes since are small |
| 2. Related work | Draft 13, after a wider search. Waits for comments |
| 3. CASPr | Draft 7, with a new merge in 3.2 and twelve figures. Waits for comments |
| 4. Experimental setup | Draft 1, in the Doc only. Waits for comments. Choices that are not decided carry a comment there |
| 5 to 7. Results, conclusions, future work | Only the shape, in `docs/research.md` |
| Appendix A. Design checks | Results are in `docs/design-checks.md`. Not yet written as an appendix |
| Literature | 140 sources, 139 read with a reading tool that can't see figures |
| Design | Settled, apart from the open points below. |
| Code | A first prediction works: a small model without features learns ten made-up sentence pairs by heart. That shows that the parts fit together, and nothing about language. Several tasks can be trained at once, mixed uniformly, by size, with given weights or adaptively. The data pipeline of `docs/inputs-and-tasks.md` is built: a dataset is an adapter, and a task a few lines of settings. It has every kind of answer in that document, except a place in the text. All datasets of Section 4 are read with it, and `docs/by-heart.md` says for which tasks and languages 32 samples can be learned by heart. Word pairs come from Wordnet and ConceptNet, for English and Dutch. An experiment can ask for features: none, those that CASPr knows by default, or the same ones shuffled, and for tokens on words with their meaning in WordNet. It can also start from a trained model and add something new, let a model write in three ways, and take words out of its training texts. No run was long enough yet to say whether word pairs or features help. The library can also load SICK, train on it, and put the result next to the references. An experiment is a settings file. Its runs are recorded, can be broken off and continued, and end up in a table. Next to it are the design checks. The code from before the thesis restart is kept on the `legacy` branch. What we take from it is in `docs/implementation.md`, section 7 |
| Tutorial | Fourteen pages in `tutorial/`, from creating a token to adding something new to a trained model. All code in it is tested. Not published |
| Slides | 37 slides with notes: https://claude.ai/artifact/8dXvHi4GeXBa6PjV43dwUX (private). The merge on it is the earlier one, until it is published again |

**Where the text is written (settled 27 December 2026):** in the [write-up Doc](https://claude.ai/artifact/W63wUi2yknFZC6H6bHzamA), which is private. `paper/` gets a section when Valentin calls it ready, so it can be behind. At the moment it is behind on Section 1.1, which no longer opens with the chatbots, on Figures 1.1, 1.2 and 2.1, and on two code snippets in 3.1.1 and 3.4.1. The slides and `docs/research.md` still tell the old opening.

## First look at one task
On SICK, a neural network is not needed to get 74.8%: counting shared words and negations is enough. Always guessing the most common label gets 54.8%. **The bar is 74.8%.** That is with 60, 20 and 20 percent for training, development and test, a split in which no sentence is in both training and test. On an earlier split of the same kind, with half of the pairs in the test, our model got 60.3% after 12 rounds without a graphics card. That is too short to say where it ends. Details in `docs/experiments.md`, section 4.

## What comes next

**Code:** the milestones in `docs/plan.md`, with the work itself in the issues on GitHub. Milestones 1 and 3 are built, and milestone 2 apart from a full run on SICK. In milestone 4, issues 19 to 21 are built. Issue 22, whether word pairs help SICK, now needs the long runs. Of the later milestones, issues 25, 27, 30, 36 and 38 are built, and none of them has run on real data in full. Specs of the parts are in `specs/`.

**Then more data.** All datasets that Section 4 names are in, each with a file in `experiments/tasks/`. A check trains a small model on 32 samples of each task, dataset and language (`docs/by-heart.md`). None of them was run in full. Added at Valentin's request: which language a text is in, conjugating verbs, the gender of nouns and the case of words. Other candidates are in `docs/datasets.md`.

**Next to the code:**
1. **Run on the laptop.** First `caspr.experiments.speed`, then `caspr.experiments.run experiments/sick.toml`, which does 100 rounds and can be broken off and continued. See `README.md`. After that the design decisions as experiments: `projection.toml`, `merge.toml`, `levels.toml`, `task_place.toml` and `words.toml`, 39 runs together.
2. **Write a one-page protocol for experiment A.** The other experiments reuse its setup.
3. **Decide what Section 4 leaves open.** The comments in the Doc list it, and the main points are among the open questions below.

Getting clearly above 74.8% with word pairs, and then with WordNet, is now in milestones 4 and 5.

## Open questions

| Question | Options or proposal | Decides |
|---|---|---|
| Which datasets for the wider set of tasks? | Question answering, sentiment, translation, named entities, part of speech, toxicity, sarcasm. `docs/experiments.md`, section 4 | Every table with results |
| How large is the epsilon of the loss? | Two distances closer than this are not told apart. Built with 0.001. 0.0001 and 0.01 also worked on made-up ranks. `docs/research.md`, 3.6 | The loss |
| What is a word in Chinese and Japanese? | Built: every character counts as a word, so that slots, entities and answers can be asked there. The other option is a program that finds words. `specs/data/records.md` | Slots, entities and answers in two of the ten languages |
| How is a question about a paragraph answered? | Built: every word is asked whether it is a part of the answer. The other option is a place in the text as the answer. `specs/data/reading.md` | Question answering |
| What is irony when people disagree? | Built: what most people say, and ties are dropped. The other option is to use the votes. `specs/data/opinions.md` | Irony |
| What to do with words for which XL-WSD gives several right meanings? | They are left out now, 501 of 2,303 in Spanish. Or count each of them as right. `specs/data/meanings.md` | Guessing meanings |
| Which tasks are asked together in one example? | The library can, the settings give every task its own. `specs/data/tasks.md` | Attention between tasks, S5 |
| How long may a text of HelpSteer be? | In practice we focus on shorter ones (Valentin, 27 December). Built as a setting, now 1,000 characters per text, which leaves 1,323 scored pairs and 2,441 comparisons. `specs/data/helpsteer.md` | How much there is to train on, and how long a run takes |
| Which research question does judging the output of language models answer? | It is the third core experiment, with HelpSteer. Proposal: RQ2 and RQ3. `docs/experiments.md`, section 4 | Its protocol |
| The 37 questions in `docs/inputs-and-tasks.md` | The library answers some of them. `docs/implementation.md`, section 3 | Differs per question |
| Are the three depths of evidence and the order of experiments right? | `docs/experiments.md`, section 4 | The whole plan |
| Is "a dog runs" the running example? | It is used everywhere, but not confirmed | Paper, figures and slides |
| Which graphics card, and how fast? | Run `caspr.experiments.speed` | Size of the models |
| How are characters produced? | One at a time, all at once, or in rounds. By experiment. All three are built. On made-up words one at a time was best, most of all with several right answers (`docs/design-checks.md`, 8.21) | Generation |
| How is a new text asked for? | Built: three places after the end, whose answer is the end too, and written characters on a segment number of their own that only the reader sees. Questions 23 to 26 of `docs/inputs-and-tasks.md`. `specs/model/producer.md` | Generation |
| Do two expectations combine? | Train on some combinations and test on others, or ask in two steps | Generation, RQ4 |
| What place do the layers on top of a trained model get? | Proposal: a small showcase, S6. Otherwise future work | `docs/research.md`, 3.8 |
| What makes a template useful for real words? | On made-up words, only the same feature on the word and on the placeholder. Learning the kinds of words as a task was not enough (`docs/design-checks.md`, 8.25). Proposal: E2 compares both forms of word lists | Experiment E |
| What is a typed placeholder in entity tagging? | The type is the answer there, so it is hidden, and typed is then the same as generic. `specs/data/placeholders.md` | E4 |
| Our merge or R-GCN? | R-GCN only if it is better by more than the spread between seeds, on NLI and one other task | Section 3 |
| Is an averaged projection a good enough start for a new value? | It has to work without a margin. Projections lay far from their own target on ten made-up pairs. Built for half of the vector, because the other half is shared by all values of a key. `specs/training/adapt.md` | Experiment C |
| When is the meaning of a word certain? | Settled: no meaning if we are not sure, a bare token at most. Built as a proposal: the language is known, WordNet lists one meaning, and a treebank has the word only as a base form. One listed meaning alone would make "it" mean information technology. This leaves 2 to 6% of the words, in 16 to 34% of the texts. `docs/experiments.md`, section 4 | Experiment A |
| What does a concept say about itself? | Built: everything broader, with equal weights. Or only the nearest, or the 26 kinds of WordNet. `specs/data/words.md` | Experiment A |
| Which tasks and data for code? | Code is in the thesis, to show breadth (Settled, 27 December). Proposal: the programming language on Rosetta Code first, then parts of a program from a parser. `docs/experiments.md`, section 4 | Section 4 |
| What is declared about intents? | Nothing yet, so experiment A on intents would mostly test the features of characters. Option: the subject and the action of an intent, such as alarm and set | Experiment A |
| How many examples are "little data"? | Proposal: 100, 400, 1,500 and all | Experiments A and B |
| Which pretrained encoder is the baseline, and which score for translation? | Not chosen. The encoder should know the four core languages | Experiments A and C, generation |
| Does 3.5.3 still hold? | It says that orderings of answers are not tested. Judging answers does learn from ranks, and the table in 3.4.2 has no row for it | Section 3 |
| SICK or MultiNLI as main training set? | Depends on the first long runs on SICK | Experiment A |
| Which datasets first? | Proposal in `docs/datasets.md`, section 1 | Section 4 and the tasks to build |
| Does the adaptive sampler make the order of tasks matter less? | Valentin expects so, and grounding may come first. To test in B: grounding first against all together. `docs/datasets.md`, section 3 | Experiment B |
| Does the design of the codebase hold? | Proposal in `docs/implementation.md`, section 8 | Implementation |
| Leave texts of different lengths in one batch? | Built that way. It costs time and no accuracy. `specs/data/mix.md` | Speed of several tasks |
| Which changes make a run a trial? | Built with code, experiments, `uv.lock` and the data manifest. Documents don't count. `specs/experiments/run.md` | Every table |
| Which awkward steps of the library do we smooth out? | Saving and the token embedder are built. The rest is in `docs/implementation.md`, section 8.8 | Implementation |
| Keep all texts in lower case? | It hides features such as `case:upper` | `specs/data/sick.md` |
| Do the development plan and the structure of the specs hold? | `docs/plan.md` and `specs/README.md` | Implementation |
| Which meaning does a noun with several get? | Built with the most common one, and leaving such nouns out as the other setting. `specs/data/lexicon.md` | Milestone 4 |
| Does the adaptive sampler look at the last look only, or also at the history? | Built with half history, as in the design check. `specs/data/samplers.md` | Experiment B |
| What if the same text is in two sources? | Split all sources together, or check for it. `specs/data/records.md` | Adding a second source |
| How is a checkpoint named? | Built with a path. `specs/experiments/configuration.md` | Experiment C |
| Is hiding every feature with the key of the answer too strict? | `specs/data/features.md` | Experiments A and D |
| Which real data is quick enough to compare versions of a part? | SICK needs a graphics card. Word pairs may do for a first look. `docs/implementation.md`, 8.12 | Every design decision |
| Which scripts in `design_checks/` can go? | Proposal per script in `docs/implementation.md`, 8.12. `fusion`, `feature_count`, `depth`, `query`, `spans`, `positions` and `roles` can go now | Implementation |
| Do `design_checks/` and `slides/` get the lint and type rules? | Proposal: no. What is worth keeping moves into the library. `docs/implementation.md`, 8.7 | Implementation |

## Known limits of what we have
- The merge was changed on 26 December. The new one ran on ten made-up pairs only. The earlier one ran on SICK for twenty steps. The samplers and the word pairs ran on real data for three rounds.
- The design checks use made-up data and few seeds. They decide between options, and prove nothing about language.
- `design_checks/generate.py` ran with one seed. In `combine.py` one variant was never finished.
- The code ran without a graphics card only. It is not tested on one.
- The transitions of the slides have never been played, only looked at as pictures.
