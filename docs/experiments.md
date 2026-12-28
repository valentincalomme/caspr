# CASPr experiment design

Connects the research questions to the code. Feeds section 4 of the paper. State as of 25 December 2026.

Labels: **Settled**, **Open**, **Parked**, as in the research doc.

## 1. Three kinds of experiment (Settled)

- **Core:** answers a research question. Several seeds, baselines, several training-set sizes.
- **Design check:** decides between options for one part of the model. Made-up data, a few minutes on a CPU, at least two seeds. See `docs/design-checks.md`.
- **Showcase:** illustrates a point that already follows from the design or the literature. One small run, one figure. No full ablation, and no strong claim attached.

| | Experiment | Answers |
|---|---|---|
| A | Features vs no features | RQ1 |
| B | Do signals help each other? Tasks and languages, alone and together | RQ2 |
| C | Introducing something new, with little data | RQ3 |
| D | Steering without retraining | RQ4 |
| E | Redacted text | RQ1 |
| S1 | Shared labels vs a separate head per task | showcase |
| S2 | Characters vs subwords | theory and literature, no experiment needed |
| S3 | Target-to-target loss as an extra signal | showcase |
| S4 | Structure before any training | showcase |
| S5 | Attention between queries | showcase |
| S6 | Layers on top of a trained model (proposal) | showcase |
| S7 | Signals between inputs | showcase |
| S8 | Templates | showcase |

## 2. Core experiments

### A. Features vs no features
Same model size, tasks and data, at several training-set sizes. The claim holds if the gap grows as data shrinks.

**The version without features needs fair replacements.** For two texts, use a separator token instead of `segment:premise` and `segment:hypothesis`. That is the usual convention, so this also tests the claim about ad hoc conventions. Run role features and word features separately, to see which one helps. Add a version with separator and role together: Wu et al. (2025b) got their best results that way.

**Shuffle the order of the two texts.** Positions run on from the first text to the second, so a model can learn "first text = premise" and never use the role. Shuffle the order, keep the role with its text, and leave the label as it is. With roles the task stays solvable. With only a separator it can't be solved from order anymore, so use the fixed order for the main comparison and the shuffled one as an extra test.

**Precedent.** Chen et al. (2018) added WordNet relations to an NLI model: +0.6 points on all of SNLI, +10.2 points on about 4,000 examples. This supports the hypothesis, and it means the effect itself is not new. What A has to add:
- the same effect through one general mechanism, instead of attention built for NLI
- in more than one language, and for more than one kind of feature
- a check per relation: their model got worse on synonyms (99.7 to 92.1) while it improved on every other category
- what happens in a small model trained from scratch, without pretrained word vectors

**Our merge against R-GCN (Settled).** Part of RQ1: which parts are responsible? The same model on the same tasks, once with our merge and once with R-GCN (one matrix per kind of relation). Everything else stays equal. Report accuracy, number of parameters and training time, for small and large training sets, with at least five seeds.
- **Rule, fixed beforehand:** at equal performance we keep our merge. If R-GCN is clearly better, we switch.
- **"Clearly" (Settled):** better by more than the spread between seeds, on both NLI and at least one other task.
- Do this early. All later experiments use the winner.
- Also run a version without roles (all features in one group). ZSL-KG found no clear gain from typed relations.

**Control: shuffled features.** Give each word, label or language the features of another one, consistently. If shuffled features help as much as the real ones, the model only uses them as an extra name. Scholivet et al. (2019) found this partly happens: a language's features gave it away in 95% of cases, and they beat a plain language label by less than one point.

**Watch negation.** "A dog" entails "an animal", but "no animal" entails "no dog". Balaur improved on the first kind (65.5 to 76.9) and scored near zero on the second, as did its baseline. MoNLI (Geiger et al., 2020, not checked yet) tests exactly this. Report both kinds separately.

### B. Do signals help each other?
- Conditions: each task or language alone, all together, and all but one. "All but one" shows who helps whom without running every pair.
- Report gains as well as losses. A task that gets worse is a finding too.
- **The runs must be comparable (Settled, 25 December).** Not identical, but for a given task they should have seen comparable examples, and used comparable compute.
- **How (proposal, after an idea of Valentin):** run all tasks together once per seed and record which example came at which step. Repeat that run with some tasks skipped. The remaining tasks get the same examples, in the same order, at the same steps.
  - This also works with the adaptive mix, because the recorded run is repeated and nothing is adapted again. The recorded mix does fit the full run best, so say so.
  - **Read the results in two ways.** At the same number of examples of the task itself, such as after 1,000 batches: does sharing help? At the same compute: is sharing worth it? One run can't match both, because the full run also reads the other tasks.
- **When a run ends (Settled, 25 December).** Only when no training example gives any loss. Everything else is early stopping, on time, on examples or on something else. So a run with one task is not finished when the recorded examples are used up. It goes on, in its own fixed order.
  - All runs in B get the same stopping rules: no loss left, or the same maximum of compute. Report which one stopped each run.
  - If a run without some tasks goes on after the recorded part, the remaining tasks keep their last shares (proposal).
- Expect losses. Training on all tasks at once was almost always worse than combining tasks in pairs in Weller et al. (2022), with pretrained encoders. They do not compare with single-task training. UniST lost less than one point per task.
- **Little data may make sharing harder, not easier.** Standley et al. (2020) found that tasks gained less from joint training with little data, and that small networks benefited less than large ones. CASPr has both. This is vision, so it is a warning and not a prediction, but it makes B a real test.
- **Mixing is adaptive (Settled).** It follows how often the answers on a fixed set of held-out examples change, see 8.19. Compare it with equal sampling and sampling by size, on speed and on the final score of every task. The assumption to test: it only makes training faster, and no task gets worse.
- **Watch the sampling.** In the same paper, uniform sampling over all tasks scored 63.2 on average, sampling by dataset size 73.3. So don't blame the sharing before the mix has been varied. T5 found the same: tasks mixed equally 76.1 on GLUE, mixed by softened size 81.9, separately tuned 83.3. Two independent results, so treat uniform as a baseline, not as the default.
- **Features as output, not only as input.** Caruana (1997) found that a feature can help more as an extra thing to predict than as an extra input. We can do both with the same tokens. Idea: in one run, let the model predict some features instead of receiving them.
- **Grounding first, or all together (Valentin, 27 December).** Valentin expects that the adaptive sampler makes the order matter less. Compare both, see `docs/datasets.md`, section 3.
- **Order matters too.** decaNLP tried several orders. Easy tasks first was worst (499.6), all together 562.7, one hard task first best (571.7). So don't start with word pairs alone and add NLI later without comparing. In BabyLM, curriculum learning was the most popular method and gave no consistent gain.
- **More languages can hurt.** In XLM-R, average XNLI fell from 71.8 to 67.7 between 7 and 100 languages at the same model size. We use few languages, but our models are far smaller. Vary the number of languages in one run.
- **NLI in one language can harm transfer.** Adding English NLI to LASER raised English (to 75.2) and lowered the other languages (69.9 to 61.9). If we only have English NLI, test the other languages with and without it.
- Main test: do cheap word-pair tasks reduce the number of NLI examples needed?

### C. Introducing something new
Train on the existing tasks, then add a held-out language or task. Measure the new task and re-test the old ones.

**How much has to change?** Each step changes more than the one before:

| Step | What changes | Trained? |
|---|---|---|
| 1 | Only declare the new label and its features | No |
| 2 | Place the new token by averaging the examples | No |
| 3 | Train the tokens, model frozen | Tokens only |
| 4 | Train tokens and model | All |
| 5 | Retrain everything from scratch | All |

- **Step 2 starts from projections (Valentin, 26 December).** Texts in the new language pass through the model, and the average of their projections becomes the start of its embedding. It sets half of the vector, because the other half belongs to all languages together. How is in `docs/implementation.md`, 8.13.
- **Built (28 December):** all five steps, as versions in one settings file. Every version tests every task. An example is in `tutorial/adapting.md`. What is added or held out, how many examples it gets and the baselines are not chosen yet, so there is no file for this experiment in `experiments/`.
- **An extra condition that this allows:** a new model on features that were already learned. It shows how much of what was learned is in the features, and how much in the model.

- Examples per new class: 0, 10, 100, 1,000. Step 2 onwards needs at least one.
- Imbalance: add the new task next to existing ones that have 10 or 100 times more data.
- **How often the new task is drawn (Settled, 25 December).** Every task has a minimum share, so that it isn't forgotten. A task with less data than a threshold gets that share as a fixed one, and the adaptive sampler doesn't watch it.
  - **Why:** the sampler watches 64 held-out examples per task. For Dutch with 10 examples, that would be 64 extra texts that steer the training.
  - **Starting values:** 640 training examples, and a third of an equal share, as in the design check (8.19). They can be adjusted, as long as there is a floor. Runs that are compared use the same values. Then 10 and 100 examples get the fixed share, and 1,000 is watched.
  - **Exception:** the conditions with 0% and 1% old data below go under the minimum on purpose. They measure what the minimum is good for.
- Baselines: random placement of the new token, and a fine-tuned small pretrained encoder.
- **What others found.** Step 3 has a precedent. Label tuning (Müller et al., 2022) changes only the label embeddings and shares one encoder between tasks. It is cheap, but scores below tuning the full model. Expect step 3 to land below step 4. About five to six points below, from 8 to 512 examples. What is new here is step 1: starting from declared features instead of from a label's name.
- **Idea to borrow.** Label tuning penalizes moving away from the starting position. In CASPr that would keep a tuned token near the place its features give it. This may resolve the conflict between learned and computed positions (open).
- **Expected limit.** In MAD-G, declared language features stopped helping when no related language was in the training data. Hold out one language with a relative in training (Dutch, with German present) and one without.
- **Add rehearsal as a condition.** Mixing in 1% of the old data was enough for a pretrained model (Scialom et al., 2022), but not for one without pretraining. We are in the second case, so compare 0%, 1% and 10%.
- **Always report the old tasks.** LinguAlchemy gains on unseen MASSIVE languages (mBERT from 0.45 to 0.64) but loses on the seen ones (79.7 to 66.8).
- **Control to include.** UDapter compares declared features with the average of learned embeddings, and with the embedding of a related language. Use both as zero-example baselines next to random placement.
- **Direct precedent for step 1.** Prototypical networks also place unseen classes by their attributes: 54.6% over 50 unseen bird species. So step 1 is new for language and for shared features, not as a principle.
- Step 2 on its own is close to a prototypical network. Its result is a baseline as well as a step.

### D. Steering
On the trained model from C, including its new language or task. No weights change.

| Test | Compare | Watch for |
|---|---|---|
| D1. Hints in the query | none, correct, irrelevant, wrong | Correct helps most on short or ambiguous text. Wrong does not beat clear evidence |
| D2. Changed target features | original, sensible change, random change | Predictions move in the declared direction |
| D3. One query, several feature sets | single, random variations, chosen feature sets | The gain comes from the features, not from averaging |
| D4. Target distribution in the query | none, label set, with probabilities, scores corrected afterwards | Beats the simple correction |
| D5. Hint as feature or as text | feature, one sentence, many paraphrases | The feature needs fewer examples. Needs extra training |

- Query features must vary in training: often absent, sometimes wrong.
- Distributions come from training data or stated knowledge, never from the test labels.
- A hint must not leave only one possible answer.

### E. Redacted text

Templates were a part of this experiment, and are showcase S8 since 28 December (Valentin). **Open:** whether redacted text stays an experiment.

| Test | Compare | Watch for |
|---|---|---|
| E3. Redacted data | train on original, typed placeholder, generic marker or removed. Test on real text | Typed recovers most of the loss |
| E4. Stretch: entity tagging trained on placeholders | generic marker, typed placeholder, typed placeholder plus word lists, realistic replacements | Anything clearly above zero, see below |

- Always test on real text. The library does: only training texts are redacted (`specs/data/placeholders.md`).
- **On MASSIVE** 68% of the training requests have a slot that can be taken out. With slots removed, 62 to 151 of 9,965 requests have no text left, in Dutch, English and Chinese, and are not used (counted 28 December). Nothing was trained on it yet.
- **A typed placeholder may do no better than a generic one** if the real words have no features. On made-up words, templates only carried over to words that had the same feature declared (8.25).
- Add levels of detail: marker only, type, type plus features (a large city in France). Pilán et al. (2022) recommend less specific descriptions over deletion, but nobody in our sources measured what they do for learning.
- Give placeholders a realistic length, see design check 8.5.
- Mix placeholders with real words in training. BERT had the same problem with `[MASK]`, which never appears later, and masked only 80% of the chosen words for that reason.
- If a placeholder's type is also the label to predict, hide the type. Otherwise the model copies.
- **A tension in E4:** for entity tagging, the type is the answer, so it is hidden, and a typed placeholder is then the same as a generic one. E4 can only compare them if typed means something else than the label, such as `concept:human`.
- **What others found.** An entity tagger trained on text with `[PERSON]`-style markers found nothing in real text, F1 of 0.00 (Sadani and Kumar, 2026). If CASPr does better in E4, that is a clear result. It is also hard, so keep it as a stretch. Realistic replacements are the strong baseline: 65.6 against 96.0 when trained on the original text in the same paper, and 61.5 against 89.5 in Berg et al. (2019). Both papers point to a lack of variety in the replacements. That is the gap word lists with features should close.
- When models are trained on original text and only tested on redacted text, typed and generic markers hardly differ (Saha et al., 2026). So train on redacted text, or E3 will show nothing.

## 3. Showcases

- **S1. Shared labels vs heads.** A new head has no weights for a new label, so it cannot do zero-shot at all. That part is theory. Augenstein et al. (2018) already show shared label embeddings across tasks, with mixed gains. Whether sharing improves results is not guaranteed, so one small run is useful.
- **S2. Characters vs subwords.** Argue from literature: one way to split into characters, many ways into subwords. Admit the cost: longer sequences.
- **S3. Target-to-target loss.** Same data, one extra signal. LEAM has a simple version: every label vector must be classified as its own label. Watch the cost: in Bertinetto et al. (2020), making mistakes less severe raised the error rate itself (31.6% to 37.2%). Report both, and add a random hierarchy as control, as they did. Show the label space with and without it.
- **S4. Structure before training.** Compare label distances in an untrained model, with and without features. No training needed. Shows that structure exists, not that it helps. A does that.
- **S5. Attention between queries.** One related and one unrelated set of questions, off and on. This also shows steering by asking an extra question. Pairs suit this: ask "translation?" and "same kind of thing?" about the same two words. Off everywhere else.
- **S6. Layers on top of a trained model (proposal, 26 December).** What they are is in the research doc, 3.8. The model is saved and never changes, so no extra training of CASPr is needed. Two small parts:
  - **Prediction layer.** Train one on a task CASPr knows, and one on a task it doesn't. Compare with the nearest label where there is one, and with step 3 of experiment C, which also leaves the model as it is and trains tokens only.
    - For the unknown task, read the projection of a task token that is only described, and that of the general task for meaning. As a control, use a task token without any features.
  - **Autoencoder.** Train one per task, once on the data of the model and once on other data. Show the error on ordinary texts, and on texts that are unusual on purpose, such as another language. Compare with the distance to the nearest known projections, which needs no training. Use held-out examples as the ordinary ones, because the model has already learned from its training examples.
  - Report how unusual and how often wrong separately. The two need not go together.
- **S7. Signals between inputs (idea of Valentin, details are a proposal, 26 December).** Shows that two inputs can teach the model something together, without a new mechanism. See the research doc, 3.6.
  - **Words:** the task for meaning with concepts only, and with the signal between inputs in a part of the batches. Same examples, same compute. Measure how often the nearest Dutch word to "dog" is "hond", for concepts that were not in training.
  - **Sentences:** the same measure on translated sentences, for example from Tatoeba or MASSIVE. Compare a model trained on words only with one that also saw pairs of sentences.
  - **Control:** the same signal with shuffled pairs.
  - **No margin,** as everywhere else. Always train the signal together with other tasks, and report the spread of the projections, to catch that all of them end up on one point.
  - Keep all translations of a sentence in the same split.
- **S8. Templates (Valentin, 28 December: "more of a showcase as to why features are useful, not worth an experiment per se").** What a model learns from a template holds for a word that it never saw, if that word is declared to mean the same as the placeholder. It took the place of E1 and E2.
  - **The run exists,** on made-up words and with three seeds (8.25). With the kind of a word declared as a feature, 100% of the real sentences were right. With the kind learned as a task, 27 to 38%, where guessing gives 33%.
  - **The figure (proposal):** those two numbers next to one template and one real sentence.
  - No claim about how many filled-in examples a template is worth, because that is no longer measured.

## 4. Tasks and data

**Texts are short (Settled).** Words, sentences and short paragraphs. No long documents.

**Direction from the supervisor:** complex, modern tasks such as natural language inference (NLI) and generation such as translation, rather than entity tagging.

**A wider set of tasks (Settled, 26 December 2026).** Valentin wants a bunch of tasks available, to show performance and generalization across tasks and languages.
- **Intents in MASSIVE** are the second task for RQ1, next to NLI.
- **Also wanted:** question answering, sentiment, translation, named entities, part of speech, toxicity and sarcasm. Some of the tasks have to need understanding, and not only syntax.
- **Open:** the dataset for each, in which languages, and which of them get full depth.
- **Tension:** the supervisor prefers complex tasks over entity tagging. Entities and part of speech are now in the list, next to the harder tasks and not instead of them.

**Judging the output of language models (Valentin, 27 December: "I think so").** A third core experiment, next to NLI and generation. A criterion such as correctness is a task, and "this answer is better than that one" is a label. HelpSteer would be a great dataset for it, because it shows a modern and linguistically interesting task. Sentence ordering and dependency parsing look better as showcases.
- **Data named in the document:** HelpSteer3 for comparisons of answers, HelpSteer for scores on several criteria. Checked and built on 27 December with HelpSteer2, the successor of HelpSteer, and HelpSteer3 (`specs/data/helpsteer.md`). Both are CC BY 4.0.
- **A bar to beat for comparisons:** in the English comparisons of HelpSteer3 up to 1,000 characters, people prefer the longer answer 54% of the time. So a model that only looks at the length gets 54%. The library doesn't report this next to the scores yet.
- **First look, not a result:** a tiny model learned the correctness of 16 pairs of short answers by heart, and the preference in nearly all of 16 others. So training works. The test parts had 6 pairs, too few to say anything.
- **It is slow without a graphics card.** With texts up to 500 characters, one round of 600 examples took about 2 minutes on a processor.
- **To read before any claim:** TinyRM and other small reward models. Learning from comparisons is not new. What needs evidence is one model for many criteria, absolute and relative labels, and several languages.
- **Watch out:** an answer of a language model can be far longer than the short texts we settled on.
- **To decide:** which research question it answers. The proposal is RQ2, many criteria and languages in one model, and RQ3, a criterion that is new.

**Split of roles**
- **Headline tasks** carry the results: NLI, then short translation.
- **Self-supervised tasks** need no labels, only texts (list by Valentin, 26 December): hidden characters, and saying whether characters or words were shuffled, reversed, random, mistyped or dropped, and where spaces are missing. `specs/data/tasks.md`. Whether they reduce the data that other tasks need is a question for B.
- **Signal tasks** are cheap and simple: relations between words (translation, synonym, same kind, is a), word categories, part of speech, language, slots. They are not results in themselves. **Grounding (Valentin, 27 December):** word tasks inject knowledge, like the vocabulary lists of a language learner, and are measured by whether the model keeps it while learning new things. `docs/datasets.md`, section 3. The question is whether they reduce the data the headline tasks need.

### NLI (main task)

| Dataset | What it offers | Role |
|---|---|---|
| SICK (English) and SICK-NL (Dutch) | The same ~10,000 pairs in both languages, short sentences, small vocabulary, entailment and relatedness | Main test bed. Add Dutch in C |
| MultiNLI | Large English training set | More training data, if needed |
| XNLI | 7,500 dev and test pairs in 15 languages, including English, French, German. **No Dutch** | Transfer to other languages |
| Glockner et al. (2018), Breaking NLI | Pairs that differ in one word. Used by Chen et al. | Direct comparison for A. CC BY-SA 4.0 |
| HELP and MED | Entailment from replacing a word by a more general or specific one, up and down | Linguistic test bed for A, D and E |

**Why it suits CASPr**
- Whether "a dog runs" entails "an animal runs" depends on a relation that can be declared: dog is an animal.
- Negation reverses it: "no animal runs" entails "no dog runs".
- Placeholders work directly: "a [animal] is running" entails "something is moving".
- Relatedness scores give a second, graded signal on the same pairs.

**What it changes:** character features say little about meaning. For NLI, features must sit on words, for example means `concept:dog`, which is_a `concept:animal`, from a resource such as WordNet. Words have several senses, so the lookup will make mistakes. Measure that.

### Words as features (Valentin, 27 December 2026)
Valentin's point: knowledge about words is not always possible. The language may be unknown, the same letters can mean something else in another language, and one word can have several meanings.
- **How it is declared:** a token that covers the word, with its concept as a feature: `segment:word` means `concept:cat`. That a cat is an animal is a feature of the concept, one level further. Built for English and Dutch, as a setting of an experiment (`words = "certain"`, `specs/data/words.md`).
- **How often it goes wrong, counted on 27 December.** In the wordnets, English and Dutch have 5,345 nouns that are spelled the same, and 799 of those share no meaning, such as "room" and "brand". In the sentences of SICK, about 80% of the English words that can be a noun have several meanings as a noun, and 68% of the Dutch ones. That is a rough upper limit: a word such as "playing" is counted as a noun too. In a Dutch test, always taking the most common meaning is right in 45% of cases (Pasini et al., 2021).
- **Rule (Settled, Valentin, 27 December):** if we are not sure of a meaning, we don't declare it. The word can still get a bare `segment:word`, which marks where it is and gives attention one place to collect the word in. Not chosen: all possible meanings with weights, or always the most common one.
- **When is a meaning certain? (proposal, stricter since 28 December)** The language is known, the resource lists one meaning, and the word is surely a base form: in the treebank of its language, it occurs as nothing else. Or the data was made from the resource, as with templates and word pairs, which is not built.
- **Why one listed meaning is not enough, measured on 28 December.** WordNet has no function words. In the English sentences of SICK, the words with one meaning that occur most often are "are" (a unit of area), "not" and "an" (a university degree). In the Dutch ones, "de" and "is". With the treebank as a second source, 99% of the meanings that could be checked in XL-WSD are right, in both languages, against 66% in English without it.
- **What the rule costs.** In the sentences of SICK, 20% of the English words that can be a noun have one meaning, and 32% of the Dutch ones. "Dog" has seven, so in running text it gets a bare token. About 40% of the sentences get no meaning at all. So in experiment A the features of words can do little on SICK, and knowledge about words has to come from the grounding tasks.
- **What the stricter rule leaves, counted with the built code on 28 December:**

  | Data | Words with a meaning | Texts with at least one | The most common ones |
  |---|---|---|---|
  | SICK, English | 1.7% | 16% | guitar, soccer, tennis, racing |
  | SICK, Dutch | 3.5% | 28% | gitaar, gras, blauw, kat |
  | MASSIVE, English | 2.7% | 17% | york, friday, tuesday, pizza |
  | MASSIVE, Dutch | 5.7% | 34% | vandaag, e, week, wekker |

  Mistakes are still possible: "york" comes from "New York", and names of several words are not looked up yet. In English, 45% of the words of SICK are listed but not surely a base form. Reading other forms, such as "dogs", with UniMorph would be the next step, but "dog" itself still has seven meanings.
- **Do bare tokens help?** They made no difference on made-up texts (design check 8.16), which were short, with 60 words. Experiment A gets one extra version: with and without them, on real text.
- **Meaning as a task (idea of Valentin):** guess the meaning of a word in a sentence. Data: XL-WSD for the concept (English, Dutch, French, German, Spanish, Chinese and Japanese; non-commercial license), WiC-NL and XL-WiC for "the same meaning in two sentences?". With a single word, declaring another language should change the answer: "meer" is a lake in Dutch and a sea in German. That also suits experiment D.

### Code (Valentin, 27 December 2026)
**Part of the thesis (Settled, Valentin, 27 December):** it shows that CASPr can handle any shape of task, and the breadth of what it learns. The data and the tasks below are proposals.

Valentin's idea: a parser knows exactly what every part of a program is, and spans can say so.
- **Data (proposal):** [Rosetta Code](https://huggingface.co/datasets/christopher/rosetta-code), GFDL. Downloaded and counted: 79,013 programs, 1,182 problems, 1,006 names of languages, of which 53 have at least 500 programs. 41,290 programs have at most 500 characters. The programs were not checked for errors, and 121 are empty.
- **Tasks:** which programming language, do two programs solve the same problem, and what is this part (a loop, a comment, the name of a function). The labels of the last one come from a parser.
- **Parser:** [tree-sitter-language-pack](https://pypi.org/project/tree-sitter-language-pack), MIT, 426 languages according to its page. Not tried. It needs to know the language, so its features give the answer away when the language is asked.
- **Watch out:** with six common languages, guessing is nearly solved: a pretrained model reports over 99.9% ([CodeBERTa](https://huggingface.co/huggingface/codeberta-language-id)). Short pieces and languages that look alike make it harder.
- **Later:** finding faulty functions in C (Devign, 21,000 for training), but its functions may be long.

### A loss on attention (idea of Valentin; future work and an unproven claim, Settled 27 December 2026)
For some tasks we know which words decide the answer, such as "terrible" for the sentiment of "the food was terrible". The model can be taught to look there.
- **Where it fits:** a task reads the encoded text through its own attention, in the reader. So the loss is placed there, per task. Characters 13 to 21 should get most of the attention of `task:sentiment`. If the word has a bare token, that token can be the place to look.
- **What earlier work found:** it helps most with little data. See `literature/reading-notes.md`, section 2, "Teaching a model where to look".
- **The alternative without a new mechanism:** ask it as a task. A task on every word: "does this decide the sentiment?" That is the same data, and works today. In Zhong et al. (2019), the loss on attention did better than such an extra task.
- **Data:** e-SNLI (inference, words marked by people), HateXplain (20,148 English posts), and the sentiment data of SemEval-2022 task 10 (Norwegian, Basque, Catalan, Spanish, English), with the place of the expression in characters. Licenses not checked.
- **Smallest test:** one task with little data, three versions: nothing, the extra task, the loss. Also shuffled words as a control, because any extra loss could help a little.
- **Watch out:** after the encoder, the vector of a character also holds what surrounds it. Looking at the right place does not prove that the answer came from there.

### Learning 32 examples by heart (Settled, Valentin, 27 December 2026)
Before an experiment uses a dataset, a model learns 32 of its examples by heart, for every combination of task, dataset and language. It shows that the data loads, examples are made, features are added, and the loss reaches zero.

### Relations between pairs (links everything)

NLI, translation detection, synonyms and "same kind of thing" share one input form: two texts and a question about them.

| Question | Positive pairs from | Hard negatives |
|---|---|---|
| Translation, words | Dictionaries, multilingual word nets | A related word: "maandag", "Friday" |
| Translation, sentences | MASSIVE, Tatoeba | Same sentence with one changed detail, such as the time |
| Synonym | Word nets | Antonyms and siblings: "big", "small" |
| Same kind of thing | Word categories: days, colours, animals | A word that often appears nearby but is of another kind |
| Is a | Word nets | The same pair reversed |

- **Negatives decide the difficulty.** Random pairs are too easy, and the model only learns topic overlap.
- Swapping the two texts is a free check: translation should stay the same, "is a" should not.
- Split by concept, not by pair. Otherwise a word seen in training returns in the test set. **Exception (Settled, 25 December):** broad words that other words are a kind of, such as "animal", may be on both sides. What matters is that the training examples don't return: "dog" and "animal" is a test pair only if "dog" is new.

### Translation (second task)
- Text: MASSIVE requests, parallel in 51 languages including Dutch, and Tatoeba, short sentences.
- Compare the strategies: one character at a time, all at once, in rounds (8.17). Report quality and speed. All at once is usually worse, because a sentence has several correct translations. All three are built, and a task names its way in the settings (`specs/model/producer.md`). In a run, only single characters are scored so far, so runs with another way can't be compared yet. Whole texts by length come with issue 37.
- Three forms, from safe to ambitious:
  1. **Detect:** are these two texts translations of each other?
  2. **Match:** pick the right translation among candidates. Fits the distance-based design.
  3. **Generate:** words, sentences, and some longer texts, to show that it works there too. Report quality and speed by length. Settled: this stays a task of its own. Detecting and matching are cheap ways to get training tasks, not a replacement.
- **Question for the experiments:** does training on detecting and matching reduce how much data generating needs?
- **Core (Settled).** Generation makes useful tasks possible, such as translation and plurals.

### Inflection (generative by nature)
- Make a word plural, or give its past tense or base form. What to produce is a feature of the task: expects `number:plural`.
- Data: UniMorph for English, French and German. Dutch is there too, with 4,993 words according to the UniMorph 2.0 paper (looked up 27 December, the file itself was not opened). Dutch and French plurals come from Universal Dependencies, because UniMorph has no nouns there.
- Short outputs with mostly one right answer, so a good first test for generation, before translation.
- **Combining:** on made-up data, asking for French and plural at once fails if the two were never trained together (8.18). Test it with a few combinations in training, and with two steps.

### MASSIVE (supporting)
16,521 public requests per language (11,514 for training, 2,033 for development, 2,974 for testing; counted 27 December), 60 intents, 55 slot types, CC BY 4.0. These are the official parts, and we use our own split of 60, 20 and 20 percent, with all translations of a request together (`specs/data/massive.md`). Source for matching, templates from marked slots, redaction (E3), and tasks with many labels.

**First look, not a result (27 December).** One tiny model (size 64, two layers) in Dutch, one seed, on a processor, with 2,000 training requests and 8 rounds. Intents: 11.8% on the test part, against 7.0% for always giving the most common one. Slots: 79.4% of the words, against 79.0%. With 100 requests and 40 rounds it learned 66% of the training intents, and scored 5.3% on the test part. So training works, and nothing can be said yet about how good it gets.

### How the core experiments use this

| | Main data |
|---|---|
| A. Features | NLI with and without word relations, by amount of training data |
| B. Signals | NLI alone, with word pairs, with relatedness, with translation detection |
| C. Something new | Train NLI in English, add Dutch with 0 to 1,000 pairs. Then add a new task |
| D. Steering | Declare or change a word relation at inference, and see whether the NLI answer follows |
| E. Redacted text | Intents in MASSIVE, with the slots taken out |

**Risks**
- NLI is hard for a small model trained from scratch. Run a pilot on SICK before building more. Compare CASPr with its own variants, and do not promise scores close to large pretrained models.
- SICK is small: about 4,400 training pairs. Fits the data-efficiency claim, but results will be noisy, so use more seeds.
- NLI datasets can contain shortcuts. Always report a baseline that sees only the hypothesis.
- Keep all translations of one sentence in the same split.

**Resources per language:** The original WordNet is English only. Open Dutch WordNet and the French WOLF share its concepts. UniMorph covers English, French, German and Dutch inflection. Universal Dependencies has all four: Dutch 306,503 words, English 620,509, French 1,157,171, German 3,753,947 (version 2.5).

**Word pairs (Settled, 25 December 2026):** Wordnet and ConceptNet together. How they are combined is a proposal: Wordnet gives the meanings and what is broader, ConceptNet gives most of the Dutch words (`specs/data/lexicon.md`). German needs another source, because its wordnet lacks words such as "Hund".

**Open:** SICK or MultiNLI as main training set, and French and German NLI training data.

### Languages (Settled: as many as useful, without bloating the experiments)

| Group | Languages | Used for |
|---|---|---|
| Core | English, Dutch, French, German | Every experiment, with several seeds |
| Broad | Spanish, Chinese, Japanese, Arabic, Hindi | One larger model on all languages, and B: what happens as languages are added |
| Extra | Finnish and others | Held out in C, as a new language without close relatives |

**What keeps it small (proposal):** not every experiment in every language. A, D and E run on the core languages. B varies the number of languages: 1, 4, 9. C adds Dutch (relatives in training) and Finnish (none).

**What to expect**
- More languages can cost performance at a fixed size. XLM-R improved up to about fifteen languages and then declined, and our models are far smaller. So B can well show a loss.
- Chinese and Japanese have thousands of characters, many of them rare. This is a hard case for a small model, and a good test of the claim: does declaring the radical of a character help with rare ones? The Unihan database lists a radical for each Chinese character.

### Datasets per language (checked 25 December 2026 unless marked)

| Task | Dataset | en | nl | fr | de | es | zh | ja | ar | hi | fi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NLI, same ~9,900 pairs | SICK, SICK-NL, JSICK | x | x | | | | | x | | | |
| NLI, test sets | XNLI | x | | x | x | x | x | | x | x | |
| Requests: 60 intents, 55 slot types | MASSIVE | x | x | x | x | x | x | x | x | x | x |
| Topic of a sentence | SIB-200 | x | x | x | x | x | x | x | x | x | x |

- **JSICK** is a professional translation of SICK with the same numbering, 4,500 pairs for training, 500 for development, 4,927 for testing. The labels were given again by Japanese speakers, so a pair can have another label than in English. All three annotators agreed on 70% of the pairs. Licence: CC BY 4.0, according to its page on GitHub.
- So SICK exists in English, Dutch and Japanese as the same pairs, which is rare. Together with XNLI, all nine languages have NLI test data.
- **XNLI** has no Dutch and no Japanese. Its training data in other languages is machine translated.
- **SIB-200** has the same sentences in 205 languages, with topic labels. It is small, so it suits adding languages in C. 1,004 sentences per language in seven topics, CC BY-SA 4.0. The sentences come from FLORES-200, as those of Belebele do.
- **MASSIVE and SIB-200 are parallel**, so both also give translation pairs for every combination of these languages.
- The languages of MASSIVE and XNLI in this table were checked on 27 December.
- **More tasks:** candidates for sentiment, toxicity, irony, entities, question answering, judging language models and word tasks are in `docs/datasets.md`.

### From claims to runs (proposal, 25 December 2026)

**Starting point (Settled):** the deadline is loose, and compute should not decide what the thesis says. The question is what each claim needs to be convincing. Not every ablation gets the full treatment, and then the text says so.

**Added while writing Section 4 (proposals, 27 December 2026)**
- The four amounts of training data are 100, 400, 1,500 and all.
- The five tasks of B are inference, intents, judging answers, inflection, and relations between words.
- The new task of C is a criterion for judging answers that was left out of training. When Dutch is the new language, word pairs and translations with Dutch are left out as well.
- "The longer answer" is a simple reference for comparisons between answers.

**Three depths of evidence**

| Depth | Seeds | Amounts of data | Languages | What the thesis may say |
|---|---|---|---|---|
| **Full** | 5 | 4, from little to all | Core | "Features help most with little data" |
| **Medium** | 3 | 2: little and all | One or two | "In our setting, roles contributed" |
| **Short** | 1 or 2, or shorter training | 1 | One | "This points to", in the appendix |

**What each claim needs**

| Claim | Needed to be convincing | Depth | Runs |
|---|---|---|---|
| RQ1. Features save data | With, without, and with shuffled features. NLI and one other task | Full | 120, half of them on little data |
| RQ1. It is not only better than itself | A fine-tuned small encoder at the same amounts of data. GLiNER2 where it supports the task | Full | 40 |
| RQ1. Which parts are responsible | Leave out one part at a time: features on words, segments, features on labels, roles, levels. Plus R-GCN instead of our merge | Medium | 72 |
| RQ2. Sharing | Five tasks alone, all together, and all but one | Medium, all data only | 33 |
| RQ2. More languages | 1, 4, and 9 languages | Short | 6 |
| RQ2. Adaptive mixing | Against equal shares and shares by size | Medium, all data only | 6 extra |
| RQ3. Something new | Dutch, Finnish, and one new task. 0, 10, 100, 1,000 examples, with four ways to adapt | Full on seeds, but short runs | about 200, minutes each |
| RQ4. Steering | Correct, wrong, irrelevant, and no hints on the models of RQ3 | Full | No training. Hint against sentence: 10 extra |
| Generation | Plurals and translation of words and short sentences. Three ways to produce text | Medium | 18 |
| Redacted text | With and without types | Medium | 24 |

How the numbers come about: 3 versions x 4 amounts x 5 seeds x 2 tasks = 120. 2 baselines x 4 x 5 = 40. 6 parts x 2 amounts x 3 seeds x 2 tasks = 72. (5 + 1 + 5) x 3 = 33. 3 x 2 = 6. 2 x 3 = 6. 3 things x 4 amounts x 4 ways x 4 to 5 seeds = about 200. 3 ways x 2 tasks x 3 seeds = 18. 4 conditions x 2 amounts x 3 seeds = 24.

**Rules that keep short runs honest**
1. Compare only runs that had the same training. Never a short one with a long one.
2. Before relying on short runs, check once that they rank two versions the same way as long runs do.
3. Leave out one part at a time from the full model. Don't try all combinations.
4. Show every seed, not only the mean.
5. A headline claim never rests on a short run.
6. Write down beforehand, in the description of the experiment, which depth it gets, so that it doesn't depend on the result.

**Order**

| Step | What | Why here |
|---|---|---|
| 1 | First runs on several different tasks, each against its own simple reference (Valentin wants several tasks, 26 December). SICK is one of them, with 74.8% as its reference | Shows what is learnable at this size |
| 2 | Our merge against R-GCN | Everything after it uses the winner |
| 3 | RQ1, full | The heart of the thesis |
| 4 | RQ3 and RQ4 | They reuse the models of step 3 |
| 5 | RQ2 and generation | Largest runs |
| 6 | Redacted text and the short ablations | They support, and don't carry a claim |

- After step 4 there is a complete thesis with a smaller scope. Steps 5 and 6 make it stronger.
- Sections 4 to 6 can be written along the way.

### First look at SICK (25 December 2026)
On a processor without a graphics card, so short: a model of 1.2M parameters, characters and segments only, no features, one seed. Accuracy on test in %:

| What | Official split | Split by sentence, 45/5/50 | Split by sentence, 60/20/20 |
|---|---|---|---|
| Always the most common label | 56.9 | 56.5 | 54.8 |
| Pilot model, second sentence only, 14 rounds | 57.8 | | |
| Pilot model, both sentences, 12 rounds, best round on development | 58.8 | | |
| Library model (`caspr.experiments`), both sentences, 12 rounds, weights at the end | 58.0 | 60.3 | |
| **Counting shared words and negations, no neural network** | 74.5 (Dutch 73.8) | 74.5 (Dutch 73.3) | 74.8 (Dutch 73.1) |

- **We use the split by sentence (Settled, 25 December).** A sentence is only in one split. In the official one, 4,787 of the 4,906 test pairs have a sentence that is also in training. At first ours had the sizes of the official one. Since 26 December the sizes are percentages in the settings (Valentin), now 60/20/20: 5,907 pairs for training, 1,965 for development and 1,968 for testing. How: `specs/data/splits.md`.
- **What it costs:** scores from other papers are on the official test pairs, so they can't be compared directly with ours. The bar stays about the same: over ten random splits of this kind, word overlap gets 74.3 to 76.0.
- The pilot was a throwaway model, and is deleted now that the library can do the same.
- The model and the loss work: it learns 64 pairs by heart, with 100% on those pairs after 40 rounds.
- On all of SICK it had only just started to learn when the run stopped. This says nothing yet about where it ends. A longer run on the laptop has to show that.
- **The bar is 74.8%, not 54.8%.** Most of SICK can be solved by comparing words. A result below that shows nothing about inference. Always report this reference.
- For a character model, seeing that two words are the same is the first thing to learn, and nothing teaches it directly. That is an argument for the cheap signal tasks: word pairs first or alongside. It makes RQ2 (do word pairs help NLI?) more important than we thought.
- The part that word comparison can't solve is where features should help: a dog and an animal share no word. Report that part of the test set separately.

### The machine (25 December 2026)
- Dell XPS 15, 32 GB of memory, with a graphics card. Which one is still to be read off: `python -m caspr.experiments.speed` prints it.
- The versions of 2020 to 2022 have cards with 4 GB (GTX 1650 Ti, RTX 3050, RTX 3050 Ti), the one of 2023 has 6 or 8 GB (RTX 4050 to 4070). They run at about 40 to 50 watts, so slower than the same card in a larger laptop. **Plan for 4 GB.**
- That the whole thesis is trained on a laptop is worth stating, with the total number of hours. It is a consequence of the design, not a reason to leave out an experiment that a claim needs.
- If one experiment really needs more, such as nine languages at once, renting a graphics card for a few days is an option. Then say so.

## 5. Rules for a fair result

**Settled**
- Splits are fixed. Validation covers every task. Test never drives a decision.
- **With little training data, every seed trains on another part of the whole training set** (Valentin, 26 December), so that a result doesn't depend on the exact examples. Development and test stay the same. The versions that are compared, such as with and without features, use the same part per seed (proposal). Not built yet.
- Use official test sets where they exist, unless a text in them is also in training. Then split by text (25 December). SICK is such a case.
- Report the weights at the end of training, never the best ones along the way (25 December). If a task may peak early, give it a stopping rule beforehand.

**Also**
- Remove the answer from the input features.
- Declaring Dutch as similar to German injects knowledge. Also run without it, and say what "unseen" means.
- Fix the seeds, and write down beforehand which result would disprove the claim.
- Core experiments run on the smallest model that works.
- Runs that are compared have the same stopping rules. A run that stops earlier because no loss is left used less compute, and that is a result.
- Decide beforehand how deep each experiment goes (section 4, "From claims to runs").

## 6. What to measure

- Task score against training data and against compute.
- Score on a new task by examples seen, from zero.
- Change on existing tasks after adding one.
- Share of examples with non-zero loss, per task.
- Spread of label embeddings, to catch collapse.
- Loss over time within one model only. Different losses are not on one scale.

## 7. Decide next

See `docs/status.md`: what comes next, and the open questions.

## 8. Design checks

See `docs/design-checks.md`. Numbers such as 8.19 in this document refer to it.
