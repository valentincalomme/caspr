# CASPr experiment design

Connects the research questions to the code. Feeds section 4 of the paper. State as of 25 December 2026.

Labels: **Settled**, **Open**, **Parked**, as in the research doc.

## 1. Three kinds of experiment (Settled)

- **Core:** answers a research question. Several seeds, baselines, several training-set sizes.
- **Design check:** decides between options for one part of the model. Made-up data, a few minutes on a CPU, at least two seeds. See section 8.
- **Showcase:** illustrates a point that already follows from the design or the literature. One small run, one figure. No full ablation, and no strong claim attached.

| | Experiment | Answers |
|---|---|---|
| A | Features vs no features | RQ1 |
| B | Do signals help each other? Tasks and languages, alone and together | RQ2 |
| C | Introducing something new, with little data | RQ3 |
| D | Steering without retraining | RQ4 |
| E | Placeholders | RQ1 |
| S1 | Shared labels vs a separate head per task | showcase |
| S2 | Characters vs subwords | theory and literature, no experiment needed |
| S3 | Target-to-target loss as an extra signal | showcase |
| S4 | Structure before any training | showcase |
| S5 | Attention between queries | showcase |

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

### E. Placeholders

| Test | Compare | Watch for |
|---|---|---|
| E1. Templates | templates only, 1, 10 or 100 filled-in examples each, both | How many examples one template is worth |
| E2. Combining knowledge | templates on/off by word lists on/off | Together more than the sum |
| E3. Redacted data | train on original, typed placeholder, generic marker or removed. Test on real text | Typed recovers most of the loss |
| E4. Stretch: entity tagging trained on placeholders | generic marker, typed placeholder, typed placeholder plus word lists, realistic replacements | Anything clearly above zero, see below |

- Always test on real text.
- Add levels of detail: marker only, type, type plus features (a large city in France). Pilán et al. (2022) recommend less specific descriptions over deletion, but nobody in our sources measured what they do for learning.
- Give placeholders a realistic length, see section 8.5.
- Mix placeholders with real words in training. BERT had the same problem with `[MASK]`, which never appears later, and masked only 80% of the chosen words for that reason.
- Word lists or word pairs teach which words belong to a type (names, cities, animals). Test on words that never appeared in a filled-in example.
- For NLI: the template states the pattern, the word lists say what belongs to it.
- If a placeholder's type is also the label to predict, hide the type. Otherwise the model copies.
- **What others found.** An entity tagger trained on text with `[PERSON]`-style markers found nothing in real text, F1 of 0.00 (Sadani and Kumar, 2026). If CASPr does better in E4, that is a clear result. It is also hard, so keep it as a stretch. Realistic replacements are the strong baseline: 65.6 against 96.0 when trained on the original text in the same paper, and 61.5 against 89.5 in Berg et al. (2019). Both papers point to a lack of variety in the replacements. That is the gap word lists with features should close.
- When models are trained on original text and only tested on redacted text, typed and generic markers hardly differ (Saha et al., 2026). So train on redacted text, or E3 will show nothing.

## 3. Showcases

- **S1. Shared labels vs heads.** A new head has no weights for a new label, so it cannot do zero-shot at all. That part is theory. Augenstein et al. (2018) already show shared label embeddings across tasks, with mixed gains. Whether sharing improves results is not guaranteed, so one small run is useful.
- **S2. Characters vs subwords.** Argue from literature: one way to split into characters, many ways into subwords. Admit the cost: longer sequences.
- **S3. Target-to-target loss.** Same data, one extra signal. LEAM has a simple version: every label vector must be classified as its own label. Watch the cost: in Bertinetto et al. (2020), making mistakes less severe raised the error rate itself (31.6% to 37.2%). Report both, and add a random hierarchy as control, as they did. Show the label space with and without it.
- **S4. Structure before training.** Compare label distances in an untrained model, with and without features. No training needed. Shows that structure exists, not that it helps. A does that.
- **S5. Attention between queries.** One related and one unrelated set of questions, off and on. This also shows steering by asking an extra question. Pairs suit this: ask "translation?" and "same kind of thing?" about the same two words. Off everywhere else.

## 4. Tasks and data

**Texts are short (Settled).** Words, sentences and short paragraphs. No long documents.

**Direction from the supervisor:** complex, modern tasks such as natural language inference (NLI) and generation such as translation, rather than entity tagging.

**Split of roles**
- **Headline tasks** carry the results: NLI, then short translation.
- **Signal tasks** are cheap and simple: relations between words (translation, synonym, same kind, is a), word categories, part of speech, language, slots. They are not results in themselves. The question is whether they reduce the data the headline tasks need.

### NLI (main task)

| Dataset | What it offers | Role |
|---|---|---|
| SICK (English) and SICK-NL (Dutch) | The same ~10,000 pairs in both languages, short sentences, small vocabulary, entailment and relatedness | Main test bed. Add Dutch in C |
| MultiNLI | Large English training set | More training data, if needed |
| XNLI | 7,500 dev and test pairs in 15 languages, including English, French, German. **No Dutch** | Transfer to other languages |
| Glockner et al. (2018), Breaking NLI | Pairs that differ in one word. Used by Chen et al. | Direct comparison for A. Check licence |
| HELP and MED | Entailment from replacing a word by a more general or specific one, up and down | Linguistic test bed for A, D and E |

**Why it suits CASPr**
- Whether "a dog runs" entails "an animal runs" depends on a relation that can be declared: dog is an animal.
- Negation reverses it: "no animal runs" entails "no dog runs".
- Placeholders work directly: "a [animal] is running" entails "something is moving".
- Relatedness scores give a second, graded signal on the same pairs.

**What it changes:** character features say little about meaning. For NLI, features must sit on words, for example means `concept:dog`, which is_a `concept:animal`, from a resource such as WordNet. Words have several senses, so the lookup will make mistakes. Measure that.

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
- Compare the strategies: one character at a time, all at once, in rounds (8.17). Report quality and speed. All at once is usually worse, because a sentence has several correct translations.
- Three forms, from safe to ambitious:
  1. **Detect:** are these two texts translations of each other?
  2. **Match:** pick the right translation among candidates. Fits the distance-based design.
  3. **Generate:** words, sentences, and some longer texts, to show that it works there too. Report quality and speed by length. Settled: this stays a task of its own. Detecting and matching are cheap ways to get training tasks, not a replacement.
- **Question for the experiments:** does training on detecting and matching reduce how much data generating needs?
- **Core (Settled).** Generation makes useful tasks possible, such as translation and plurals.

### Inflection (generative by nature)
- Make a word plural, or give its past tense or base form. What to produce is a feature of the task: expects `number:plural`.
- Data: UniMorph for English, French and German. Dutch is not mentioned in the UniMorph 3.0 paper, so use forms from Universal Dependencies.
- Short outputs with mostly one right answer, so a good first test for generation, before translation.
- **Combining:** on made-up data, asking for French and plural at once fails if the two were never trained together (8.18). Test it with a few combinations in training, and with two steps.

### MASSIVE (supporting)
About 19,500 requests per language, 60 intents, 55 slot types, CC BY 4.0. Source for matching, templates from marked slots, redaction (E3), and tasks with many labels.

### How the core experiments use this

| | Main data |
|---|---|
| A. Features | NLI with and without word relations, by amount of training data |
| B. Signals | NLI alone, with word pairs, with relatedness, with translation detection |
| C. Something new | Train NLI in English, add Dutch with 0 to 1,000 pairs. Then add a new task |
| D. Steering | Declare or change a word relation at inference, and see whether the NLI answer follows |
| E. Placeholders | NLI templates. Redaction on MASSIVE |

**Risks**
- NLI is hard for a small model trained from scratch. Run a pilot on SICK before building more. Compare CASPr with its own variants, and do not promise scores close to large pretrained models.
- SICK is small: about 4,400 training pairs. Fits the data-efficiency claim, but results will be noisy, so use more seeds.
- NLI datasets can contain shortcuts. Always report a baseline that sees only the hypothesis.
- Keep all translations of one sentence in the same split.

**Resources per language:** The original WordNet is English only. Open Dutch WordNet and the French WOLF share its concepts. UniMorph 3.0 covers English, French and German inflection, but its paper doesn't mention Dutch. Universal Dependencies has all four: Dutch 306,503 words, English 620,509, French 1,157,171, German 3,753,947 (version 2.5).

**Word pairs (Settled, 25 December 2026):** Wordnet and ConceptNet together. How they are combined is a proposal: Wordnet gives the meanings and what is broader, ConceptNet gives most of the Dutch words (`specs/data/lexicon.md`). German needs another source, because its wordnet lacks words such as "Hund".

**Open:** SICK or MultiNLI as main training set, French and German NLI training data, and the licences of SIB-200 and Breaking NLI.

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
- **SIB-200** has the same sentences in 205 languages, with topic labels. It is small, so it suits adding languages in C. Size per language and licence: to check.
- **MASSIVE and SIB-200 are parallel**, so both also give translation pairs for every combination of these languages.
- MASSIVE's list of languages is from the earlier notes and general knowledge, not checked again today. The same holds for the exact XNLI list.

### From claims to runs (proposal, 25 December 2026)

**Starting point (Settled):** the deadline is loose, and compute should not decide what the thesis says. The question is what each claim needs to be convincing. Not every ablation gets the full treatment, and then the text says so.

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
| Placeholders | Templates against filled-in examples. Redacted text with and without types | Medium | 24 |

How the numbers come about: 3 versions x 4 amounts x 5 seeds x 2 tasks = 120. 2 baselines x 4 x 5 = 40. 6 parts x 2 amounts x 3 seeds x 2 tasks = 72. (5 + 1 + 5) x 3 = 33. 3 x 2 = 6. 2 x 3 = 6. 3 things x 4 amounts x 4 ways x 4 to 5 seeds = about 200. 3 ways x 2 tasks x 3 seeds = 18. 4 conditions x 2 amounts x 3 seeds = 24.

**Rules that keep short runs honest**
1. Compare only runs that had the same training. Never a short one with a long one.
2. Before relying on short runs, check once that they rank two versions the same way as long runs do.
3. Leave out one part at a time from the full model. Don't try all combinations.
4. Show every seed, not only the mean.
5. A headline claim never rests on a short run.
6. Write down beforehand which depth an experiment gets, so that it doesn't depend on the result.

**Order**

| Step | What | Why here |
|---|---|---|
| 1 | First runs on SICK (`experiments/sick.toml`), first alone, then with word pairs, then with features. Goal: clearly above 74.5% | Shows whether the task is learnable at this size |
| 2 | Our merge against R-GCN | Everything after it uses the winner |
| 3 | RQ1, full | The heart of the thesis |
| 4 | RQ3 and RQ4 | They reuse the models of step 3 |
| 5 | RQ2 and generation | Largest runs |
| 6 | Placeholders and the short ablations | They support, and don't carry a claim |

- After step 4 there is a complete thesis with a smaller scope. Steps 5 and 6 make it stronger.
- Sections 4 to 6 can be written along the way.

### First look at SICK (25 December 2026)
On a processor without a graphics card, so short: a model of 1.2M parameters, characters and segments only, no features, one seed. Accuracy on test in %:

| What | Official split | Split by sentence |
|---|---|---|
| Always the most common label | 56.9 | 56.5 |
| Pilot model, second sentence only, 14 rounds | 57.8 | |
| Pilot model, both sentences, 12 rounds, best round on development | 58.8 | |
| Library model (`caspr.experiments`), both sentences, 12 rounds, weights at the end | 58.0 | 60.3 |
| **Counting shared words and negations, no neural network** | 74.5 (Dutch 73.8) | 74.5 (Dutch 73.3) |

- **We use the split by sentence (Settled, 25 December).** A sentence is only in one split. In the official one, 4,787 of the 4,906 test pairs have a sentence that is also in training. Ours has 4,442 pairs for training, 493 for development and 4,905 for testing, and no pair is left out. How: `specs/data/sick.md`.
- **What it costs:** scores from other papers are on the official test pairs, so they can't be compared directly with ours. The bar stays about the same: over ten random splits of this kind, word overlap gets 74.3 to 76.0.
- The pilot was a throwaway model, and is deleted now that the library can do the same.
- The model and the loss work: it learns 64 pairs by heart, with 100% on those pairs after 40 rounds.
- On all of SICK it had only just started to learn when the run stopped. This says nothing yet about where it ends. A longer run on the laptop has to show that.
- **The bar is 74.5%, not 56.5%.** Most of SICK can be solved by comparing words. A result below that shows nothing about inference. Always report this reference.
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

## 8. Design checks (Settled as part of the paper and the code)

Small tests that decide how one part of the model works. In the paper: one sentence with the result where Section 3 makes the choice, and the tables in an appendix.

**Rules**
- They show that a mechanism works on made-up data. They never support a claim about language, or a research question.
- Write down the options first, and what result would change the choice.
- Include a control that should fail.
- If an option loses, check whether it only needs more training.
- Report what the test favors.
- Each check becomes a test that passes if the design idea holds (Settled as an idea, 25 December). See the implementation doc, 8.7.

**Where a check fits:** positions (done), query (done), merging key, value and features (done), negation (done), feature dropout (done, rates open), length of placeholders (done), whether spans must be declared (done), distance and margin.

### 8.1 Positions (22 December 2026, `positions.py`)
Made-up text of 60 characters, with phrases (with gaps between them), segments and placeholders in one sequence, in random array order. Two layers, 750 steps, two seeds. Accuracy in %, as seed 1 / seed 2:

| Position used | Which phrase am I in | Which segment am I in | Next character | Character after a placeholder |
|---|---|---|---|---|
| Start and end | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| Start only | 80 / 79 | 100 / 100 | 100 / 100 | 100 / 100 |
| Middle only | 78 / 78 | 97 / 97 | 100 / 100 | 100 / 100 |
| None | 49 / 50 | 45 / 45 | 8 / 9 | 11 / 10 |

- With texts of 100 characters, never seen in training and with longer phrases, start and end drops to 86 / 85 on phrases and 99 / 94 on segments. So train on varied lengths.
- It shows the mechanism works. It says nothing about real language.
- Placeholders had a length of 0 here. Section 8.5 replaces that choice.

### 8.2 How the task and the anchor form a query (22 December 2026, `query.py`)
The same kind of text. The encoder runs once and doesn't see the question. A query asks one of five questions about a character, phrase or segment: its phrase label, its segment label, its first character, its last character, or the character after it. Accuracy in %, mean over the five questions and two seeds:

| Query | 100 steps | 400 steps | 2,000 steps | New question |
|---|---|---|---|---|
| Task, placed at the anchor's start and end | 95 | 100 | - | 100 |
| Both: task mixed with the anchor's vector, and placed | 70 | 100 | - | 100 |
| Task and anchor's vector through a linear layer | 38 | 83 | 100 | 9, and 6 after 2,000 steps |
| Task plus the anchor's vector | 31 | 76 | - | 6 |
| Control: task only, no anchor | - | 25 | - | 9 |

- **New question:** after training, the encoder is frozen, and the model learns "which character comes before it?" in 150 steps. Only the task token and the projection are trained. Guessing gives 5.
- Training only the new task token wasn't enough for any version (at most 16).
- The placed query also answers questions about intervals that no token in the input declares (100 after 400 steps).
- **What the test favors:** all questions are about places in the text, which suits placed queries. The versions without a place also have no positions in the cross-attention.
- **Not measured:** whether learning the new question hurts the old ones. That is experiment C.

### 8.3 How key, value and features merge (22 December 2026, `fusion.py`)
Made-up "languages" with three features each (family, script, order) and a signature of their own. A text shows symbols of both. The nearest of 38 label vectors is the answer. Eight labels never occur in training and are described by features only, in new combinations. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Merge | Known labels | New labels | New labels, value hidden in 30% of training | Structure before training |
|---|---|---|---|---|
| Weighted sum | 98 | 66 (54-73) | 80 (76-86) | 0.62 |
| Gate | 98 | 53 (46-60) | 81 (79-85) | 0.22 |
| Attention over features | 98 | 48 (40-53) | 81 (79-84) | 0.18 |
| Small network | 98 | 66 (59-71) | 74 (71-80) | 0.12 |
| Control: no features | 98 | 0 | - | 0 |

- **Structure before training:** rank correlation between the number of shared features and the similarity of two label vectors.
- **Twins**, labels with identical features, stay apart in every version (96 to 97).
- **A new label with a random value of its own** instead of none, with hiding: sum 52, gate 54, attention 25, network 59. Without hiding: sum 30, gate 7, attention 2, network 29.
- **Declared weights:** moving weight from one feature to another moves the vector the right way in every step for sum, gate and attention. For the network it is about chance (47).
- **What the test favors:** the texts are made by adding up features, which suits a sum. It has no feature combinations with a meaning of their own.
- **Correction made on the way:** attention first started from random weights while the gate didn't. The table has the fair version.

### 8.4 How a role reaches the vector (22 December 2026, `roles.py`)
Labels are pairs such as (source French, target Dutch), merged with the sum. A quarter of the 56 pairs never occurs in training. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Role | Known pairs | New pairs |
|---|---|---|
| Ignored (control) | 57 | 20 (13-30) |
| Added as a vector | 56 | 23 (16-33) |
| One gate per role, nothing else | 95 | 71 (68-74) |
| One gate per number in the vector, per role | 98 | 88 (86-89) |
| Multiplied, number by number, without limits | 98 | 91 (90-92) |
| Rotation per role | 98 | 93 (92-93) |
| Rotation and a gate per role | 98 | 93 (92-94) |
| Matrix per role | 98 | 95 (95-95) |

Ignoring or adding the role gives a pair and its reverse the same vector, so the model can't tell them apart.

### 8.5 How long a placeholder should be (22 December 2026, `placeholders.py`)
A made-up text is a row of six items, either filler words or slots that hold a word of some category. Half of the items follow each other without a space. The questions "which category is the slot before / after this one?" are only trained on templates, where slots are placeholders. Real text is only trained with other questions. The test asks the before / after questions about real text, with words of 2 to 12 characters (7 on average). 500 steps, three seeds, accuracy in %, guessing 12.5, lowest and highest in brackets:

| Length of the placeholder | On templates | On real text | Only short words (2 to 4) | Only long words (10 to 12) |
|---|---|---|---|---|
| 0 | 63 | 33 (28-36) | 28 | 31 |
| 1 | 98 | 29 (22-39) | 37 | 19 |
| Average (7) | 100 | 81 (78-84) | 44 (42-46) | 90 (86-95) |
| Drawn from the lengths of real words | 99 | 85 (72-94) | 72 (62-78) | 81 (66-91) |
| Control: trained on real text directly | 99 | 99 | 94 | 98 |

- **Length 0** loses the order of neighbors. With a space between all items it does work on templates (96), but not on real text (33).
- **Length 1** keeps the order, but real words then lie further apart than anything seen in training.
- Average and drawn are too close to call overall, and the drawn length varies a lot between seeds.
- **What the test favors:** the drawn lengths come from exactly the lengths used in the test. In real data the two will differ.
- **The gap to the control stays** (85 against 99). So mixing in some real examples remains useful.

### 8.6 Many features on one token (22 December 2026, `feature_count.py`)
Same setup as 8.3 with the weighted sum and values hidden in 30% of training, now with more features per label and slightly longer texts. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Features per label | Twins, any version | New, summed | New, divided by the root of the number | New, averaged |
|---|---|---|---|---|
| 3 | 99 | 88 (83-92) | 87 (82-92) | 88 (85-93) |
| 8 | 99 | 37 (21-54) | 42 (28-56) | 47 (34-63) |
| 16 | 99 | 10 (4-19) | 14 (7-25) | 20 (14-31) |

- **The question was** whether a token's own value drowns among many features. It doesn't: twins, labels with identical features, stay apart.
- **The drop for new labels** is at least partly made by the test. The same amount of text is spread over more features, so each one shows up less often. Don't read it as "more features are worse".
- Averaging looks slightly better with many features, but the ranges overlap.

### 8.7 Groups by role and key, with a gate per group (22 December 2026, `groups.py`)
Made-up "languages" with five groups of features: has family, has script, has founder, similar_to one to four languages, borrows_from one to four languages. 48 known labels and 8 new ones, described by features only. In one world all groups show up equally in the texts. In the other, family shows up a lot, script and similar_to a little, founder and borrows_from never. Accuracy in % on new labels, mean of five seeds, lowest and highest in brackets. Known labels are at 96 to 100 everywhere.

| Merge | All groups matter equally | Some groups don't matter |
|---|---|---|
| Weighted sum of all features | 70 (56-82) | 30 (13-39) |
| One gate over all features (earlier design) | 70 (56-81) | 29 (13-38) |
| Groups, averaged, no gate | 84 (78-92) | 39 (33-48) |
| **Groups, averaged, gate per group that sees the kinds** | 84 (77-91) | 58 (50-63) |
| The same, gate also sees values and content | 83 (75-92) | 59 (54-65) |
| The same, a gate for every number in the vector | 85 (79-92) | 53 (44-65) |

- **A new label with a random value of its own:** 16 for the sum, 46 for the gate that sees kinds (some groups don't matter).
- **Gate values, some groups don't matter:** family 0.70, script 0.68, founder 0.58, similar_to 0.92, borrows_from 0.16. Founder should be close to zero and isn't.
- **All versions hid a label's own value in 30% of the steps.** Dropout is now future work, so 8.15 repeats the main comparison without it. Use those numbers in the appendix.
- **It replaces the conclusion of 8.3.** There every group had exactly one feature and all mattered equally, so grouping and gating had nothing to gain.
- **What the test favors:** relevance is set per group in the made-up texts, which is exactly what a gate per group can learn. And there is only one task, so the gate never has to compromise.

### 8.8 How key and value form the identity (23 December 2026, `identity.py`)
Three label sets (languages, nationalities, topics), each with its own table of values, 20 known and 6 new labels per set, three features per label. A text shows one label from every set, and the question asks for one of them, using the key's own vector. Accuracy in %, mean of five seeds, lowest and highest in brackets:

| Identity | Known, own set | New, own set | New, compared with all three sets |
|---|---|---|---|
| Key + value | 97 | 68 (65-73) | 66 (64-71) |
| Value only | 97 | 68 (64-74) | 67 (63-74) |
| Value, with the key as a gated feature | 97 | 68 (64-73) | 67 (64-71) |
| Half key, half value | 97 | 69 (64-74) | 68 (64-74) |
| Small network | 97 | 69 (64-75) | 68 (64-74) |

- **No difference.** The choice can be made on simplicity.
- **Limit:** every label had three features that only occur in its own set, so the features already tell which set it belongs to.

**The same without any features** (`identity.py nofeatures`), known labels only, because nothing is known about a new label:

| Identity | Own set | Compared with all three sets, never trained |
|---|---|---|
| Key + value | 98 | 64 (56-75) |
| Value, with the key as a gated feature | 98 | 87 (84-91) |
| Value only | 98 | 92 (90-93) |
| Half key, half value | 97 | 95 (93-96) |
| Small network | 97 | 97 (96-97) |

- Tokens work without features: within their own set all versions are equal.
- The plain sum is the weakest once labels of different sets are compared. In CASPr a task normally names its set, so this is a safety margin and not a daily case.

### 8.9 How many levels of features (23 December 2026, `depth.py`)
56 made-up languages. A language has a family and a script, and is similar to two others of its family, so there are loops. A family is part of a branch and has a sound type. Eight new languages belong to families that never occur in training. Accuracy in %, mean of five seeds, lowest and highest in brackets, guessing 2:

| Levels | Known languages | New languages in a new family |
|---|---|---|
| 0, no features | 97 | 2 (1-4) |
| 1 | 97 | 20 (12-31) |
| 2 | 97 | 86 (79-92) |
| 3 | 97 | 87 (80-93) |
| 4 | 97 | 87 (79-92) |
| 6 | 97 | 88 (80-93) |

- **Loops are harmless,** and tokens don't become more alike with more levels, a known risk in graph networks. A likely reason is that every level adds the token's own identity again.
- **What the test favors:** what tells a new family apart sits exactly two steps away, so one level can't succeed by design.

### 8.10 Do features matter less with more data? (23 December 2026, `amount.py`)
The made-up languages of 8.3, 30 known labels with three features each, and a fixed number of training texts per label. Accuracy in % on new texts for known labels, mean of five seeds, lowest and highest in brackets, guessing 3:

| Texts per label | With features | Without |
|---|---|---|
| 1 | 55 (52-60) | 38 (34-45) |
| 3 | 78 (73-81) | 71 (69-73) |
| 10 | 91 (91-92) | 90 (89-90) |
| 30 | 96 (96-96) | 95 (95-96) |
| 100 | 97 (97-98) | 97 (97-97) |
| 1,000 | 98 (98-98) | 98 (98-98) |

- Features help when data is scarce, and stop mattering for known labels when there is enough.
- This is the pattern that experiment A should look for in real language. It is not evidence for it: the texts were made so that features carry real information.

### 8.11 Group gate, number gate, or a standard graph network (23 December 2026, `groups.py`)
The setup of 8.7, now with fewer and more known labels, and with R-GCN as an alternative (one matrix per kind of group, one for the token itself, no gates). Accuracy in % on eight new labels, mean of five seeds, lowest and highest in brackets:

| Merge | Some groups don't matter, 16 known labels | 48 | 150 | All groups matter, 48 |
|---|---|---|---|---|
| Group gate | 33 (18-52) | 59 (52-63) | 58 (55-60) | 84 (77-91) |
| Number gate | 31 (18-52) | 53 (44-65) | 58 (54-62) | 85 (79-92) |
| Number gate, separate row per kind of group | 29 (16-55) | 43 (37-54) | 51 (48-55) | 84 (78-91) |
| R-GCN | 35 (24-62) | 52 (45-63) | 56 (53-63) | 88 (82-91) |

Without rotation, 48 known labels:

| Merge | Some groups don't matter | All groups matter |
|---|---|---|
| Group gate | 57 (51-62) | 82 (72-92) |
| Number gate | 53 (43-64) | 86 (80-91) |

- Group gate, number gate and R-GCN can't be told apart here. The ranges overlap in every column.
- Computing gates from the kinds is better than learning a separate row for every kind of group.
- Rotation makes no difference in this test. It did in 8.4, where only the role tells two features apart.
- With 150 known labels there are more labels to confuse a new one with, so compare within a column, not between columns.

### 8.12 Is "not" needed in a question? (23 December 2026, `negation.py`)
Twenty labels. Each made-up text has equally strong evidence for the right label X and a wrong one, Z. The task token carries hints. Accuracy in %, mean of five seeds, lowest and highest in brackets. "Never excluded before" means that the label appears as Z in training texts, but no hint ever excluded it.

| Hint | Minus sign | A "not" role with its own gates | A "not" role that rotates |
|---|---|---|---|
| None | 49 | 48 | 49 |
| X or Y | 100 | 100 | 100 |
| X or Y, and not Z | 100 | 100 | 100 |
| Not Z | 99 | 99 | 99 |
| Not Z, never excluded before | 99 (99-99) | 68 (59-78) | 60 (40-73) |
| All nineteen others | 99 | 99 | 99 |

- **No hint, but Z removed from the possible answers:** 99.
- **"Not Z" adds nothing to "X or Y".** It helps only when nothing positive is known, and then there are two ways without negation: list all others, or remove Z.
- **Why the minus carries over:** it is the exact opposite of a positive hint, so what the model learns about one also holds for the other. A minus is a rotation by 180 degrees, but a model that has to learn the angle doesn't find that by itself.
- A minus plus a separate learned "something is excluded" vector did the same as a minus.
- **Correction made on the way:** in a first version, the held-out labels never appeared as wrong answers in training, which taught the model to always pick them.
- **What the test favors:** the hints are always true, and the list of labels is closed.
- **For the steering experiments (D):** always include "remove the label from the list" as a baseline for excluding.

### 8.13 Dropping groups of features during training (25 December 2026, `dropout.py`)
The made-up languages of 8.7 with the number gate, 48 known and 8 new labels, five groups of features. *Drop* leaves out each group of each label with the given chance per step. *Hide* leaves out the label's own value. Accuracy in %, mean of five seeds, lowest and highest in brackets, all groups matter:

| Hide | Drop | Known, 2 of 5 groups missing | Known, no features | New | New, 2 groups missing |
|---|---|---|---|---|---|
| 0 | 0 | 89 (87-92) | 78 (74-85) | 75 (65-81) | 38 (25-48) |
| 0 | 10% | 99 (99-100) | 99 (99-100) | 30 (19-36) | 12 (9-15) |
| 0 | 30% | 100 (100-100) | 100 (100-100) | 1 (0-2) | 0 (0-0) |
| 30% | 0 | 83 (81-85) | 64 (60-72) | 84 (78-92) | 47 (39-62) |
| 30% | 10% | 98 (96-98) | 99 (98-99) | 73 (58-84) | 48 (37-60) |
| 30% | 30% | 99 (99-100) | 100 (100-100) | 67 (61-74) | 50 (38-58) |
| 50% | 10% | 97 (96-98) | 97 (97-98) | 72 (55-80) | 48 (36-59) |

- Known labels with all features are at 100 everywhere.
- Group dropout does what it should for known labels. Without hiding, the model learns to rely on the name alone.
- Where some groups don't matter, the same pattern: new labels 46 without either, 0 with 30% group dropout, 52 with 30% hiding, 20 with both.
- **Limit:** labels only. Dropout on the features of input tokens was not tested.

### 8.14 Sentiment as one feature on a scale (25 December 2026, `spectrum.py`)
Made-up texts mix positive and negative symbols. Five possible labels: -1, -0.5, 0, 0.5, 1. Training only has -1, 0 and 1, and the test has all five. Accuracy in %, mean of ten seeds:

| Labels described by | Overall, 3 / 30 / 300 texts per label | The two new labels |
|---|---|---|
| Their own names | 48 / 60 / 61 | 2 / 4 / 3 |
| Two features, positive and negative (0 to 1) | 50 / 64 / 64 | 2 / 11 / 9 |
| One feature from -1 to 1, on the whole vector | 62 / 71 / 74 | 60 / 73 / 59 |
| One feature from -1 to 1, on the value half only | 70 / 83 / 75 | 63 / 77 / 50 |

- One scale places labels it has never seen, and its mistakes are smaller (average distance 0.09 to 0.20, against 0.18 to 0.33).
- **The price:** on the three known labels it is less accurate (87 against 98 to 99 with 30 texts per label), because it now also considers the labels in between. The other two hardly ever choose those.
- New labels vary a lot between seeds (43 to 81 for the best version, lower with 300 texts).
- **What the test favors:** the made-up sentiment really is one straight scale. Real sentiment can be mixed.
- **Candidate for a real experiment:** train on very negative, neutral and very positive reviews, test on the ones in between.

### 8.15 The merge without any dropout (25 December 2026, `groups.py ... hide=0 norotation=1`)
Same as 8.7 and 8.11, but a label's own value is never hidden, and roles don't rotate. This is the design as it stands. Accuracy in % on new labels, mean of five seeds, lowest and highest in brackets. Known labels are at 97 to 100.

| Merge | All groups matter | Some groups don't matter |
|---|---|---|
| Weighted sum of all features | 60 (53-74) | 24 (12-33) |
| Groups, averaged, no gate | 73 (63-80) | 32 (21-39) |
| **Groups, averaged, number gate (our design)** | 77 (68-84) | 47 (32-61) |
| R-GCN | 85 (83-88) | 52 (39-64) |

- The order of the options is the same as before: grouping helps, gates help more when some groups are useless.
- R-GCN is slightly ahead here, and less sensitive to the seed. With hidden values the two were equal (8.11). A possible reason is that its matrix also transforms the token's own identity. Not tested.
- So the reason to prefer our merge is that it is simple and can be followed, not that it scores higher.

### 8.16 Do words have to be declared? (25 December 2026, `spans.py`)
A made-up text is eight words from a lexicon of 60. Every word belongs to one of eight categories. A question is placed on a word and asks for its category or that of the next word, or on two words together and asks for the category of the second. Accuracy in %, mean of the three questions and three seeds, guessing 12.5:

| What the encoder gets | 50 steps | 100 steps | 150 steps | No spaces, 100 steps | No spaces, 300 steps |
|---|---|---|---|---|---|
| Characters only | 31 | 91 | 100 | 88 | 100 |
| Plus a token per word that says nothing | 29 | 89 | 100 | 86 | 100 |
| Plus a token per word with its category (control) | 100 | 100 | 100 | 100 | 100 |

- Declaring where words are, without saying anything about them, makes no difference. Seeds differ by up to 20 points at 100 steps, far more than the two versions do.
- Declaring something about them does, here trivially so, because the feature is the answer.
- **Limit:** short texts and a small, fixed lexicon. In real language, marking where words start does help models that read characters (Gigant et al., 2026). Worth one extra run in experiment A.

### 8.17 How characters are produced (25 December 2026, `generate.py`)
A made-up text is a row of words from a lexicon of 40. Every word has two correct translations, and training uses either one at random. Trained on texts of 1 to 6 words, 3,000 steps. Share of words translated correctly, in %. **One seed so far, so these numbers are preliminary.** Not urgent: the choice of strategy is made on real data.

| Way of producing | 1 word | 3 words | 6 words | 9 words (longer than trained) |
|---|---|---|---|---|
| All at once | 25 | 4 | 0 | 0 |
| In rounds, 10 rounds | 46 | 34 | 19 | 1 |
| In rounds, as many as there are characters | 90 | 80 | 56 | 1 |
| **One character at a time** | 100 | 100 | 99 | 3 |
| Control: all at once, only one correct translation | 100 | 97 | 58 | 0 |
| Control: 10 rounds, only one correct translation | 100 | 81 | 58 | 1 |
| Control: many rounds, only one correct translation | 100 | 100 | 95 | 1 |

- The control shows why all at once fails: with a single correct translation it works for short texts. With two, it mixes them.
- None of the options handles texts longer than those in training.
- The first version of this check was unfair to the first two options, because it asked fewer questions in the test than in training. The numbers above are from the corrected version. One at a time was measured before the correction, which does not affect it, because it never sees later questions.
- **Limit:** made-up words, a fixed lexicon, and a standard loss (cross-entropy) instead of our distance loss.
- **Still to run:** two more seeds.

### 8.18 Can two expectations be combined? (25 December 2026, `combine.py`)
Four made-up languages, 40 concepts, and a plural ending per language. The model learns to translate, and to make plurals within a language. The test asks for a translation and a plural in one question, for words it has seen. Whole words right in %, mean of three seeds, lowest and highest in brackets:

| Asked | Result |
|---|---|
| Translation only | 100 |
| Plural only | 100 |
| Both in one question, never trained together | 2 (0-4) |
| First the translation, then the plural of the result | 100 |

- Expectations do not combine by themselves. Asking in two steps does.
- **Still to run:** the version in which both are trained together for three languages, and tested on the fourth.

### 8.19 Adaptive mixing of tasks (25 December 2026, `sampling.py`)
Twelve made-up tasks share a small network: six easy ones, four hard ones (the label depends on a combination of three inputs), and two in which 80% of the training labels are random. Every 50 steps, the same 64 held-out examples per task go through the model, and the mix is updated. Every task keeps at least a third of an equal share. 5,000 steps, five seeds. Accuracy at the end in %, lowest and highest in brackets:

| How often a task is drawn depends on | Easy | Hard | Noisy | Share of the batches for hard tasks |
|---|---|---|---|---|
| Nothing: all equally often | 100 | 59 (45-79) | 71 (63-77) | 33% |
| How far the projections moved | 100 | 57 (43-77) | 69 (61-77) | 34% |
| The same, with differences made larger | 100 | 61 (44-83) | 61 (55-70) | 39% |
| **How many answers changed** | 100 | 85 (58-100) | 89 (74-99) | 51% |
| How many answers are wrong | 100 | 85 (51-100) | 94 (89-100) | 48% |
| Movement times wrong answers | 100 | 86 (62-100) | 88 (83-98) | 48% |

- **Movement of the projections doesn't work.** Solved tasks keep moving as well, because the shared network changes under them. So the mix hardly differs from equal.
- **Changing answers do work,** as well as counting errors, and without needing labels.
- **No task got worse.** The easy tasks stay at 100% with a third of the batches they had.
- Tasks with bad labels get a large share (31 to 34%), because their answers never settle. Here that did no harm, but it can be wasteful.
- **Limits:** the ranges of the hard tasks overlap between versions. Easy tasks were solved within 100 steps. A task that is stuck at a wrong but stable answer did not occur, while the literature says it does (Swayamdipta et al., 2020).
