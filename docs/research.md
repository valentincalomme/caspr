# CASPr research

Master's thesis, organised by paper section. Each section has the points to make, then what is missing.

Labels: **Settled**, **Open**, **Revisit** (a reason to look again), **Parked**. Only Valentin settles things. State as of 25 December 2026. What happens next is in `docs/status.md`.

| Section | Enough to discuss? | Blocked by |
|---|---|---|
| 1. Introduction | Yes, draft 13: small changes to the accepted draft 11 | Nothing |
| 2. Related work | Draft 13, after a wider search | Your comments |
| 3. CASPr | Draft 6, with twelve figures | Your comments |
| 4. Experimental setup | Yes, main choices made | A first long run |
| 5. Results | Only the shape | Running experiments |
| 6. Conclusions | Only the shape | Results |
| 7. Future work | Yes | Nothing |

## 1. Introduction

Text: see `paper/1-introduction.md`.

**Storyline**
1. An anecdote, not a criticism of the field: years ago, improving a French chatbot model did nothing for the Dutch or German one. It raised the question: what if a model could learn a concept once, in one language, and apply it efficiently in others, as a multilingual speaker can?
2. The field has moved on. Large multilingual models do transfer, mostly through scale. The open question is how much can be reached by stating relations explicitly.
3. Much of that is already known: scripts, language families, word relations, label meanings. There is also a practical need for small, tunable models next to LLMs (see Positioning).
4. Claim: representing structure, targets and task/language relationships explicitly reduces reliance on data volume and model size. "Explicitness over scale."
5. Existing models also fit every task into one shape by convention: a separator token between two texts, a prefix for the task, a head for the labels. What each convention means has to be learned, often again for each task.
6. CASPr models a task with intent. Each part says what it is: this text is the premise, this is the question being asked, these are the possible answers. Classification, tagging, multi-input and generation tasks all use the same formalism.
7. So there is less ad hoc convention to learn, and what is learned can be reused.
   - This is conditional. Explicit knowledge helps most where data is scarce or absent, and by relating the new to the known. That is where small models and new languages live.
8. Because everything is declared, predictions can also be steered: by changing features, and by choosing which questions are asked together.

**Keep precise**
- The multilingual speaker is an image that motivates the question. Do not claim that CASPr works like the brain.
- Never say that current models cannot transfer between languages. They can, but incompletely (see references).
- Say "less to learn", not "nothing to learn". The embedding of `segment:premise` is also learned. The gain is that it is named, reused across tasks, and combines with other features. A separator only marks a boundary.
- Steering through features is direct: you declare something. Steering through attention between queries is indirect: you choose the questions, the model learned how they influence each other.

**The claim (Settled)**
- Explicit knowledge helps most where data is scarce or absent, and by relating the new to the known. That is where CASPr should be useful.
- Prefer a small claim that can be defended over a big one that needs excuses.

**Positioning (Settled)**
- CASPr does not claim to beat frontier models.
- LLMs increase the need for models that are general, fast, efficient and tunable. Synthetic data, LLM-as-a-judge and rich evaluation all need many cheap, repeatable judgements.
- Such a model can be tuned to one's own data, trained from scratch if needed, and run locally.
- Data, synthetic or not, has to be triaged, validated and labelled. CASPr helps with niche tasks that do not fit the generation paradigm. It may also generate some of the data itself, within what the design supports.
- CASPr is about explicit and rich data, not only about size. Fine-tuning a small pretrained model gives up most of that design.

**To defend:** parts of the design can be put on top of a pretrained encoder. SetFit already does distance-based learning that way. Labels and words in one space is not new either (LEAM, 2018; GILE, 2019). What sets CASPr apart is that inputs, tasks and labels are described by the same declared, typed features. Build the argument on that. Baselines to include: a fine-tuned small encoder, and possibly GLiNER2, which already covers several tasks with one small model and a schema.

**Research questions (Settled)**
- RQ1, explicitness: to what extent does the token formalism reduce the data and compute needed to reach a given level of performance, compared to simpler alternatives, and which parts are responsible?
- RQ2, sharing: how do tasks and languages help or hurt each other when they are learned together?
- RQ3, adaptation: starting from zero examples, how much data does a new task or language require, and can it be added without hurting existing ones?
- RQ4, steering: to what extent can predictions be steered in a predictable way by changing declared features, without retraining?

RQ2 is about gains as well as harm: how much do different signals help each other?

Steering is a core feature to show (**Settled**). The wording above is that of the introduction, and the wording of RQ4 is final.

Tuning and zero-shot belong together (**Settled**): zero-shot is the start of the adaptation curve.

**Contribution.** A unification of known techniques, not new components.

**Missing**
- A source for the cost of LLM judges at volume, if that argument is used.

**Running example (in use, not confirmed):** "a dog runs" entails "an animal runs". Section 3, the figures and the slides use it.

## 2. Related work

Text: see `paper/2-related-work.md`. It follows the same three gaps as the introduction: input, task, answer.

**Framing (Settled):** describe the closest work per area (input: Sennrich and Haddow, task: GLiNER2, answer: prototypical networks) and present CASPr as the approach that unifies them. Don't name one overall closest approach.

**Position:** each part has been described explicitly before, but in the papers found so far never with the same kind of features for all three. This rests on a limited search. Phrase it as "to our knowledge".

| Theme | Known work to cover | What CASPr does differently |
|---|---|---|
| Character and byte models | ByT5, CharacterBERT, Charformer, PIXEL, BLT | Adds explicit linguistic features to characters and words |
| Linguistic features in neural models | Subword n-grams, feature-rich tagging, morpheme-aware models for small data (BabyLM), rich character embeddings (2026) | Same feature mechanism for inputs, tasks and targets |
| Label embeddings and metric learning | Attribute-based prototypes (Snell et al., 2017, zero-shot variant; Lampert et al., 2009), LEAM, GILE, UniST, Augenstein et al. (2018), prototypical networks, SetFit, label tuning (Müller et al., 2022) | Labels are described by the same typed features as inputs and tasks. A shared space alone is not new |
| Explicit roles in the input | Segment embeddings, Instructional Segment Embedding, ASIDE | Roles are named, open-ended and combine with other features, instead of a fixed set of segment types |
| Small multi-task models with a schema | GLiNER, GLiNER2 | Features and relations between labels, not only label names. Trained from scratch |
| Ranking losses | Multi-class hinge, pairwise learning to rank | Tiered orderings supplied as linguistic knowledge |
| Declared language features | Scholivet et al. (2019), UDapter, MAD-G, LinguAlchemy, Hyper-X (learned, for tasks and languages) | A language is a token like any other, not a special case |
| Adding tasks later | Catastrophic forgetting, AdapterFusion, continual learning over 51 languages | Describe first, then tune only the new tokens |
| Multi-task and multilingual learning | Shared encoders, T5, mBERT, XLM-R | Tasks are tokens, so a new task adds no head |
| Lexical knowledge in NLI | Natural logic, WordNet relations in NLI models, HELP and MED | Relations are declared as ordinary features, and can be changed at inference |
| Pair classification | Paraphrase and translation detection, lexical relation classification | One input form and one mechanism for relations between words and between sentences |
| Recommender systems | LightFM (Kula, 2015): users and items as sums of feature embeddings, for new items without data | The same idea applied to text, tasks and labels, with nested and typed features |
| Templates and redaction | Delexicalised text, entity masking, typed entity markers, template-based data generation | The slot's type is a shared symbol, also used as feature and label |
| Steering at inference | Prompting, prompt ensembles, test-time augmentation, correction for class priors | Steering through typed features, inside the same formalism |
| Curriculum and task sampling | Curriculum learning, competence-based curricula | Mixing is adaptive, for speed only (3.7). Warning: in decaNLP, easy tasks first was the worst order |

**Missing**
- Your own reading of the closest papers: Chen et al. (2018), UDapter, UniST, label tuning and GLiNER2. Findings are in `literature/reading-notes.md`.
- An answer to two objections: features may only act as a name tag (Scholivet et al., 2019), and sharing may help less with little data and small models (Standley et al., 2020). Experiments A and B now test both.
- Prior work on queries that attend to each other, outside dialogue systems. Object detection does this (DETR).

## 3. CASPr

How the design works is explained in `paper/3-caspr.md`. This section only has what the paper doesn't say: what was decided, what was rejected and why, and what is still open. Numbers such as 8.7 refer to `docs/design-checks.md`.

### 3.1 Token formalism (Settled)
Paper: 3.1 and 3.2, with the equations in 3.2.1 to 3.2.3 and the worked example in 3.2.5.

**Settled**
- A token is a node: key, value, features, optional start and end. A feature is an edge: a role, a polarity, a weight, and a token.
- **Identity:** half key, half value. It has to work without any features. A value is looked up under its key, a key under the reserved key `concept`, so `language:dutch` and `concept:language` share the symbol "language".
- **Merge (changed by Valentin on 26 December):** group features by role and key, average each group by weight. Then take a weighted average of the token itself and its groups, with a gate per number as the weight, and apply a tanh. `t = tanh((h x + sum(g a)) / (h + sum(g)))`, where h is the gate of the token itself.
- **Why, in Valentin's words turned into requirements:** none or many features should give vectors of a similar length, every number lies between -1 and 1 so that the whole space is used, a token that equals the combined value of its features doesn't change, and gates pick the important parts of each feature. Before, gated groups were added to the token and the sum was scaled to length 1. See 8.20.
- **The price, accepted with it:** shares compete, which was the reason to reject attention. It happens per number and per group, so many similar features still count as one group.
- **The gate sees only the kinds:** the token's key, the role and the feature's key.
- **Polarity (-1 to 1) and weight (0 or more) are separate.** With one number, a lone 0.2 would equal 1.0, and +0.8 with -0.8 would divide by zero.
- **Polarity only multiplies the value half.** Otherwise -1 also flips the key half. It also separates "known to be neutral" (0) from "nothing declared". A layer that changes the size must therefore come after the merge.
- **Similarity is a weight (25 December).** A place on the feature's own scale is a polarity, a comparison with other features is a weight. The consequence to live with: weights can't say "not much like any of them". If the degree itself matters, it is a polarity. The same holds for `expects`.
- **Something new gets a learned "unknown" value (25 December).** Every key has one, with its own slot in the embedding table: an unknown language, an unknown character. It is the average of the known values: "unknown language" is the average of French, Dutch and German. After the first training example with something new, such as Spanish, it gets its own slot, which starts there. No known value is ever replaced by the unknown one. Two unknown values are told apart by a fixed part of their own, so Spanish and Portuguese differ before either is known. The key and the features of a new token count as always, so there is always a prediction. Details are in `docs/implementation.md`, 8.9.
- **Features of features:** worked out in levels, so loops do no harm. One or two levels in practice, two is the maximum we use.
- **Our merge or R-GCN is decided by experiment.** At equal performance we keep our merge. If R-GCN is clearly more accurate on real tasks, we use it. See experiment A.
- Numbers need no embedding of their own: tasks that produce text have positions, not slot numbers (3.2).

**Why, from the design checks**

| Choice | Result on made-up data | Check |
|---|---|---|
| An average with a gate for the token, instead of adding and scaling to length 1 | New labels that are told apart: 32 against 18 when all groups matter, 19 against 9 when some don't. Ranges overlap | 8.20 |
| Groups and gates instead of a plain sum | New labels: 84 against 70 when all groups matter, 58 against 30 when some don't. One gate over all features did no better than the sum | 8.7 |
| A gate per number instead of per group | Equal at filtering useless groups (53 against 57, and 86 against 82, ranges overlap). Better at telling roles apart (88 against 71) | 8.7, 8.11, 8.4 |
| Gates that see kinds only | Seeing the values too makes no difference (59 against 58). A separate table per kind does worse (43 against 53) | 8.7, 8.11 |
| Half key, half value | All five ways reach 97 to 98 within one label set. Compared across sets: 95, against 64 for key + value. A small network gets 97, but has more to learn | 8.8 |
| Two levels | A new language in a new family: 20 with one level, 86 with two, 87 to 88 with more | 8.9 |
| Polarity on the value half | 83 against 71 with 30 texts per label, no difference with many | 8.14 |

R-GCN was equal with hidden values, and slightly better without: 85 against 77, and 52 against 47 (8.15). That was against the earlier merge, as are all rows above except the first.

**Rejected**
- **Adding everything:** some features drown out the rest. **Averaging without gates:** no filter. **Attention:** one weight per feature for its whole vector, and each feature gets weaker as more are added. **A network:** too opaque.
- **A group gate:** it makes the whole average stronger or weaker, and can't let one part through and hold back another. What it had going for it: it can be read as "how much does family count", and a gate per number can't.
- **Rotation per role.** Slightly better at telling roles apart (93 against 88, 8.4), but it is a second mechanism to explain, `similar_to` would need an exception, and leaving it out made no difference in 8.11.

**Future work (Settled)**
- **Feature dropout.** The architecture allows it, and it is not a choice to defend. No dropout of features in the main experiments. To take along (8.13): dropping groups makes the model robust to missing features, but makes it rely on names, so new labels collapse. Hiding a token's value now and then prevents that, but never do so for tokens without features.
- **Negation** as more than a sign.

**Negation is a negative polarity (Settled).** No separate role, and no claim about it. Don't present it as a contribution.
- **Main example:** sentiment as one feature, `sentiment:positive`, at -1, 0 and 1. A model trained on those three also placed -0.5 and 0.5: 50 to 77% right, against 0 to 11% with separate labels or two features (8.14).
- In a task, "it cannot be Z" adds nothing once "it could be X or Y" is declared. If only the exclusion is known, taking Z out of the candidates works as well (99 against 99, 8.12).
- If "not" is used, a plain minus is the best form for a label that was never excluded in training: 99, against 68 for a "not" role and 60 for a learned rotation.
- Only a negative polarity can say "probably not Z", such as -0.3. Not tested.
- Exceptions to something inherited (a penguin is a bird, but doesn't fly) are not tested, so possibly future work.
- Often absence can be a value of its own, such as `cases:none`.

**Opposites (Settled: be careful).** "Not hot" is not "cold", so an opposite is never a negative `similar_to`.
- What -1 means depends on the key, and the schema has to say so: the other end of a scale (`temperature:hot`), or absence (`grammar:cases`).
- "Not hot" and "not positive" are not points on a scale. Don't declare them as -1.
- Two opposites on one scale are linked through that scale, without an `antonym` link.
- **Not declared is not the same as 0.** Today both give the same vector, which means "unknown". "Certainly not" is -1.

**Roles: reuse ConceptNet where possible (Settled).** Few verbs and many keys: `has_property case:upper`, not `has_case upper`. What each role links, with examples, is in the paper, 3.1.2. Reviewed 25 December 2026:

| Role | From ConceptNet | Polarity | Status |
|---|---|---|---|
| `has_property` | HasProperty | -1 to 1 | Settled |
| `is_a`, also for verbs | IsA | -1 to 1 | Settled |
| `part_of` | PartOf | -1 to 1 | Settled |
| `similar_to`, same kind to same kind | SimilarTo | 0 to 1 only, never negative | Settled |
| `means`, word to concept, so no `synonym` is needed | ours | -1 to 1 | Settled |
| `expects`, task to its answer | ours | -1 to 1 | Settled |
| `antonym`, when the scale is not known | Antonym | 0 to 1 | Only if an experiment uses it |
| `form_of` | FormOf | 0 or 1 | Only if an experiment uses it |

- `similar_to` and `antonym` go both ways. The others have a direction.
- **A new verb** is needed when the same feature could be linked to the same token in two ways that mean different things. It has no learned gates yet, so it needs training examples.
- **Premise and hypothesis are not verbs (Settled).** They are the identity of a span, `segment:premise`.
- ConceptNet has more that we may need later: UsedFor, CapableOf, AtLocation, MadeOf, HasContext. It stores negation as separate relations, such as NotHasProperty (Speer et al., 2017, only the list of relations was checked).

**Watch out**
- **The gate can't depend on the task,** because the encoder runs once for all tasks. It learns what helps on average. The check had one task only. The v4 paper claimed otherwise.
- **Gates are not a measure of importance.** In 8.7 one useless group was almost closed (0.16), the other stayed half open (0.58). Don't use gate values as an explanation without testing it.
- **How the two halves connect:** "language" is the first half of `language:dutch` and the second half of `concept:language`. The projections inside attention can learn to link them. Not tested.

**When features matter (hypothesis, fits the claim).** For known labels their effect fades with data: 17 points with one example per label, 7 with three, 1 with ten, nothing from a hundred on (8.10). For labels never seen they stay essential. So experiment A reports results per amount of training data.

**Precedents**
- LightFM sums feature vectors (Kula, 2015).
- **R-GCN** (Schlichtkrull et al., 2018): one matrix per relation, in levels. **CompGCN** (Vashishth et al., 2020): combines each neighbor with a vector for the relation, the closest to our merge. They suggest rotation and did not test it. **RotatE** (Sun et al., 2019): a relation is a rotation.
- **What is different in CASPr:** the graph is small and declared by hand, the vectors serve as input, task and label in a text model, and polarity can be negative.

**Revisit:** two uses of "German" share a symbol but not always a vector, since a reference to German carries no features at the first level. Phrase the sharing claim at symbol level.

**Translation and other generation (Settled)**
- Translation is both a yes/no task about a pair and a generation task. The first is a cheap way to make training tasks, and doesn't replace the second.
- **Say what to produce with `expects`:** `number:plural`, `language:french`. The language of the source is a feature of the input text. `translates_from` and `translates_to` are dropped.
- **Length: no limit to words and short phrases.** Longer texts have to be shown too. Slower output is accepted: ByT5 is 1.5 to 2.6 times slower than mT5 on single words, 3.7 to 6.4 on summaries, up to 9.5 on sentence pairs.
- **How characters are produced: several strategies, to be compared.** One at a time, all at once, or in rounds. That CASPr allows all of them is worth emphasizing. The choice comes later, from evidence and the speed that is needed. First check: only one at a time is reliable when there are several correct answers (8.17). The library has all three since 28 December, and shows the same on made-up words (8.21).
- **Combining is not free.** A model that never saw two expectations together can't combine them (8.18). Train some combinations, or ask in two steps.

### 3.2 Input structure (Settled)
Paper: 3.3.1 and 3.3.2.

**Settled**
- **Characters are the only part that is always there.** Everything else is a span: any token with a start and an end. Segments are not a separate thing.
- **Every span has a value (25 December):** `segment:word`, `segment:text`, `segment:premise`. One key for all spans.
- **Spans are optional.** Declare one only when there is something to say about it, or when there are no characters. Declaring every word without saying anything about it changed nothing, declaring its category did (8.16).
- Spans may contain each other or overlap. There is no tree. They are declared in pre-processing, never invented by the model.
- What is said about a sentence reaches its characters through attention: in 8.1 every character found the label of its own segment.
- The version without explicit knowledge is the same model with nothing declared.
- **What is given up:** nothing guarantees that sentences are in order, don't overlap and cover the whole text. Where a task needs that, check it when the input is built.
- **Positions:** every input token has a segment, a start and an end, end exclusive. **Segments know that they don't continue each other, and that they still belong together (Valentin, 27 December).** **Settled (Valentin, 27 December): a number per segment.** The premise is segment 1 from 0 to 30, the hypothesis segment 2 from 0 to 25.
- Rotary attention, so token vectors stay unchanged. Three eighths of the dimensions follow the start, as many the end, and a quarter the number of the segment.
- Two tokens can share an interval, such as a one-letter word and its letter. The key tells them apart.
- Labels have no position. A task gets one when it is placed on a text (3.3). Neither enters the encoder.

**Rejected**
- **Adding a position vector** changes the token itself, and clashes with a space shared with labels, which have no position.
- **One number per token** loses the length of a span (8.1).
- **Restarting positions in every segment, and nothing else,** makes character 5 of both texts look like the same place.
- **Running on, and nothing else,** makes the last character of one text and the first of the next look like neighbors (Valentin, 27 December).

**Watch out:** the model can learn "first text = premise" and ignore the declared role. Experiment A should also shuffle the order of the segments.

**Precedent:** images use rotary positions with two axes, half of the dimensions each (Heo et al., 2024). We found no paper that uses start and end as the two axes, after one short search. Don't claim it as new.

**Why a number per segment (Settled by Valentin, 27 December).** Compared in design check 8.23, and still a setting of the model:

| Setting | How |
|---|---|
| Numbered, chosen | Every segment starts at 0. A quarter of the rotation follows the number of the segment. The whole input has number 0 |
| Related | Every segment starts at 0. Every head learns how much it prefers the same segment, an earlier one, a later one, or the whole input |
| Running on, as it was | One count over all segments. It can't compare the same place in two texts |

Numbered and related solved all three made-up tasks, and so did a random identity. The number is the simplest, keeps the order, and gives the same input the same answer every time. **Its limit:** a number that is higher than any in training is new to the model. Tested on five segments after training on two and three, and not on more.

**What a segment is (Valentin's idea, 27 December).** A segment has a name, such as `segment:premise`, or is just a text. The name says what it is, and is a token that covers the segment. The number keeps two segments apart that share a name, such as two answers.

A task on the whole input has no segment, and goes from 0 to the total length.

**Revisit:** Heo et al. let each head learn its own mix of the two axes. That was usually, not always, a little better, for about 0.01% extra parameters. In our case a mix of start and end can express the middle or the length.

### 3.3 Encoder and projection (Settled)
Paper: 3.3.4 and 3.4.

**Settled**
- The encoder runs once and never sees the task.
- **A task is a token placed on the text with a start and an end,** the only form. It can be put on any interval, also one that no token declares. No function combines it with the text.
- Cross-attention gives one projected vector, and the nearest label, character or position wins. Classification, tagging, segmentation, generation and extraction differ only in where the task is placed, the task token and the comparison set.
- **Features have their own size (Valentin, 26 December).** Tokens are embedded and merged at the size of the features. One dense layer, which is always there, takes them to the size of the model. The projection goes back to the size of the features, and is compared with the targets there. So embeddings can be compared without the model, features that were learned earlier can be used in a new model, and a new value can start from averaged projections. See `docs/implementation.md`, 8.13.
- **Tasks about two separate places,** such as whether "she" is "Anna", are future work. In generation, tasks are placed where the next characters will come (used in 8.17).

**Local attention (Parked: Valentin's idea of 27 December, "may be out of scope for now").** A character attends to a window of characters around it, instead of to all of them. Two uses:
- **Longer texts.** The work then grows with the length times the window, and not with the length squared. This only pays off with an implementation that skips the rest, and little on short texts.
- **Several readings of one input.** Read it a few times with different windows, and combine the results as an ensemble. The passes cost as many times the work. How far they disagree could say how sure the model is. This is a hypothesis.

What it touches here:
- **Spans could stay global.** A word or a segment attends to everything it covers, so distant characters still inform each other through spans. Longformer (Beltagy et al., 2020) combines windows with a few such global tokens. Without declared spans that road is gone, so the comparison of RQ1 would mix two things: features and reach.
- **Two texts.** A window that stays in its own segment never compares premise and hypothesis. Spans or some of the heads have to.
- **Precedent:** Longformer predicts characters slightly better with windows that grow per layer (32 to 512) than with a fixed one (1.21 against 1.23 bits per character). MSWA (Xu et al., 2025) gives heads different windows. So windows are not new. Reading several times as an ensemble was not looked up.
- **The seven characters need a source.** Paterson et al. (2014) report for English that letters are identified up to 8 or 9 characters to the right of the fixation and about 4 to the left, and that 14 to 15 to the right are used in total. So the window is not symmetric.

These papers were looked at on 27 December through a tool that summarizes pages. Read them in full before citing.

**Rejected:** mixing in the encoded vector of the place it is about. With rotary positions that vector no longer says where it is, and in the check mixing learned slower and failed a new task with a frozen encoder (8.2).

**A task is a projection onto a space (Settled, from Valentin's document of 26 December).** Its label says what must be closer than what: once projected, the text must be closer to X than to Y. See `docs/inputs-and-tasks.md`, sections 1 to 6.
- **Four kinds of answers (proposal):** a choice from a space, a text to write, a place in the input, and a rank that only says before or after. A place covers question answering and the head of a word.
- **Candidates are what an answer is compared with,** not the only answers that exist.
- **A generated text is a prediction, not an extra segment (Settled).** How the characters that were already written are kept apart from the input is open. The library puts them in a segment of their own.
- **The answer of a masked text is the text that was masked (Settled).** The library hides a word or characters, and asks for all of them at once, one answer per character.

**Relations between two texts (Settled as an idea, details open).** The input has two segments, the task covers both, and only the task changes. Examples are in the paper, 3.4.4.
- One pair can hold several relations at once: "maandag" and "Monday" are a translation and the same kind of thing. So ask one yes/no task per relation, instead of forcing one label.
- **Watch out:** if a relation is already declared as a feature on the words, the task answers itself. Hide that feature when asking for it.

**Attention between tasks (Settled as a feature to highlight, not a claim)**
- All tasks that are asked together see each other, and links are randomly blocked in training, so that each task stays usable alone.
- Feature links are declared, links between tasks are learned. Do not present the second as explicit knowledge.
- The cost: a task's answer can depend on which other tasks are asked.

**Open:** how many rounds of attention between tasks. Pairs are read together in the current design. Encoding them separately and comparing by distance is an alternative that has not been discussed.

**Wording (Settled, 25 December).** One word: **task**. "Question" and "query" are no longer used for it in the thesis. Some notes still use them, with the same meaning.

### 3.4 Steering through data (Settled as core, details open)
Paper: 3.6, with the ways to steer.

- All ways use features on tokens or the list of candidates, so no new mechanism is needed. A distribution is one `expects` feature per candidate label, with its probability as the weight.
- If the answers to one task with different hints disagree, that is a sign of uncertainty.
- **Features against prompts:** within a schema a fact has one form, and nothing is spent on learning paraphrases. The limit: a feature can only say what the schema covers, and someone has to choose the schema.
- **It has to be trained for.** Hints must vary in training: often absent, sometimes wrong. The same goes for the candidate set.
- **Settled:** several answers are combined by averaging their distances.

**Open:** whether averaging and the tanh preserve the declared weights well enough to act as probabilities.

### 3.5 Placeholders and templates (Settled as a feature to show)
Paper: 3.3.3.

- A placeholder is an ordinary span with no text. Its features carry the meaning. It is not a special token to learn.
- **The condition:** a template teaches the pattern, and only helps if word pairs or a word category task teach which words fit it. Expected: the two together do more than the sum of each.
- **Revisit (28 December):** on made-up words, learning which words fit as a task was not enough. A model that knew the kind of a word still didn't treat it like the placeholder. If the kind was declared as a feature of the word, templates alone were enough for words that it had never seen (8.25). That supports the claim about explicit knowledge, and weakens this condition as it is written.
- Say "learns from redacted data", not "guarantees privacy". The remaining context, or the features themselves, can still identify someone.
- The step from template to real text has to be tested, because placeholders contain no characters.

**Length (Settled)**
- At least 1, so that placeholders that directly follow each other are ordered. It stays one token, whatever its length.
- Realistic, from the training data or from the user. From the training data: draw a new one each time from the lengths of its type in training, and use the average of the type where one value is needed.
- **Why:** trained on templates and tested on real words, a length of 0 or 1 gave 33% and 29%, the average 81%, a drawn length 85% (8.5). The last two are too close to call overall. On short words the drawn length was clearly better, 72% against 44%.
- **A user should not enter the true length of redacted text.** In a fixed-width font the number of characters alone gives away about 2.9 of 17.2 bits of a surname (Bland et al., 2023).
- Averages differ per language and per type, so take them from the data.

### 3.6 Learning objective (Settled)
Paper: 3.5.

- **No margin (Valentin, 26 December).** Once the correct target is separated from the others, loss and gradient are zero. Otherwise the loss is the sum of how much nearer each closer target is. This replaces a small flat margin.
- **A tiny epsilon says what separated means (Valentin, 27 December).** Two distances that differ by less than 0.001 are not told apart, and still give loss. Without it, a model that gives every segment the same place has no loss, and that is what happened with ranks (design check 8.24). The size is a proposal. It holds for all tasks, so ranks are no exception. For comparison: labels lay 0.5 apart on ten made-up pairs.
- **Why no margin:** a margin doesn't change the prediction, only how pronounced it is. Stopping once the prediction is right may also prevent overfitting, and with many tasks, items are not expected to stay right at a boundary. Both are assumptions. A margin is not compared: there shouldn't be any in general (Valentin, 26 December).
- **The sum is not divided by the number of wrong candidates (Valentin, 26 December, and again on 27 December).** Every pair in the wrong order counts fully. More candidates, or tiers, give more signals. The consequence: a task with many labels weighs more while it is still wrong.
- Precedence extends this to tiers: earlier tiers nearer than later ones, no order inside a tier.
- **Two kinds of relative labels (Settled, from Valentin's document of 26 December).** A label can rank answers for one text: a review with 4 stars is nearest to 4, then to 3 and 5, then 2, then 1. That gives 9 comparisons instead of 4. Or it can rank texts for one answer: "Brussels." is more correct than "Antwerp.". Which answers come close belongs to the label of an example, not to the task.
- Reciprocal distance is for reporting only.
- **A new label:** tune its own value first, and leave the shared features alone. Placing it by averaging its examples is a condition in experiment C. That sets a vector directly, while label embeddings are computed from features.

**Revisit**
- Without a margin, all targets on one point also gave zero loss. With the epsilon it no longer does. It didn't happen on ten made-up pairs: labels stayed as far apart as with a margin, in 8 of 8 runs. The right answer was nearer by 0.001 to 0.005 on average, against 0.3 with a margin of 0.2.
- Vectors no longer have length 1 (26 December, 3.1), so length counts in the distance as well. That fits Snell et al. (2017), who found Euclidean distance clearly better than cosine (68.2 vs 51.5 with five examples).
- **Projections are limited by a tanh (Valentin, 26 December),** so that they lie in the same range as the labels, and an averaged projection can be turned back into an embedding. Without a margin, that did no harm on ten made-up pairs. No limit stays a setting to compare. See `docs/implementation.md`, 8.13.
- **Without a margin, projections can lie far from their own target:** 1.3 on ten made-up pairs, where targets were 0.5 apart. With a margin of 0.2 it was 0.3. That may matter for placing a new label by averaging.

**Hypothesis:** shared features already arrange related targets sensibly, so an explicit target-to-target loss adds little.

**Signals between inputs (Settled as an idea, 26 December)**
- Two inputs can teach the model something together, next to what each learns from its own target. The projection of "dog" should be nearer to that of "hond" than to those of words that don't mean dog.
- This follows from the design, because projections and targets are compared by distance in the same space. The loss keeps its form, with the projections of other inputs as candidates.
- It is an extra signal, and not needed for every training example.
- **Words:** the task for meaning (3.8) has both signals, the concept and the other inputs with the same concept.
- **Sentences:** only the signal between inputs, from translations or sentences that mean the same. A sentence has no concept as its target.
- Shown in S7. Learning from pairs of inputs is well known, such as in SetFit (Tunstall et al., 2022). Don't claim it as new. What to show is that it needs no separate mechanism.

**No margin here either (Settled, 26 December).** The loss was then also zero when all sentences lie on one point. With the epsilon of 27 December it no longer is. For words, the concepts keep them apart. For sentences only the other tasks do, so S7 trains this signal together with other tasks and reports the spread of the projections.

**Watch out**
- Compare projections of the same task only. The language of "dog" and "hond" differs, so for that task they should not be close.
- Words with the same or nearly the same meaning can end up in one batch as wrong candidates. For words the concept tells, for sentences nothing does.
- Pairs have to be in the same batch, which the samplers don't arrange yet.

### 3.7 Training on many tasks (Settled: adaptive)
Paper: 3.7. Code: `docs/implementation.md`, 8.3.

- **Mixing is adaptive and follows how often the answers on a fixed set of held-out examples change.** Every task has a minimum share. A task with little data gets that share as a fixed one (25 December).
- **Purpose:** speed only. That no task gets worse is an assumption, and part of experiment B.
- **Not the movement of the projections:** solved tasks keep moving along with the shared network. Counting changed answers worked as well as counting errors, and needs no labels (8.19).
- **Settled is not solved.** A task can rest at a low score (Swayamdipta et al., 2020). Monitor the score too.
- **Which examples:** a separate set, not the validation set that we report or use for choosing models. Otherwise it influences training.
- Compare with equal sampling and sampling by size. The three can be exchanged without touching the rest of the code (25 December).

### 3.8 Layers on top of a trained model (what they are is Settled, their place in the thesis is Open)
Not in the paper yet.

**Settled (Valentin, 26 December)**
- **They come after CASPr, not in it.** They take a projection as input, and are meant for inference. Nothing flows back, so they change neither what CASPr is nor how it learns. Answering by distance stays the way CASPr predicts.
- **What they show:** CASPr can be tuned for a specific task without changing the model at all.
- **Prediction layer, one per task:** turns the projection into one score per answer, such as English, Dutch or French.
- **Autoencoder, one per task:** learns to rebuild the projections of known examples. A large error means that a projection is unusual. This is separate from the distances to the targets.
- **Unusual doesn't mean wrong.** Never present the error as the chance of a mistake.
- **The autoencoder can be trained on your own data,** also if the model wasn't. Unusual then means unusual for that data. It needs no labels.
- **The model doesn't have to know the task.** The autoencoder only tells usual projections from unusual ones, whatever the task is.

**Watch out**
- A prediction layer has a fixed list of answers. New labels and steering through the features of labels only work with distances. The features of the task and the input still count, because they change the projection.
- With fixed targets, choosing the nearest is itself a linear classifier on the projection, with weights that follow from the features. A linear prediction layer only makes those weights free. On a task that CASPr already knows, the difference in score shows what describing the labels costs or gains.
- A layer can only use what the projection contains. Whether the projection of a task that is only described contains enough is not tested. In 8.2, training only a new task token was not enough (at most 16%), but there was no trained layer on top.
- An autoencoder can also rebuild unusual input well, and then misses it.
- Stopping the gradient is known from linear probes, so it is not a contribution.

**Which projection a layer reads (Settled, 26 December)**
- **A task CASPr knows:** the projection of that task.
- **A new task:** a new task token, described by features and not trained. By the rule for new values (3.1) it starts from the average of the known tasks, and its features set it apart.
- **Otherwise a general task for meaning,** the null task. Its projection says what a text means, without asking anything specific. This is how embeddings are traditionally compared.
- **Rejected:** the projection of the closest known task, or of several known tasks side by side.

**The task for meaning is trained with concepts as answers (Settled, 26 December)**
- It gets the abstract concept out of a text: "dog" and "hond" both have `concept:dog` as the nearest candidate. It is an ordinary task, trained along with the others.
- **The goal:** things that mean the same are close, whatever the language.
- The word lists have what is needed for nouns in English and Dutch. Verbs such as "run" are not in them yet. When asking, hide the feature that says what the word means, because it is the answer.
- **Being nearest to the concept is not enough.** "dog" and "hond" can both be right and still lie apart. That is what the signal between inputs is for (3.6).
- **Rejected:** not training it at all, which gives the average of the known tasks.

**Sentences (Settled, 26 December):** they are compared with the projections of sentences that mean the same, such as translations, and not with a concept (3.6). Rejected: several concepts as the answer for one sentence.

**To read in full before citing:** Alain and Bengio (2016) on linear probes, Denouden et al. (2018) on autoencoders that miss unusual input, Sun et al. (2022) on the distance to the nearest known examples.

### 3.9 Other decisions of 25 December 2026
- **Where features come from (Settled):** existing resources where possible, some computed from the training data (such as how often a character occurs in a language), some defined by us (characters have many properties that no dataset lists), and some learned as a task (an apple is a fruit).
- **Knowledge that is there by default (Settled):** the fundamental features come with CASPr as files, and are used unless others or none are passed. They may be used in training and in test, because they are simply known. That holds as long as nothing in them was counted in a dataset.
- **Tiered orderings (Settled):** mentioned, no experiment, unless a relevant use case turns up.
- **RQ4 (Settled):** the current wording is final.
- **Combining expectations (Open):** by experiment. Train some combinations, test on others, compare with asking in steps.

## 4. Experimental setup

Details in `docs/experiments.md`. The section needs: tasks and data, model sizes, baselines, conditions per research question, metrics, seeds.

**Direction (Settled):** NLI as the main task, generation (translation, inflection) as a core task as well, cheap word-level tasks as signals. The deadline is loose. Trained on Valentin's own laptop (Dell XPS 15, 32 GB), but compute doesn't decide what the thesis claims: every claim gets the evidence it needs, and shorter ablations are reported as such (experiments doc, section 4).

**Missing:** a long run on a graphics card, two licences, and a protocol per experiment. See `docs/status.md`.

## 5. Results

No results yet. What can be fixed now is which figure or table answers what:

Letters refer to `docs/experiments.md`.

| Figure or table | Answers | Claim fails if |
|---|---|---|
| A. Score against training data, with and without features | RQ1 | The gap does not grow as data shrinks |
| B. Each task and language alone, together, and all but one | RQ2 | Most lose clearly when learned together, or word-level signals do not reduce the data NLI needs |
| C. New task score by examples seen and by how much is changed, plus change on old tasks | RQ3 | Needs as much data as the baseline, or old tasks drop clearly |
| D. Score with no, correct and wrong hints, and with a target distribution | RQ4 | Hints do nothing, or wrong hints override clear evidence |
| E. Templates vs filled-in examples, typed vs generic redaction | RQ1 | A template is worth only a few examples, and types add nothing |
| Showcases S1, S3, S4, S5 | Illustrations | No claim attached |

## 6. Conclusions

Written last. Three outcomes are worth preparing for:
- **Features help most with little data:** supports the claim directly.
- **Features help equally everywhere:** useful, but not evidence for "over scale".
- **Features do not help:** still a finding, if the thesis shows which knowledge the model learns by itself.

**Limitations to expect:** longer character sequences, hand-made features, few languages, small models only.

## 7. Future work

- Languages and tasks further away than those tested in RQ3.
- Dropping groups of features during training, together with sometimes hiding a token's value (design check 8.13).
- Negation as more than a sign: exceptions to inherited features, "probably not" (design check 8.12).
- Confidence profiles and outlier detection, beyond the autoencoder of 3.8.
- Correcting attention after deployment.
- Producing whole documents, and faster ways to produce long texts.
- Music and other structured input. Code is in the thesis (Settled, 27 December), see `docs/experiments.md`, section 4.
- A loss on attention: teach a task which words to look at (idea of Valentin, future work Settled 27 December, unproven). `docs/experiments.md`, section 4.
- Richer features, such as phonetics across scripts.
- Tasks about two separate places in a text, such as whether "she" is "Anna".
- Tiered orderings of answers.

Keep three or four that follow from the results.
