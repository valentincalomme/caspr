# CASPr research

Master's thesis, organised by paper section. Each section has the points to make, then what is missing.

Labels: **Settled**, **Open**, **Revisit** (a reason to look again), **Parked**. Only Valentin settles things. State as of 25 December 2026. What happens next is in `docs/status.md`.

| Section | Enough to discuss? | Blocked by |
|---|---|---|
| 1. Introduction | Yes, draft 13: small changes to the accepted draft 11 | Nothing |
| 2. Related work | Draft 13, after a wider search | Your comments |
| 3. CASPr | Draft 6, with twelve figures | Your comments |
| 4. Experimental setup | Yes, main choices made | The pilot, and the second task for RQ1 |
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

### 3.1 Token formalism (Settled)
- A Token is a node: key, value, features, optional start and end.
- A Feature is an edge: a role, a polarity from -1 to 1, a weight, and a value that is itself a Token.
- Example: Dutch has edges to germanic and latin, and a `similar_to` edge of 0.8 to German.
- A value is looked up under its key (`language.en`), a key under the reserved key `concept`. So the task token (concept, language) and the feature key `language` share one symbol.
- Key, value and features merge into one vector, normalised to unit length, so feature-rich tokens do not win by being longer.

Numbers need no embedding of their own: questions that produce text have positions, not slot numbers (see 3.2).

**How a token becomes one vector (Settled: groups and gates)**

1. **Identity.** A token is a key and a value: `language:dutch`, `character:d`, `concept:fruit`, `pos:verb`. Every key has its own table of values, so the "dutch" of `language:dutch` and of `nationality:dutch` are different vectors.
2. **Feature.** The identity of another token, linked by a role, a polarity and a weight. The role is a verb and is itself a key and a value: `role:has_property`, `role:similar_to`.
   - **Polarity (-1 to 1) is meaning:** how far the feature holds. `sentiment:positive` at 0.2 is slightly positive, at 1 fully, at -1 not at all. It matters even when the feature is alone.
   - **Weight (0 or more) is importance:** how much the feature counts compared with the others in its group. Alone in its group, it has no effect.
   - Both are 1 unless declared otherwise.
3. **Group.** Features are grouped by role, then by their key. All `similar_to language:...` form one group, `has family:...` another.
4. **Average.** The value half of each feature is multiplied by its polarity. Then each group becomes one vector, by an average that uses the weights.
5. **Gate (settled: number gate).** Every position in the vector has its own gate, between 0 and 1. The group's average is multiplied by its gates, number by number, and added to the identity. The result is normalized to unit length.
6. **No features, no problem.** Without features the token is just its identity, normalized. The same formula covers both cases.

**In equations**

| Step | Equation |
|---|---|
| Identity of any token | `x = [E(key) ; E(value)]`, two halves of d/2 numbers |
| Group g | all features with the same role and the same key |
| Feature i with polarity | `x_i = [E(key) ; p_i E(value)]`, polarity only on the value half |
| Average | `a_g = sum_i w_i x_i / sum_i w_i`, with weight w_i |
| Gates | `gamma_g = sigmoid(W [token key ; role ; feature key] + b)`, d numbers between 0 and 1 |
| Filter | `m_g = gamma_g * a_g`, position by position |
| Combine | `s = x + sum_g m_g` |
| Scale | `t = s / length(s)` |

W, b and the vectors E are learned. Without features there are no groups, so `t = x / length(x)`.

**Worked example (d = 4, made-up numbers).** Dutch [1, 0, 0.6, 0.2] has family germanic [0, 1, 0.8, 0.4] and is similar to German [1, 0, 0.9, 0.1] with weight 0.8 and English [1, 0, 0.1, 0.9] with weight 0.5, all polarities 1. Averages: A = [0, 1, 0.8, 0.4], B = [1, 0, 0.59, 0.41]. Gates: [0.1, 0.5, 0.9, 0.5] and [0.1, 0.5, 0.8, 0.1]. Total [1.1, 0.5, 1.79, 0.44], length 2.20, final [0.50, 0.23, 0.81, 0.20].

**Why.** In the design check (experiments doc, 8.7) this beat a plain sum on labels never seen in training: 84% against 70% when all groups matter equally, 58% against 30% when some don't matter. Grouping stops a feature with many values from outweighing one with a single value. The gate turns down groups that don't help. One gate over all features together, the earlier design, did no better than the sum.

**Details of this design (Settled unless marked open)**
- **The gate sees only the kinds:** the token's key, the role and the feature's key. So it learns, for example, how much the family of a language counts. Letting it see the values as well made no difference (59 against 58), and kinds alone work the same for a new token.
- **Why a number gate and not a group gate.** A group gate is one number per group, like a volume knob: the whole average gets louder or softer, its direction stays the same. A number gate is one number per position, like an equalizer: some parts get through and others don't, so the direction changes.
  - Filtering useless groups: equally good (57 against 53 on new labels, 82 against 86 when all groups matter, ranges overlap, 8.7). The same holds with few and with many labels (8.11).
  - Telling roles apart when they point to the same kind of token: the number gate is better, 88 against 71 (8.4).
  - Reading: a group gate can be read as "how much does family count". A number gate can't.
  - The gates are computed from the kinds (token key, role, feature key). A separate table per kind of group, where nothing is shared, did worse (43 against 53).
  - **In plain words:** similar languages tend to share grammar, but not the number of speakers. So from "Dutch is similar to German" the model should take over the grammar and leave out the speakers. A volume knob can't do that, a gate per number can. In a real model the numbers have no names, and the gates are learned.
- **Rejected, with the reason:** adding everything (some features drown out the rest), averaging without gates (no filter), attention (each feature gets weaker as more are added), a network (too opaque).
- **Rotation is dropped,** since the number gate keeps roles apart. It did slightly better at telling roles apart (93 against 88), but it is a second mechanism to explain, and `similar_to` would need an exception. In 8.11, leaving it out made no difference.
- **Feature dropout is future work (Settled).** It is something the architecture allows, not a choice to defend. Same for negation. No dropout in the main experiments. Findings to take along (8.13): dropping groups makes the model robust to missing features, but on its own it makes it rely on names, so new labels collapse. Hiding a token's value now and then prevents that, but never for tokens without features.
- **Polarity and weight are separate (Settled).** Merging them into one number fails: dividing by the polarities makes a lone 0.2 equal to 1.0. With two numbers only the weights are divided out, so polarity survives, and a mix of +0.8 and -0.8 no longer divides by zero.

**Polarity, weight and negation**
- **Similarity is a weight (Settled, 25 December).** The rule in Section 3 is now: a place on the feature's own scale is a polarity, a comparison with other features is a weight. **Consequence to live with:** weights say "more like German than like English". They can't say "not much like any of them": a language with only `similar_to finnish` at weight 0.1 becomes fully similar to Finnish. If the degree itself matters, it is a polarity. The same holds for `expects`.
- **Negation is a negative polarity (Settled).** No separate role, no claim about it. A negative polarity is for what is absent, excluded, or at the other end of a scale. Which of these it is depends on the key, see "Opposites" below.
  - **Main example: sentiment as one scale.** Negative, neutral and positive are one feature, `sentiment:positive`, at -1, 0 and 1, instead of separate features. In a design check (8.14) a model trained only on -1, 0 and 1 also placed -0.5 and 0.5: 50 to 77% right, against 0 to 11% with separate labels or two features.
  - **Polarity only multiplies the value half (Settled).** Otherwise -1 also flips the key half, as if the feature were "not a sentiment". With little data this did better (83 against 71 overall with 30 texts per label), with a lot of data it made no difference. It also separates "known to be neutral" (polarity 0) from "nothing declared". A dense layer that changes the size must therefore come after the merge, or the halves get mixed.
  - In a question, "it cannot be Z" adds nothing once "it could be X or Y" is declared (8.12). If only the exclusion is known, taking Z out of the list of possible answers works as well as a negative hint (99 against 99).
  - If "not" is used, a plain minus is the best form: it also works for a label that was never excluded in training (99), while a separate "not" role (68) or a learned rotation (60) has to learn it again for each label.
  - What only a negative polarity can say: "probably not Z", such as -0.3. Taking a label out of the list is all or nothing. Not tested.
  - Another possible use: an exception to something inherited through another feature. A penguin is a bird, birds fly, penguins don't. Not tested, so possibly future work.
  - Often absence can be a value of its own, such as `cases:none`.
  - Don't present negation as a contribution.
- **The gate can't depend on the task,** because the encoder runs once for all tasks. It learns what helps on average over tasks. Our check had one task only. What matters per task has to come from the query. The v4 paper claimed that the gate handles relevance per task, which doesn't fit this design.
- **Gates are not a clean measure of importance.** In the check, one useless group was almost closed (0.16), the other stayed half open (0.58). Don't use gate values as an explanation without testing it.

**How key and value form the identity**
- **Settled:** half and half. The first half of the vector comes from the key, the second half from the value. It has to work without any features. The key is itself a token: `language` is `concept:language`, the same vector that a task uses to ask "which language?".
- **Option:** a dense layer after it, to map the identity to another size. Not needed if the sizes already match.
- **Why:** without features, all five ways reach 97 to 98% within one label set (8.8). They differ when a label is compared with other sets too, which was never trained: key + value 64%, key as a feature 87%, value only 92%, half and half 95%, a small network 97%. Half and half needs nothing extra to learn.
- **How "language" is shared:** every symbol has one vector of half the size. `language:dutch` is [language, dutch] and `concept:language` is [concept, language], so both use the same vector for "language", in a different half. The dense layer, or the projections inside attention, can learn to connect the two halves. Not tested.

**Features of features (Settled: one or two levels in practice)**
- In theory there is no limit. In practice one or two levels are enough, and deeper costs more without adding much.
- Features are tokens, so they can have features of their own: Dutch has `family:germanic`, and that is part_of `family:indo_european`.
- **Loops:** Dutch is similar to German and German is similar to Dutch. Following the links would never end.
- **Work in levels (Settled).** Level 0 is every token's plain identity. At level 1 every token is merged from its identity and the level 0 vectors of its features. At level 2 it uses their level 1 vectors, and so on. Each level only reads the one before, so loops do no harm.
- **Two is the maximum we use.** In the design check (8.9) a new language from a family that never occurred in training went from 20% with one level to 86% with two. More levels added nothing (87 to 88) and did no harm up to six.
- **What it buys:** not only new labels can be understood from their features, but new features too.
- This also solves the old question of whether a reference to German carries German's own features. From level 2 on it does.

**When features matter (hypothesis, fits the claim)**
- With enough training data, the effect of features on known labels becomes negligible. In a design check (8.10) features added 17 points with one example per label, 7 with three, 1 with ten, and nothing from a hundred on.
- For labels that were never seen, features stay essential, however much data there is about other labels.
- Experiment A should therefore report results per amount of training data, not only at full size.

**This is a graph network (precedent)**
- A token is a node, a role is a typed edge, and the merge looks at the neighbors. That is what graph networks do.
- **R-GCN** (Schlichtkrull et al., 2018): sums neighbors with one matrix per relation, in levels.
- **CompGCN** (Vashishth et al., 2020): combines each neighbor with a vector for the relation, by subtracting, multiplying or a circular correlation. The closest to our merge. They suggest rotation as an extension and did not test it.
- **RotatE** (Sun et al., 2019): a relation is a rotation of pairs of numbers. We considered this for roles and dropped it for the number gate.
- **Our merge or R-GCN: to be decided by experiment (Settled).** In the design checks R-GCN was equal with hidden values and slightly better without: 85 against 77, and 52 against 47 (8.15). It needs a full matrix per kind of relation (d x d numbers), which mixes all numbers, so it can't be followed. Rule: at equal performance we keep our merge, if R-GCN is clearly more accurate on real tasks we use it. See experiment A.
- **What is different in CASPr:** the graph is small and declared by hand, the resulting vectors serve as input, question and label in a text model, and polarity can be negative.

**Roles: reuse ConceptNet where possible (Settled)**

The role says how two tokens relate, the feature's key says what kind of thing it is. So few verbs and many keys: `has_property case:upper`, not `has_case upper`.

First, longer list with the matching ConceptNet names, kept for reference:

| Role | From ConceptNet | Polarity | Example |
|---|---|---|---|
| `has_property` (we wrote `has`) | HasProperty | -1 to 1 | `language:dutch` has_property `family:germanic` |
| `is_a` | IsA | -1 to 1 | `concept:apple` is_a `concept:fruit` |
| `manner_of` | MannerOf, IsA for verbs | -1 to 1 | `concept:run` manner_of `concept:move` |
| `part_of` | PartOf | -1 to 1 | `concept:wheel` part_of `concept:car` |
| `form_of` | FormOf | 0 or 1 | `word:ran` form_of `word:run` |
| `synonym` | Synonym, also covers translations | 0 to 1 | `word:hond` synonym `word:dog` |
| `similar_to` | SimilarTo | 0 to 1 | `language:dutch` similar_to `language:german` |
| `antonym` | Antonym | 0 to 1 | `concept:hot` antonym `concept:cold` |
| `distinct_from` | DistinctFrom | 0 or 1 | `month:august` distinct_from `month:september` |
| `means` | ours | -1 to 1 | `word:hond` means `concept:dog` |
| `expects` | ours | -1 to 1 | `task:sentiment` expects `sentiment:positive` |

- **Useful for NLI:** `is_a` and `manner_of` are the relations behind many entailments: a dog is an animal, running is moving.
- ConceptNet has more that we may need later: UsedFor, CapableOf, AtLocation, MadeOf, HasContext (a field or dialect).
- `synonym`, `similar_to`, `antonym` and `distinct_from` go both ways. The others have a direction.
**The list to work with (reviewed 25 December 2026).** Ordered by what is linked, so that every role has its own place:

| Links | Role | Covers | Status |
|---|---|---|---|
| Anything to its properties | `has_property` | family, script, case, number, language | Settled |
| Concept to concept | `is_a` | also verbs: running is_a movement, as an apple is_a fruit | Settled |
| Concept to concept | `part_of` | wheel and car, Germanic and Indo-European | Settled |
| Same kind to same kind | `similar_to` | 0 to 1 only, never negative | Settled |
| Word to concept | `means` | "hond" and "dog" both mean `concept:dog`. No `synonym` between words needed | Settled |
| Concept to concept | `antonym` | pairs from a resource, when the scale is not known | Only if an experiment uses it |
| Word to word | `form_of` | "ran" and "run" | Only if an experiment uses it |
| Task to its answer | `expects` | hints, and what the answer should be like | Settled |

**Opposites (Settled: be careful).** "Not hot" is not the same as "cold". So an opposite is never a negative `similar_to`.
- **What -1 means depends on the key, and the schema has to say so.** On a scale it is the other end: `temperature:hot` at -1 is cold, `sentiment:positive` at -1 is negative. For a property that is there or not, it is absence: `grammar:cases` at -1 is no cases.
- "Not hot" and "not positive" are not points on the scale. They mean anywhere but the top, and one number can't say that. Don't declare them as -1.
- Two opposites on one scale are linked through that scale, without an `antonym` link.

**Translation and other generation (Settled)**
- Translation is both a yes/no question about a pair and a generation task. The first is a cheap way to make training tasks, and doesn't replace the second.
- Some tasks are generative by nature, such as making a word plural.
- **Say what to produce with `expects` (Settled).** `task:inflection` expects `number:plural`. `task:translation` expects `language:french`. The language of the source is a feature of the input text. `translates_from` and `translates_to` are dropped. It is also a way of steering.
- **Length (Settled): no limit to words and short phrases.** Word-level tasks are useful, but longer texts have to be shown too. Slower output is accepted: it is the known price of characters. ByT5 is 1.5 to 2.6 times slower than mT5 on single words, 3.7 to 6.4 on summaries, up to 9.5 on sentence pairs.
- **How characters are produced: several strategies, to be compared (Settled).** One at a time, all at once, or in rounds. CASPr allows all of them, and that is worth emphasizing. The choice comes later, from evidence and the speed that is needed. The input is encoded once in every case. First check: only one at a time is reliable when there are several correct answers (8.17).
- **Combining is not free.** A model that never saw two expectations together can't combine them (experiments doc, 8.18). Train some combinations, or ask in two steps.

- **When a new verb is needed:** if the same feature could be linked to the same token in two ways that mean different things. Cold can be the opposite of hot and similar to chilly, so that takes two verbs. `family:germanic` can only be had, so `has_property` is enough.
- **Anyone can add a verb, but it has to be learned.** A new label can be understood from its features on the first day. A new verb has no learned gates yet, so it needs training examples.
- **Not declared is not the same as 0.** Today both give the same vector, which means "unknown". "Certainly not" is -1.
- **Roles of segments:** premise and hypothesis are not verbs. They are the identity of a span, `segment:premise` (Settled). That also avoids using the word "role" for two things.
- **Negation in ConceptNet** is stored as separate relations, such as NotHasProperty (Speer et al., 2017, only the list of relations was checked).

**Precedent for summing features:** LightFM sums feature vectors (Kula, 2015).

**Revisit:** two uses of "German" share a symbol but not always a vector, since a reference to German carries no features. Phrase the sharing claim at symbol level.

### 3.2 Input structure (Settled)
- **Characters are the only part that is always there.** Everything else is a span.
- **A span is any token with a start and an end** that says something about a stretch of text: a word, a name, a sentence, the whole text. Segments are not a separate thing. `segment:premise` is a span whose key is `segment`.
- **Every span has a value (Settled, 25 December).** `segment:word`, `segment:text`, `segment:premise`: one key for all spans. Without this, a span such as `word` would have a key and no value.
- **Spans are optional.** A question can be placed on any stretch of text, declared or not. Declare a span only when there is something to say about it, or when there are no characters (placeholders).
- **Why:** in the design check (8.16), declaring every word without saying anything about it changed nothing, with or without spaces between words. Declaring its category did.
- Spans may contain each other or overlap. There is no tree to fill in. Which span contains which follows from start and end.
- Spans are declared in pre-processing, never invented by the model.
- The features of a sentence reach its characters through attention, because start and end show what lies inside. In 8.1 every character found the label of its own segment.
- The version without explicit knowledge is the same model with nothing declared.
- **What is given up:** the structure no longer guarantees that sentences are in order, don't overlap and cover the whole text. Where a task needs that, check it when the input is built.

**Positions (Settled)**
- Everything in an input is a contiguous interval with a start and an end. That is all that is defined about position.
- The end is exclusive. In "a dog runs", the word "dog" is 2 to 5, its "d" is 2 to 3, the whole text is 0 to 10. A placeholder has a length too, see 3.5.
- Positions run on across segments: premise 0 to 30, hypothesis 30 to 55, root 0 to 55.
- The model sees them through rotary attention (Su et al., 2021). Half of the rotary dimensions turn with the start, the other half with the end. Token vectors stay unchanged, so "a" is the same "a" everywhere.
- Before, after, next to and inside all follow from the two differences. None of them is declared.
- Two tokens can share an interval, such as a one-letter word and its letter. The key tells them apart.
- Labels have no position. A task gets one only when it is used as a query (3.3). Neither enters the encoder.

**Why not the alternatives**
- Adding a position vector changes the token itself. It also clashes with a space shared with labels, which have no position.
- One number per token (only the start, or the middle) loses the length of a span. A design check confirms it, see the experiments doc, section 8.1.
- Restarting positions in every segment makes character 5 of both texts look like the same place.

**Watch out:** the model can learn "first text = premise" and ignore the declared role. Experiment A should also shuffle the order of the segments.

**Precedent:** images use rotary positions with two axes, half of the dimensions each (Heo et al., 2024). We found no paper that uses start and end as the two axes, after one short search. Don't claim it as new.

**Revisit:** Heo et al. let each head learn its own mix of the two axes. That was usually, not always, a little better, for about 0.01% extra parameters. In our case a mix of start and end can express the middle or the length.

### 3.3 Encoder and projection (Settled)
1. The encoder runs once and never sees the task.
2. A query is placed on an interval of the input: all of it, a segment, a span or a character.
3. The query is the task token with that start and end, the only form.
4. Cross-attention over the encoded input gives one projected vector.
5. It is compared with labels, characters or positions. The nearest wins.

Classification, tagging, segmentation, generation and extraction differ only in where the query is placed, the task token and the comparison set.

**How the query is built (Settled)**
- A query is the task token, placed on the text with a start and an end. The task says what, the interval says where.
- So it is a token like any other: key, value, features, start, end. No function has to be designed to combine it with the text.
- It can be put on any interval, also one that no token declares.
- The encoded vector of the anchor is not mixed in. With rotary positions that vector no longer says explicitly where it is, and in the design check mixing learned slower and failed a new question with a frozen encoder (experiments doc, section 8.2).
- **Two tokens on the same interval are no problem.** The same interval holds the same text, so the same question has the same answer. "a" as a word and "a" as a letter only differ in which question is asked.
- Questions about two separate places, such as whether "she" is "Anna", are future work (Settled). In generation, queries are placed where the next characters will come (used in 8.17).

**Relations between two inputs (Settled as an idea, details open)**

Many tasks ask the same thing: how do these two texts relate? The input is a root with two segments, the query covers both, and only the question changes.

| Pair | Question | Order matters? |
|---|---|---|
| "maandag", "Monday" | Is it a translation? | No |
| "big", "large" | Are they synonyms? | No |
| "Monday", "Friday" | Are they the same kind of thing (days of the week)? | No |
| "dog", "animal" | Is the first a kind of the second? | Yes |
| "a dog runs", "an animal runs" | Does the first entail the second? | Yes |

- It works for words and for sentences, so cheap word pairs can feed harder sentence tasks. NLI needs to know that a dog is an animal, and the fourth question teaches exactly that.
- One pair can hold several relations at once. "maandag" and "Monday" are a translation and the same kind of thing. So ask one yes/no question per relation, instead of forcing one label.
- **Watch out:** if a relation is already declared as a feature on the words, the question answers itself. Hide that feature when asking for it.

**Attention between queries (Settled as a feature to highlight, not a claim)**
- After reading the input, task queries can attend to each other's results. The language result can inform word category: "chat" is a cat in French and a conversation in English.
- It mirrors the token side. Tokens are connected through shared features, queries through attention. Both give concepts a way to inform each other.
- The difference: feature links are declared, query links are learned. Do not present the second as explicit knowledge.
- The cost: a task's answer can depend on which other tasks are asked.
- **Settled:** all tasks that are asked together see each other, and links are randomly blocked in training, so that each task stays usable alone.

**Open:** how many rounds of attention between tasks. Pairs are read together in the current design. Encoding them separately and comparing by distance is an alternative that has not been discussed.

**Wording (Settled, 25 December).** One word: **task**. A task is what is asked about a text, and it is a token placed on that text. "Question" and "query" are no longer used for it in the thesis. Some notes in this document still use them, with the same meaning.

### 3.4 Steering through data (Settled as core, details open)

| Way to steer | Example |
|---|---|
| Change features on input or targets | Declare that a dog is an animal, and see whether the entailment follows |
| Add a feature to the query | Ask for language, with the hint "germanic" |
| Ask one query several times with different features, and combine | Language with hints on script, on family, and none |
| Put the target distribution in the query | Candidates nl 0.6, de 0.3, fr 0.1 |

- All four use features on tokens, so no new mechanism is needed. A distribution fits naturally: one `expects` feature per candidate label, with its probability as the weight.
- Asking several times is cheap, because the encoder runs once.
- If the answers disagree, that is a sign of uncertainty.

**Features vs prompts**
- Within a fixed schema, a fact has one form: `family = germanic`. A prompt can state it in endless ways, and the model has to learn that they all mean the same.
- That makes this an argument for explicitness and for data efficiency: nothing is spent on learning paraphrases.
- The order of features does not matter either, as long as pooling ignores order.
- The limit: a prompt can say anything, a feature only what the schema covers. Someone also has to choose the schema. CASPr trades open-ended flexibility for precision.

**It has to be trained for.** A model that never saw hints will not know what to do with them. One that always saw correct hints will just copy them. So query features must vary in training: often absent, sometimes wrong. The same goes for the candidate set.

**Settled:** several answers are combined by averaging their distances.

**Open**
- Whether averaging and normalisation preserve the declared weights well enough to act as probabilities.

### 3.5 Placeholders and templates (Settled as a feature to show)
- A placeholder is an ordinary span with no text. Its features carry the meaning: "I ate a [means concept:fruit]".
- For NLI: "a [means concept:animal] is running" entails "something is moving".
- One template states a pattern that would otherwise need many filled-in examples.
- Redacted text works the same way: "[category = person] called from [category = city]" keeps the structure without the content.
- It is not a separate special token to learn. `fruit` is the same symbol the model meets as a feature and as a label elsewhere.

**The condition.** That only helps if the model also knows that "apple" is a fruit. A template teaches the pattern, word pairs or a word category task teach which words fit it. Expected: the two together do more than the sum of each. This would show different kinds of knowledge combining through shared symbols.

**Limits**
- Say "learns from redacted data", not "guarantees privacy". The remaining context, or the features themselves, can still identify someone.
- Placeholders contain no characters, so the step from template to real text has to be tested.

**Length of a placeholder**
- **Settled:** placeholders are ordered, also when they directly follow each other. So a placeholder always has a length of at least 1.
- It stays one token, whatever its length. Start and end are declared, so it can cover seven positions without seven tokens.
- **Settled:** the length is realistic, and comes from the training data or from the user.
- **Settled:** when it comes from the training data, draw a new one each time from the lengths of its type (words, names, cities) in training, and use the average of the type where one value is needed.
- **Why:** trained on templates and tested on real words, a length of 0 or 1 gave 33% and 29%, the average 81%, a drawn length 85% (experiments doc, section 8.5). The last two are too close to call overall. On short words the drawn length was clearly better, 72% against 44%.
- **A user should not enter the true length of redacted text.** It narrows down what was hidden. In a fixed-width font the number of characters alone gives away about 2.9 of 17.2 bits of a surname (Bland et al., 2023).
- Averages differ per language and per type, so take them from the data.
- Tokens without a position are not affected. Labels and feature values never enter the encoder.

### 3.6 Learning objective (Settled)
- Ranking hinge: the correct target must be nearer than all others. Then loss and gradient are zero.
- Precedence extends this to tiers: earlier tiers nearer than later ones, no order inside a tier.
- One small flat margin. The sum over the wrong candidates is divided by their number, so that tasks with many labels don't weigh more (Settled).
- Target embeddings are computed from features. A new label is added by declaring its features.
- Reciprocal distance is for reporting only.
- As in collaborative filtering, both sides learn: the model weights and the token embeddings.

**Revisit**
- With zero margin, all targets on one point also gives zero loss.
- Unit length makes Euclidean distance and cosine similarity rank targets the same way. Snell et al. (2017) found Euclidean clearly better than cosine without that normalization (68.2 vs 51.5 with five examples). Test normalizing one side only, or none.

**A new label (Settled):** tune its own value first, and leave the shared features alone. Placing it by averaging its examples is a condition in experiment C. That sets a vector directly, while label embeddings are computed from features.

**Hypothesis:** shared features already arrange related targets sensibly, so an explicit target-to-target loss adds little.

### 3.7 Training on many tasks (Settled: adaptive)
- **Mixing is adaptive and follows how settled a task is.** The same held-out examples go through the model at regular intervals. The more a task still changes, the more often it is drawn, with a minimum share for every task, so that none is forgotten. A task with little data gets that share as a fixed one (Settled, 25 December).
- **Purpose:** speed only. It should not make any task worse. That is an assumption, and part of experiment B.
- **What to measure:** in the design check (8.19) the movement of the projections was no use, because solved tasks keep moving along with the shared network. Counting how often the answer changes worked as well as counting errors, and needs no labels.
- **Settled is not solved.** A task can rest at a low score (Swayamdipta et al., 2020). Monitor the score too.
- **Which examples:** a separate set, not the validation set that we report or use for choosing models. Otherwise it influences training.
- Compare with equal sampling and sampling by size. The three can be exchanged without touching the rest of the code (Settled, 25 December).

### 3.8 Confidence (Parked)
Prediction, ranking and confidence are separate outputs. Worth a paragraph. No research question depends on it.

### 3.9 Decisions of 25 December 2026
- **Where features come from (Settled):** existing resources where possible, some computed from the training data (such as how often a character occurs in a language), some defined by us (characters have many properties that no dataset lists), and some learned as a task (an apple is a fruit).
- **Tasks that see each other (Settled):** all tasks that are asked together, with links randomly blocked in training.
- **Loss (Settled):** divided by the number of wrong candidates, so that tasks with many labels don't weigh more.
- **Combining answers when steering (Settled):** average the distances.
- **New label (Settled):** tune its own value first.
- **Two separate places, such as "she" and "Anna" (Settled):** future work.
- **Tiered orderings (Settled):** mentioned, no experiment, unless a relevant use case turns up.
- **RQ4 (Settled):** the current wording is final.
- **Combining expectations (Open):** by experiment. Train some combinations, test on others, compare with asking in steps.

## 4. Experimental setup

Details in `docs/experiments.md`. The section needs: tasks and data, model sizes, baselines, conditions per research question, metrics, seeds.

**Direction (Settled):** NLI as the main task, generation (translation, inflection) as a core task as well, cheap word-level tasks as signals. The deadline is loose. Trained on Valentin's own laptop (Dell XPS 15, 32 GB), but compute doesn't decide what the thesis claims: every claim gets the evidence it needs, and shorter ablations are reported as such (experiments doc, section 4).

**Missing:** the pilot result on a graphics card, the second task for RQ1, two licences, and a protocol per experiment. See the experiments doc, section 7.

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
- Dropping groups of features during training, together with sometimes hiding a token's value (experiments doc, 8.13).
- Negation as more than a sign: exceptions to inherited features, "probably not" (8.12).
- Confidence profiles and outlier detection.
- Correcting attention after deployment.
- Producing whole documents, and faster ways to produce long texts.
- Code, music and other structured input.
- Richer features, such as phonetics across scripts.
- Tasks about two separate places in a text, such as whether "she" is "Anna".
- Tiered orderings of answers.

Keep three or four that follow from the results.
