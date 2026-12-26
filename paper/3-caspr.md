# 3. CASPr

*Draft 7. Based on the settled decisions in `docs/research.md`. Results of design checks refer to Appendix A, which will hold the tables from `docs/design-checks.md` (A.1 is 8.1, and so on).*

*Changed since draft 5: twelve figures, and "a dog runs" as the example throughout. The figures are in the folder `figures`, as PNG and as PDF.*

*Still open: which way of producing text we use, to be decided by experiment.*

Section 2 ended with an observation: the input, the task, and the answer have each been described explicitly before, but not in the same way. CASPr is an attempt to do so. This section explains how.

The design rests on one decision, which is that everything is a token of the same kind. A letter, a sentence, a task, and a label all have the same structure, are turned into vectors by the same function, and draw on the same features. The rest follows in four steps:

1. The input is described as tokens, and an encoder reads them once, without knowing the task (Section 3.3).
2. A task is itself a token, placed on the part of the text it is about (Section 3.4).
3. Attention over the encoded input turns the task into one vector: the projection.
4. The answer is whichever candidate lies nearest to that projection (Section 3.5).

Figure 3.1 shows how these steps fit together, for a text of three words and a task that asks for the word class of "dog". Sections 3.1 and 3.2 first describe the token itself, on which everything else depends.

![**Figure 3.1.** The whole model. Input, task, and candidates are all tokens, and the same merge turns each of them into a vector. The text is encoded once. Every task then reads it through attention, and the candidate nearest to the resulting projection is the answer.](figures/fig_3_1_whole_model.png)

## 3.1 Everything Is a Token

### 3.1.1 Keys, Values, and Features

A token has a **key**, which says what kind of thing it is, and a **value**, which says which one. We write this as `key:value`:

| Token | What it stands for |
|---|---|
| `character:d` | A letter in the input |
| `segment:premise` | A stretch of the input, and the part it plays |
| `language:dutch` | A label |
| `task:language_identification` | What is being asked |

The key matters because the same word can name different things. The "dutch" of `language:dutch` and that of `nationality:dutch` are different values, each with its own meaning. They may well be related, but that is something to declare, not to assume.

What we know about a token is declared as **features**. A feature is a link to another token, with a **role** that says what kind of link it is. Dutch, for example, can be described as follows:

```
language:dutch
  has_property  family:germanic
  has_property  script:latin
  similar_to    language:german    weight 0.8
  similar_to    language:english   weight 0.5
```

The features of Dutch are not strings or numbers attached to it. They are tokens in their own right, and other tokens can point to them too. A letter can have `script:latin` as a feature, and so can a language. Whatever the model learns about the Latin script in one place is available in the other.

Tokens and features together form a graph, in which tokens are the nodes and features the edges (Figure 3.2). Unlike the knowledge graphs of Section 2.2.3, this graph is small, declared for the task at hand, and spans the text as well as the labels.

![**Figure 3.2.** The token `language:dutch` and its features. Each feature is a token as well, and the role says how the two are related.](figures/fig_3_2_features.png)

### 3.1.2 Roles

A role is a verb that says how the two tokens are related. The division of labor is simple. The role says *how* they relate, and the key of the feature says *what kind of thing* it is. We therefore write `has_property case:upper` rather than inventing a role such as `has_case`. This keeps the number of roles small, while the number of keys can grow freely.

Where possible, we take over the relations of ConceptNet (Speer et al., 2017), which was designed to be independent of any language. Two roles are added, `means` and `expects`:

| Links | Role | Example |
|---|---|---|
| Anything to its properties | `has_property` | `language:dutch` has_property `family:germanic` |
| A concept to a broader one | `is_a` | `concept:apple` is_a `concept:fruit`, `concept:running` is_a `concept:movement` |
| A part to a whole | `part_of` | `concept:wheel` part_of `concept:car` |
| Things that are alike | `similar_to` | `language:dutch` similar_to `language:german` |
| Opposites | `antonym` | `concept:hot` antonym `concept:cold` |
| A word to its meaning | `means` | `word:hond` means `concept:dog` |
| A word to its base form | `form_of` | `word:ran` form_of `word:run` |
| A task to its answer | `expects` | `task:sentiment` expects `sentiment:positive` |

Words are linked to concepts rather than to each other. If "hond" and "dog" both mean `concept:dog`, it no longer has to be declared that they are translations.

A new role is only needed when the same feature could be linked to a token in two ways that mean different things. Cold is the opposite of hot, but similar to chilly, so that takes two roles.

Anyone can add a role, but not for free. A new label can be understood from its features right away. A new role has to be learned from examples first, because it changes how features are read.

### 3.1.3 Polarity and Weight

A feature can carry two numbers, which say different things.

**Polarity** says to what extent the feature holds, from -1 to 1. It is part of what the feature means. Sentiment is a good example. Instead of learning *positive* and *negative* as two unrelated labels, both can be described by one feature, `sentiment:positive`, with a polarity of 1 and -1. A neutral text sits at 0, and a mildly positive one at 0.3.

What -1 stands for depends on the feature. On a scale, such as sentiment or temperature, it is the other end. For a property that is either there or not, it means that it is absent. The two should not be confused with negation in language. "Not hot" does not mean cold, but anything other than hot. That is a range and not a point, and a single number cannot express it.

**Weight** says how much a feature counts compared to others of the same kind. That Dutch resembles German more than English is a statement about weight. On its own, a weight has no effect, since there is nothing to compare it with. A language with a single, distant relative would therefore count as fully similar to it. Similarity only makes sense when several relatives are declared, and it is better to leave out a distant one than to declare it alone.

Both are 1 unless declared otherwise, so a simple feature needs neither. To choose between them, ask what the number compares. If it places the token on a scale of the feature itself, such as how positive a text is, it is a polarity. If it compares the feature with others of its kind, such as which language is most similar, it is a weight.

### 3.1.4 Where Features Come From

Features can come from four places:

| Origin | Example |
|---|---|
| Existing resources | WordNet (Miller, 1995): a dog is an animal. UniMorph (McCarthy et al., 2020): "houses" is a plural |
| Our own definitions | The letter *a* is a vowel, *A* is its upper case |
| Computed from the training data | How often each character occurs in Dutch |
| Learned as a task | Is an apple a fruit? |

The first two are knowledge in the usual sense. The third is a summary of the data, and is computed from the training set only, so that nothing about the test set leaks in. The fourth shows that the line between features and tasks is not fixed. The same fact can be given to the model or asked of it. When it is asked, it is left out of the input, or the task would answer itself.

Characters deserve special mention, because every text consists of them. In a small alphabet, the model sees each letter often enough to learn what it needs. Chinese and Japanese use thousands of characters, many of them rare. There, features such as the radical of a character may say something about it that the data does not.

## 3.2 From Features to One Vector

A model computes with vectors, so a token and all its features have to become one vector. How this happens determines whether declared knowledge is used, ignored, or drowned out.

We set four requirements. The result must not depend on the order of the features. It must work for any number of them, including none. Declared polarities and weights must keep their meaning. And it must be possible to explain what happens to a feature along the way.

Figure 3.3 gives an overview of the merge that meets them. The following sections explain it step by step.

![**Figure 3.3.** From token to vector, for Dutch with three features. Features are grouped by role and key, and each group is averaged. Gates decide, for every number, which share comes from each group and which from the token itself. The numbers are those of Section 3.2.5.](figures/fig_3_3_merge.png)

### 3.2.1 The Identity of a Token

The key and the value each have a learned embedding of half the size of the final vector. Placed side by side, they form the identity of the token:

$$x = [\,E(\text{key})\,;\,E(\text{value})\,]$$

All languages thus share one half of their identity, and differ in the other. A token without features is fully described by its identity, and the rest of this section can be skipped for it.

The key is a concept as well. The embedding of "language" that forms half of `language:dutch` is also the value of `concept:language`, which a task can use to ask for a language.

### 3.2.2 Grouping and Averaging

Features are first grouped by role and by key. All features that say which languages Dutch is similar to form one group, and its family forms another.

Each group is then reduced to a single vector. The polarity $p_i$ of a feature is applied to the value half of its vector, so that a negative sentiment is still a sentiment:

$$x_i = [\,E(\text{key}_i)\,;\,p_i\,E(\text{value}_i)\,]$$

The weights $w_i$ determine the average over the group:

$$a_g = \frac{\sum_{i \in g} w_i\, x_i}{\sum_{i \in g} w_i}$$

Without groups, a token with ten similar languages and one family would mostly be a mixture of languages. With groups, both count once. The weights compare features within a group, and never across groups.

### 3.2.3 Gates and Shares

Not everything a group contains is useful. That Dutch is similar to German suggests that they share grammar, but not that they have the same number of speakers. The model therefore needs a way to use the important parts of a group and leave the rest.

This is the task of the **gates**. Every group has a gate $\gamma_g$ for each number in its vector, which is always above 0. The token itself has gates as well, written $\gamma_0$. The result is a weighted average of the token and its groups, in which the gates are the weights:

$$m = \frac{\gamma_0 \odot x + \sum_g \gamma_g \odot a_g}{\gamma_0 + \sum_g \gamma_g}$$

Here $\odot$ multiplies two vectors number by number, and the division is done number by number as well. Each number of the result is thus an average of its own. One may come almost entirely from the family of Dutch, another from its similar languages, and a third from Dutch itself. Only the share of a gate in the total matters.

The final vector follows from a last step that brings every number between -1 and 1:

$$t = \tanh(m)$$

Taking an average, instead of adding features to the token, has three consequences.

- **The scale does not depend on the number of features.** Every number of $m$ lies between the lowest and the highest of its sources. A token with twenty features takes up the same space as a token with none.
- **What is already known changes nothing.** If the combined value of the features, weighted by their gates, equals the identity of the token, the token keeps its vector.
- **Features can take over where a token has little to say.** Because the token has gates too, its share is not fixed. For a label that never occurred in training, the features are all there is.

An average does have a risk. If unrelated features all count equally, they cancel out, and the result drifts toward zero. In a check with random vectors, the length dropped from 4.0 with one group to 1.0 with 64. When each number came from a single source, the length did not change (Appendix A.20). It is therefore the gates that keep a vector from fading.

The gates are not stored but computed, from the embeddings of the token's key, the role, and the key of the feature:

$$\gamma_g = \exp\big(W\,[\,E(\text{token key})\,;\,E(\text{role})\,;\,E(\text{feature key})\,] + b\big)$$

The weights $W$ and $b$ are learned and shared by all groups, and the exponential makes every gate positive. The gates of the token itself come from the same equation. Its own key takes the place of the feature key, and a learned vector that stands for "itself" takes the place of the role. The gates thus depend on the *kind* of relation, "a language that is similar to a language", and not on Dutch or German. A new language can use them from the start (Figure 3.4).

![**Figure 3.4.** Where gates come from. They are computed from the kind of token, the role, and the kind of feature. The values, such as Dutch or German, play no part, so the same gates serve every pair of similar languages. Numbers are invented.](figures/fig_3_4_gates.png)

Gates also keep roles apart. If all features counted equally, something that is similar to hot and the opposite of cold would get the same vector as something that is similar to cold and the opposite of hot. Because each role has its own gates, the two differ.

### 3.2.4 Features of Features

Since features are tokens, they can have features of their own. Dutch belongs to the Germanic family, and that family is part of the Indo-European languages.

Followed without limit, such links can run in circles: Dutch is similar to German, and German is similar to Dutch. We avoid this by working in levels. At level 0, every token is its plain identity. At level 1, each token is merged with the level 0 vectors of its features, at level 2 with their level 1 vectors, and so on. As each level only reads the previous one, circles do no harm. The levels pass on the averages, and the tanh is applied once, at the end. Figure 3.5 follows one fact through the levels.

![**Figure 3.5.** Features of features. The thick arrows show how the fact that Germanic is part of Indo-European reaches Dutch in two levels.](figures/fig_3_5_levels.png)

In theory, there is no limit to the number of levels. In practice, one or two are enough. Each level adds computation, and distant facts say less and less about the token itself. What the second level offers is that new features can be understood as well as new labels: a language family that never occurred in training still means something if its own features are known.

### 3.2.5 A Worked Example

The table shows the merge for Dutch with vectors of four numbers, one level, and all polarities equal to 1. The first two numbers come from the key, the last two from the value. A share is a gate divided by the sum of the three gates in its column. All numbers are invented.

| Step | | | | |
|------------------------------|-----|-----|-----|-----|
| **Token itself:** `language:dutch` | 1.00 | 0.00 | 0.60 | 0.20 |
| Its gates | 0.80 | 0.50 | 0.10 | 0.40 |
| Its shares | 0.80 | 0.33 | 0.06 | 0.40 |
| **Group A:** has_property `family:germanic` | 0.00 | 1.00 | 0.80 | 0.40 |
| Gates of A | 0.10 | 0.50 | 0.90 | 0.50 |
| Shares of A | 0.10 | 0.33 | 0.50 | 0.50 |
| **Group B:** similar_to `language:german` (weight 0.8) | 1.00 | 0.00 | 0.90 | 0.10 |
| similar_to `language:english` (weight 0.5) | 1.00 | 0.00 | 0.10 | 0.90 |
| Average of B | 1.00 | 0.00 | 0.59 | 0.41 |
| Gates of B | 0.10 | 0.50 | 0.80 | 0.10 |
| Shares of B | 0.10 | 0.33 | 0.44 | 0.10 |
| **Weighted average** of the token, A, and B | 0.90 | 0.33 | 0.70 | 0.32 |
| **Final vector,** after tanh | 0.72 | 0.32 | 0.60 | 0.31 |

The first number says that Dutch is a language, and comes mostly from the token itself. The third comes almost entirely from the features.

### 3.2.6 Alternatives

There are other ways to combine features. We compared them in small checks on made-up data (Appendix A). Such checks show whether a mechanism works, and say nothing about language.

- **Adding everything up** lets large groups drown out small ones. In our checks it did clearly worse than grouping on labels that were described by features only.
- **Adding the gated groups to the token,** and scaling the result to length 1, was our earlier design. It keeps the scale, but it moves a token even if its features say nothing new, and it leaves only the direction of a vector to carry meaning. On made-up labels, the average did at least as well (Appendix A.20).
- **Attention over the features** gives each feature one weight for its whole vector, and lets all features compete. Our shares compete as well, but per number and per group, so that ten similar languages still count as one group.
- **A small network** can learn any combination, but declared polarities and weights lose their meaning in it.
- **Rotating by role,** as in RotatE (Sun et al., 2019), kept roles apart slightly better than gates (93% against 88%). It would be a second mechanism next to the gates, however, and it made no difference in the merge as a whole.
- **A standard graph network,** R-GCN (Schlichtkrull et al., 2018), performed at least as well as our earlier design, and in one setting better (85% against 77% on new labels, although the ranges over five runs overlap). It has not been compared with the average yet. It uses a full matrix for every type of relation. That costs more parameters, and because a matrix mixes all numbers, it can no longer be followed what happens to a declared polarity or weight.

Made-up data cannot decide between the last option and ours. We therefore compare the two on real tasks in Section 4. At equal performance, we prefer the merge described here, because it is simpler. If R-GCN is clearly more accurate, it should take its place. Nothing else in the design depends on this choice.

The parts of the merge are known. Graph attention networks (Veličković et al., 2018) also take a weighted average in which the node itself takes part, with one weight per neighbor. DiSAN (Shen et al., 2018) uses separate weights for every number, to average the words of a sentence. Xu et al. (2016) mix two descriptions of an entity with a gate per number, but learn that gate for every entity, so that a new one has none. CompGCN (Vashishth et al., 2020) combines each neighbor with its relation before adding it to the node. In our merge, the weights depend on the kind of relation only, which is what lets a new token use them. The second difference is what it is used for. In CASPr, the same merge produces the input, the task, and the answer.

It also has a limitation. Features in different groups are averaged, so within a token they cannot change each other's meaning. For the input, the encoder can still combine them. For labels, nothing does.

## 3.3 Describing the Input

### 3.3.1 Characters and Spans

The text itself enters the model as **characters**. Like El Boukkouri et al. (2020), we work with characters so that no word is unknown and no split has to be learned. The price is a longer input and a slower model (Section 2.1.2). Characters are the only part of the input that is always there.

Everything else is a **span**: a token that covers a stretch of text and says something about it. A span can be a word, a name, a sentence, or the whole text:

| Span | What it says |
|---|---|
| `segment:premise` | This sentence is the premise |
| `segment:word` means `concept:dog` | This word refers to a dog |
| `segment:text` has_property `language:english` | All of this is in English |

There is no separate machinery for words, sentences, and documents. They differ in their value, their features, and what they cover. Spans may contain each other or overlap, and there is no fixed hierarchy that has to be filled in.

Spans are only needed where there is something to say. A task can be placed on any stretch of text, whether or not it was declared as a span (Section 3.4). In a small check, declaring every word without saying anything about it made no difference, while declaring what kind of word it is did (Appendix A.16). That check used short texts and few words. In a much larger model trained on real English, marking where subwords begin did help (Gigant et al., 2026), so the question deserves a second look on real text. An input about which nothing is known is therefore just a sequence of characters.

This gives a natural starting point for the experiments. The model without explicit knowledge is not a different model, but the same one with nothing declared.

### 3.3.2 Positions

Characters and spans have one thing in common: each covers a contiguous stretch of text. A character is simply a stretch of length one. CASPr therefore gives every input token a **start** and an **end**, and nothing else. In "a dog runs", the word "dog" runs from 2 to 5 and its first letter from 2 to 3 (Figure 3.6).

![**Figure 3.6.** An input with two spans. The characters are always there. The spans say that one word refers to a dog, and that the whole text is in English. Every token has a start and an end.](figures/fig_3_6_input.png)

These positions enter the encoder through rotary position embeddings (Su et al., 2021), which let attention depend on the distance between two tokens and leave the tokens themselves unchanged. Half of the rotary dimensions represent the start, and the other half the end. Images are commonly treated in a similar way, with one half for each axis (Heo et al., 2024).

From these two distances, the model can work out all other relations: whether a character lies inside a word, whether one word follows another, and which sentence they belong to. With only one number per token, the length of a span would be lost (Appendix A.1).

When an input consists of two texts, positions run on from the first to the second. The model can thus tell which text came first, which carries a risk. It may learn that the first text is the premise, and ignore the declaration that says so. The experiments in Section 4 test for this by shuffling the order.

### 3.3.3 Placeholders

A span does not need to contain any characters. The sentence "I ate a [means concept:fruit]" has a **placeholder** where a word would be: a token with features and a position, but without characters.

Placeholders serve two purposes. A template such as "a [means concept:animal] runs" states in one example what would otherwise take many (Figure 3.7). And text from which names or places were removed can still be used for training, because the placeholder says what was there.

A placeholder is not a special symbol with a meaning of its own to be learned. `concept:fruit` is the same token that describes the word "apple" elsewhere, which means `concept:apple`, which is_a `concept:fruit`. The template teaches the pattern, and other tasks teach which words fit it. Whether the model connects the two is an empirical question, which we test in Section 4.

![**Figure 3.7.** One template and some of the sentences it stands for. The link between them is that a dog, a cat, and a horse are animals, which the model has to learn from other tasks or be told.](figures/fig_3_7_placeholder.png)

A placeholder does need a length. Without one, two neighboring placeholders would have no order. If it is much shorter than a real word, the text around it is closer together than the model will see in practice. In our check, placeholders of realistic length transferred far better to real words than those of length zero or one (Appendix A.5). We draw the length from the training data, or let the user provide it. For redacted text it should not be the true length, which can help to identify what was removed (Bland et al., 2023).

### 3.3.4 The Encoder

The tokens of the input are read by a standard transformer encoder. It does not know which task will follow. This has a practical advantage, since the input is encoded once and any number of tasks can use it. It also has a consequence for the features: their gates cannot depend on the task. What matters for one task and not for another has to be decided when the task reads the encoded input.

The encoder does not have to be as wide as the features. Tokens are embedded and merged at one size, and a dense layer brings them to the size of the encoder. This keeps what is known about tokens apart from the network that reads them. Embeddings that were learned with one model can therefore serve as the start of another.

## 3.4 Performing a Task

### 3.4.1 A Task Is a Token on the Text

A task is what we ask about a text. It is a token, such as `task:language_identification`, with features that describe what is being asked. To use it, we give it a start and an end, just like any other token in the text. The task says *what* is asked, the position says *about what*:

| Task | Placed on |
|---|---|
| Which language is this text in? | The whole input |
| Which word class is this? | One word |
| What is the first letter of this name? | The stretch that the name covers |

Attention from this token over the encoded input yields a single vector, the **projection** (Figure 3.8).

![**Figure 3.8.** A task reads the encoded text. The task asks for the word class of "dog", and takes most from the characters of that word. The weights are invented.](figures/fig_3_8_attention.png)

No separate function is needed to combine the task with the text. This is the same idea as in DAB-DETR (Liu et al., 2022), an object detector in which every query consists of content and a box in the image. There, the box is learned. In CASPr, it is declared.

An alternative is to mix the task token with the encoded vector of the word it is about. In our check, that learned more slowly. It also failed to learn a new task once the encoder was frozen, which a task with a position did with ease (Appendix A.2).

### 3.4.2 One Mechanism for Different Tasks

With this mechanism, tasks differ in only three ways: which token is used, where it is placed, and what the projection is compared with.

| Kind of task | Placed on | Compared with |
|---|---|---|
| Classification | The whole input | Labels |
| Sequence tagging | Each word or character | Labels |
| Sentence pairs | Both sentences | Labels |
| Extraction | The whole input | Positions in the text |
| Generation | Right after the input, once per character | Characters |

The last row differs from the others in that the answer is not a choice from a list of labels. It is described next.

### 3.4.3 Producing Text

Making a word plural or translating a sentence means producing something that is not in the input. What should be produced is declared in the same way as everything else, as a feature of the task:

| Input | The task expects | Output |
|---|---|---|
| "house" | `number:plural` | "houses" |
| "house" | `language:french` | "maison" |
| "house" | both | "maisons" |

The language of the source needs no declaration in the task, because it is a feature of the input. Nor is a separate role needed for translating from one language or into another.

The task is then placed right after the input, once for every character to be produced. The candidates are all characters, plus one that marks the end. The input itself is encoded only once.

How the characters are asked for is a choice, and the design allows for several strategies (Figure 3.9). **One at a time** means that each step sees the characters chosen before it, which takes as many steps as there are characters. **All at once** takes a single step for the whole text, but the characters do not know about each other. Working **in rounds** starts all at once, and then asks for the least certain characters again, while the others stay in place.

![**Figure 3.9.** Three ways to produce the word "maison". Dark cells are chosen in that step, light cells were chosen before, and pink cells are the least certain ones, which are asked for again.](figures/fig_3_9_producing_text.png)

The strategies share the same model, the same task, and the same candidates. They differ in what each step can see, both in training and in use. The difference matters most when there are several correct answers. Without knowing each other's choices, characters easily become a mixture of two translations, as Gu et al. (2018) describe. In a first check in which every word had two correct translations, producing one character at a time was the only reliable strategy. With a single correct translation, working in many rounds was nearly perfect on short texts as well (Appendix A.17). Which strategy fits best depends on the task and on the speed that is needed, so we compare them on real data in Section 4.

Two limits hold for all of them. Producing long texts by character is slower than by subword, which is the known price of working with characters (Section 2.1.2). And a model should not be expected to produce texts longer than those it was trained on: in our check, a model trained on texts of up to six words broke down at nine.

Finally, expectations do not combine by themselves. In a second check, a model learned to translate and to make plurals, but never both at once. When asked for both it failed, although asking for one and then the other worked every time (Appendix A.18). Whether training on some combinations makes others work is something we test in Section 4.

### 3.4.4 Tasks about Two Texts

Many tasks ask how two texts relate. The input then contains both, the task covers both, and only the task changes:

| Pair | Task |
|---|---|
| "maandag", "Monday" | Is this a translation? |
| "big", "large" | Do these mean the same? |
| "dog", "animal" | Is the first a kind of the second? |
| "a dog runs", "an animal runs" | Does the first entail the second? |

The last two show why it is worthwhile to treat words and sentences alike. Entailment often depends on knowing that a dog is an animal, which can be taught with word pairs that are cheap to obtain. The same task can be used at both levels.

Judging a pair does not replace the task it is derived from. Recognizing a translation is easier than producing one. It is, however, a cheap source of training examples that teaches part of what the harder task requires.

### 3.4.5 Tasks That Inform Each Other

Tasks about the same text need not be performed in isolation. After reading the input, tasks that are asked together can attend to each other. Whether "chat" is a noun for a cat or a conversation depends on the language of the text, so the task about meaning can benefit from the one about language. During training, these connections are randomly blocked, so that every task keeps working on its own.

This mirrors what features do for tokens. Tokens are connected through what is declared about them, tasks through attention. There is an important difference, however: the first connection is declared and the second is learned. We therefore see it as a useful property of the design, and not as explicit knowledge.

## 3.5 Answering by Distance

### 3.5.1 The Nearest Candidate

An answer is chosen by comparing the projection with every candidate, and taking the nearest. Candidates are tokens too, so their vectors are computed from their features in the same way as those of the input. The projection is therefore brought back to the size of the features, kept between -1 and 1 like the candidates, and compared with them there. Two labels can thus also be compared with each other, without any text. The distance is divided by the square root of the size of a vector, so that it means the same in a small and a large model. Vectors are not scaled to a fixed length, so both their direction and their length count.

There is no output layer with a fixed number of classes. The candidates are declared with the task, which can be used with all labels, a selection of them, or labels that did not exist during training.

This is where describing labels pays off. In prototypical networks (Snell et al., 2017), a class is placed by the average of its examples. In CASPr, it is placed by its description, for which no examples are needed. ZSL-KG (Nayak and Bach, 2022) does the same with a general knowledge graph.

### 3.5.2 Learning Objective

During training, the right answer $t_y$ should be nearer to the projection $z$ than any other candidate $t_j$. Every candidate that is nearer than the right answer adds to the loss, by how much nearer it is:

$$\mathcal{L} = \sum_{j \neq y} \max\big(0,\; d(z, t_y) - d(z, t_j)\big)$$

Here $d$ is the distance. If the right answer is at 0.9 and two wrong ones are at 0.5 and 0.7, the loss is 0.4 + 0.2. Each pair in the wrong order is thus a signal of its own. A task with many candidates gives more signals from the same example, and an ordering in tiers gives more still (Section 3.5.3).

Once the right answer is nearest, the loss is zero, and the model stops learning from this example. It does not matter by how much, because the prediction is the same. This differs from the loss of Weston and Watkins (1999), which also sums over all wrong classes but asks for a margin. A margin makes a prediction more pronounced, and may make it more robust. Leaving it out may prevent overfitting, because training on an example ends as soon as it is right. Which of the two matters more is a question for the experiments. In a model with many tasks this is useful: tasks that have been mastered no longer pull on the shared parameters.

As in collaborative filtering, both sides move. The projection moves toward the right answer, and the answer toward the texts it fits. Through its features, so do all related answers. Figure 3.10 shows the effect.

![**Figure 3.10.** What training does, in two dimensions. Left: the right answer, Dutch, is further away than German. Right: the right answer is nearest, so the loss is zero. Positions are invented.](figures/fig_3_10_training.png)

### 3.5.3 Orderings

Some mistakes are worse than others. Taking Dutch for German is more understandable than taking it for Japanese. Where such knowledge exists, the loss accepts an ordering in tiers instead of a single right answer:

> Dutch, then { German, English }, then { French, Spanish }, then { Japanese }

Every candidate in an earlier tier should be nearer than every candidate in a later one. Nothing is said about the order within a tier. A single right answer is the special case with two tiers.

Orderings are optional, and we do not test them in this thesis. Related labels already lie close together because they share features, so an ordering may add little.

### 3.5.4 Adding Something New

A new label is added by declaring its features, which give it a position right away (Figure 3.11). No layer has to be extended and no parameter has to be added, apart from an embedding for its value, which can be left out until there are examples to learn it from. Once there are, that embedding can be tuned first, before anything that is shared with other tasks is changed. A new task is added by declaring a task token and its candidates, and a new language by describing it in terms of those already known.

![**Figure 3.11.** A new label. Dutch is described by three features, and the merge places it near the languages it resembles, before there is a single example. Positions are invented.](figures/fig_3_11_new_label.png)

How well this works depends on what is declared. A label with two features shared by ten others cannot be told apart from them. Something that has nothing in common with what the model knows cannot be described to it at all.

## 3.6 Steering through Data

Because features are data, they can be changed without retraining. This offers several ways to influence a prediction:

| Way to steer | Example |
|---|---|
| Change what is known about the input | Declare that a word is the name of a city |
| Add a hint to the task | Ask for the language, expecting `family:germanic` |
| State how likely each answer is | expects Dutch with weight 0.6, German with 0.3, French with 0.1 |
| Say what to produce | Ask for a translation, expecting `language:french` |
| Change the candidates | Leave out answers that are impossible |
| Combine tasks | Ask for the language along with the word class |
| Ask more than once | With different hints, and average the distances |

All of these use the mechanisms described above. Combining tasks is the least direct of them, because how one answer influences another is learned and not declared. Asking more than once is cheap, because the text is encoded only once.

One might object that a prompt can do the same. A prompt can indeed say anything, while a feature can only say what the schema has a place for. In return, a fact has one form. "It is probably Dutch" can be phrased in endless ways, all of which a model must learn to treat as the same. The feature `expects language:dutch` has to be learned once.

Steering does have to be trained for. A model that has never seen a hint will not know what to do with one, and a model that has only seen correct hints will learn to copy them. Hints are therefore often left out during training, and sometimes wrong.

## 3.7 Training on Many Tasks

All tasks share the encoder, the merge, the attention over the input, and the embeddings of every key, value, and role. Nothing is reserved for a single task except the value of its own token and those of its labels.

Each batch contains examples of several tasks. How often each task appears affects the outcome. Sampling tasks equally is the simplest option, but earlier work has found it to be worse than taking the size of each dataset into account (Raffel et al., 2020; Weller et al., 2022). Neither option looks at the model. A task that was solved long ago keeps taking up as much room as one that is still being learned.

We therefore let the mix depend on how settled a task is. At regular intervals, the model answers the same small set of held-out examples for every task. A task whose answers keep changing is still being learned, and is sampled more often. A task whose answers stay the same is sampled less, but never below a minimum, so that it is not forgotten. If its answers start to change again, its share rises by itself. Figure 3.12 shows the cycle.

![**Figure 3.12.** Adaptive mixing of tasks. Left: the cycle that is repeated during training. Right: the accuracy on difficult tasks in our check, after the same number of steps, as the mean of five runs (Appendix A.19).](figures/fig_3_12_mixing.png)

Two details matter. The first is what to compare. The projections themselves turned out to be a poor signal in our check, because those of solved tasks keep moving along with the shared network. Whether the *answer* changed was a much better one. The second is that settled does not mean solved. Swayamdipta et al. (2020) show that some examples are answered consistently, but wrongly. A task that has come to rest at a low score is not finished, so the score has to be monitored as well.

This mixing is meant to speed up training, not to change what is learned. In the check, difficult tasks reached 85% instead of 59% after the same number of steps, and no task became worse (Appendix A.19). Whether that holds on real tasks is tested in Section 4, against equal sampling and sampling by size.

## 3.8 What the Design Does and Does Not Claim

None of the parts described here is new. Embeddings with features, knowledge graphs, gates, attention, and classification by distance all have a history, which Section 2 describes. What CASPr adds is that they work on one kind of token, so that what is declared once can be used everywhere.

The design makes some things possible. It does not show that they are worthwhile. Three points in particular cannot be settled by argument:

- whether features carry meaning, or act as mere names;
- whether roles help, given that a related model showed no clear gain from typed relations (Nayak and Bach, 2022);
- whether features still matter once there is enough data. In our own check on made-up data, their advantage for known labels disappeared as the number of examples grew (Appendix A.10).

Section 4 describes how we test them.
