# 2. Related Work

*Draft 13. New since draft 12, after a wider search: Schema Prompt (2.4.4), compositional outputs and multi-task label embeddings (2.5.1), factorized tasks and languages (2.3.3), adaptive mixing (2.6.1), and a more precise claim in 2.9.2. New since draft 10: 2.2.3, graph-based labels in 2.5.2, and 2.4.5. See `literature/references.md` for the sources, and `literature/reading-notes.md` for what they say.*

Section 1 argued that models are rarely told what is already known about the input, the task, or the answer. Each of these gaps has been addressed before, largely apart from the others. This section reviews that work with two questions in mind: what has been declared explicitly, and when did it help?

Sections 2.1 to 2.3 cover the input, from characters to languages. Sections 2.4 and 2.5 cover the task and the answer. Sections 2.6 to 2.8 turn to what a unified representation should make possible: learning many tasks together, learning from redacted text, and steering predictions. Section 2.9 brings these together and positions CASPr among them.

## 2.1 Alternatives to Subword Tokenization

Subword tokenization, through BPE (Sennrich et al., 2016) or unigram models (Kudo, 2018), is efficient but opaque. The model receives an index, not a word with internal structure.

### 2.1.1 Models Without a Tokenizer

A growing line of work removes the tokenizer altogether. The approaches differ in what replaces it:

- **Raw units.** ByT5 (Xue et al., 2022) processes bytes, and PIXEL (Rust et al., 2023) renders text as images.
- **Words built from characters.** CharacterBERT (El Boukkouri et al., 2020) composes each word representation from its characters.
- **Learned groups.** Charformer (Tay et al., 2022), BLT (Pagnoni et al., 2025), and H-Net (Hwang et al., 2025) learn to group characters or bytes into larger units.

At scale, the results are convincing. BLT and H-Net match strong subword models, and Bolmo converts existing subword models into byte-level ones that come close to the original on most tasks (Minixhofer et al., 2025).

### 2.1.2 The Cost for Small Models

For small models, the evidence is mixed. ByT5 outperforms its subword counterpart at its two smallest sizes. BLT, on the other hand, trails subwords when little is spent on training, and Charformer remains well behind a larger subword model in zero-shot transfer between languages.

The cost in speed is better established. The sequences of ByT5 are about four times as long as those of its subword counterpart, and it is slower at inference: 1.5 to 2.6 times on single words, 3.7 to 6.4 times when summarizing articles, and up to 9.5 times on sentence pairs (Xue et al., 2022). Its authors consider this acceptable where response time is not critical. Learned groups are largely an attempt to win the time back.

Subwords also have real advantages. In controlled experiments, Gigant et al. (2026) find that they increase training throughput, and that their boundaries are useful when provided to a byte-level model as an explicit prior.

**For CASPr.** Working with characters has a cost, and it is not certain that a small model can afford it. At the same time, structure above the character is worth having, as long as it is given openly rather than hidden in the vocabulary. Most of the work above changes the *unit* of the input, not what the model is told about it. CASPr also starts from characters, and accepts that they are slower. What it adds is a way to say something about them, and about the words and sentences they form, wherever something is known.

## 2.2 Explicit Linguistic Knowledge in Neural Models

Whether neural models benefit from being told what linguists already know is an old question. The answer seems to depend on how much the model could have learned by itself.

### 2.2.1 Where Knowledge Helps

The clearest evidence comes from natural language inference (NLI). Chen et al. (2018) added five WordNet relations, among them synonymy, antonymy, and hypernymy, to a strong NLI model:

| Setting | Without relations | With relations | Difference |
|---|---|---|---|
| SNLI, all training data | 88.0 | 88.6 | +0.6 |
| SNLI, 0.8% of the data (about 4,000 examples) | 62.4 | 72.6 | +10.2 |
| Test set of simple lexical inferences | 65.6 | 83.5 | +17.9 |

*Accuracy in percent, from Chen et al. (2018).*

Knowledge that looks unnecessary at scale turned out to be valuable without it.

Other work points in the same direction. Keita et al. (2025) turn grammatical rules into negative examples for translation into African languages. The gains are large for models that hardly know these languages, and small for a model that already does. Lists of known entities, used as features, improve named entity recognition in low-resource languages (Rijhwani et al., 2020).

Pretraining has not made the question obsolete either. KnowBert (Peters et al., 2019) and Balaur (Mircea and Cheung, 2023) both improve on BERT by adding lexical knowledge.

### 2.2.2 Where It Does Not

Explicit knowledge is no guarantee of success, however.

**Gains can be modest.** Sennrich and Haddow (2016) showed that linguistic features still help a neural translation model, but only by 0.6 to 1.5 BLEU.

**More is not always better.** The model of Chen et al. (2018) improved in every category of the lexical test set except synonyms, and extending its five relations to fifteen brought nothing further. In the BabyLM challenge, where models learn from at most 100 million words, several submissions that built in linguistic structure gained little or nothing (Warstadt et al., 2023). In a later edition, morpheme-based tokens helped considerably on some tasks and hurt on others (Bölücü and Can, 2025).

**Words are not sentences.** After fine-tuning on SNLI, Balaur does clearly better where hypernymy decides the inference (76.9% against 65.5%), but not when the sentence is negated, which reverses it. That a dog is an animal does not settle what "no dog" says about animals.

### 2.2.3 Knowledge as a Graph

Knowledge of this kind has long been written down as a graph, with concepts as nodes and relations as edges. WordNet is one example. ConceptNet (Speer et al., 2017) is a larger one: a multilingual graph with over 21 million edges and a fixed set of 36 relations, such as *IsA*, *PartOf*, and *SimilarTo*. There are three common ways to bring such a graph into a model.

**Adjusting vectors.** Retrofitting (Faruqui et al., 2015) moves each trained word vector toward its neighbors in the graph. This improved word similarity in most settings, but made syntactic analogies worse, and it treats all relations alike.

**Learning from the edges.** Knowledge graph embeddings look for vectors that fit the relations themselves. In RotatE (Sun et al., 2019), a relation rotates the vector of one concept onto that of another.

**Reading the neighbors.** Graph networks compute the vector of a node from its own vector and those of its neighbors, in one or more rounds. R-GCN (Schlichtkrull et al., 2018) gives every type of relation its own transformation. CompGCN (Vashishth et al., 2020) gives every relation a vector as well.

K-BERT (Liu et al., 2020) skips vectors for the graph altogether and inserts facts into the sentence as extra words. It improves slightly over BERT on specialized Chinese tasks, while general tasks gain little or nothing.

**For CASPr.** In these studies, knowledge enters through a mechanism designed for one purpose: extra input embeddings for translation, modified attention for inference, entity linkers for pretrained models. CASPr asks whether one general mechanism can take their place. A hypernym, a language family, and the part that a sentence plays are all declared with the same kind of token. A token and its features form a small graph, and turning them into one vector is a form of reading the neighbors. The difference lies in where the result is used: as input, as task, and as answer of one text model. That also makes it possible to ask, for each kind of feature, whether it was worth declaring.

## 2.3 Transfer Across Languages

### 2.3.1 Relations That Emerge

Multilingual BERT can be fine-tuned for a task in one language and applied to it in another, and does so best between typologically similar languages (Pires et al., 2019). Part of the explanation is that models develop similar intermediate representations for equivalent inputs, in a space that is shared but anchored in the dominant language of the training data (Wu et al., 2025).

This transfer has two weaknesses. The knowledge can be present and still not arrive: Wang et al. (2025) show cases where the correct answer is available in the middle layers and lost in the final ones, where the model moves to the target language. Sharing also has a price. At a fixed model size, XLM-R benefits from additional languages up to about fifteen, after which performance declines. Its authors consider this most relevant for those with modest computational budgets (Conneau et al., 2020).

### 2.3.2 Relations That Are Declared

A smaller line of work states how languages are related. UDapter (Üstün et al., 2020) generates the adapters of a multilingual parser from 289 typological features. Its ablation compares these with embeddings that are learned from scratch:

| How the language is described | Languages with training data | Languages without |
|---|---|---|
| Declared features | 87.3 | 36.5 |
| Learned embedding | 87.1 | 9.0 (average of all) |
| Learned embedding of a related language | | 20.4 |

*Labeled attachment scores, from Üstün et al. (2020).*

With training data, it hardly matters how a language is described. Without it, learned embeddings do not extend to the new language, and declared features do. The gain over a plain shared model that knows nothing about the language is small, however.

### 2.3.3 The Limits of Declaring

Related studies show where this stops working:

- **No relatives, no gain.** MAD-G (Ansell et al., 2021) also generates adapters from typology. It helps most for languages that took part in its own training, and no longer helps when a new language has no close relative there.
- **Gains can come at a cost.** LinguAlchemy (Adilazuarda et al., 2024) improves on unseen languages at the expense of those seen in training.
- **Features can be mere names.** Scholivet et al. (2019) find that typological features help a parser only slightly more than a plain language label (67.6 against 66.9), and that the language can almost always be read off the features.

Two approaches go further in another direction, and combine languages with tasks. Ponti et al. (2021) learn one vector per task and one per language, and predict the classifier for a combination that never occurred in training. This improves on a strong baseline by about one point. Hyper-X (Üstün et al., 2022) generates adapters for such combinations. Both learn their vectors freely, so a language without any data has no place in them.

**For CASPr.** Three lessons follow. Declared features matter most where data is absent. They help by relating the new to the known, not by themselves. And a gain from features only counts as knowledge if it exceeds what a mere label would give. CASPr builds on these insights, but does not treat language as a special case. A language is a token with features, like any label, task, or word.

## 2.4 Representing the Task

### 2.4.1 One Format for Every Task

decaNLP (McCann et al., 2018) cast ten tasks as question answering, and T5 (Raffel et al., 2020) cast every task as text generation, identified by a textual prefix. This made a single model possible for all of them, at the price of fitting every task into the same mold. It did not remove the conflicts between tasks, which Mueller et al. (2022) find to be no smaller than in models with separate outputs.

Their results also show what the prefix is worth. A model that was not told which task to perform scored 51.0 on average, against 75.6 with one fixed prompt per task. Offering several wordings of each prompt lowered the score again, to 73.7. Saying what the task is mattered. Saying it in many ways did not help.

Instruction-following models (Wei et al., 2022) take the opposite route, and need the scale described in Section 1.4. Later models managed with a few billion parameters (Scialom et al., 2022), which is still far from small. The results of Wei et al. also contain a warning for any alternative, including ours: merely naming the task worked less well than describing it.

### 2.4.2 Querying a Shared Encoding

Perceiver IO (Jaegle et al., 2022) takes a different approach. It encodes the input once, and obtains outputs of any size by querying that encoding through cross-attention. Each query is a learned vector, tied to the output it produces.

In object detection, DAB-DETR (Liu et al., 2022) splits a query into two parts, what to look for and a box that says where.

Queries can also inform one another. In dialogue systems, the intent of an utterance and the slots it mentions are often predicted jointly, because the two are correlated (Zhu et al., 2023).

### 2.4.3 Declaring What Each Part Is For

A separate line of work asks how a model should know what each part of its input is for. The question has become urgent for LLMs, where confusing data with instructions is a security risk.

Instructional Segment Embedding (Wu et al., 2025b) adds a learned embedding that marks whether a token is an instruction or data. ASIDE (Zverev et al., 2026) rotates the embeddings of data tokens instead, and reports that this distinction survives better through the layers of the model. Both move this information into the representation of every token, although Wu et al. obtain their best results by keeping the delimiters as well.

### 2.4.4 Schemas

GLiNER2 (Zaratiana et al., 2025) lets the user describe the task directly. It is an encoder of about 205 million parameters that performs entity recognition, classification, and structured extraction on ordinary hardware, given a schema of names, types, and optional descriptions.

It shows that small, general models are practical. It also builds on a pretrained encoder and on training data that was annotated or generated by an LLM. The schema itself is passed as text, separated by special tokens whose meaning is learned, and relations between labels are not modeled.

Schema Prompt (Zhong et al., 2022) comes closest to describing a task in the way we intend. Every input is written as a set of keys and values, such as *premise*, *hypothesis*, and *options*, together with the format of the task and the type of output. Each key has its own learned vectors, which are shared by all tasks that use it. On 16 tasks that were not seen in training, this reaches 49.2 on average, against 40.9 for prompts in natural language. A new combination of known keys also works better than a new prompt. Generalization weakens when the keys themselves are new, because a key is a learned symbol without a description.

### 2.4.5 Producing Text

Not every answer can be picked from a list. When text has to be produced, a model can work word by word or all at once, and the choice is a trade between quality and speed.

Producing everything at once is much faster, but the parts no longer know about each other. If a sentence has two good translations, the model may combine the beginning of one with the end of the other. Gu et al. (2018) call this the multimodality problem. Their model was up to 15.6 times faster than its word-by-word teacher, and scored 2 to 5 BLEU lower.

A middle way is to work in rounds: produce everything, then replace the least certain words while looking at the others. With Mask-Predict (Ghazvininejad et al., 2019), English to German improved from 18.1 BLEU after one round to 27.0 after ten, against 27.7 for a comparable model that works word by word. Part of this depends on learning from the output of such a word-by-word model. Without it, ten rounds reach 24.6.

**For CASPr.** CASPr queries a shared encoding, as Perceiver IO does, but its query is the task itself: a token that names the concept being asked for, placed on the stretch of text it is about. Following the warning above, a task should carry informative features, and not only a name. What a part of the input is for is declared by a token over that part, so that premise, hypothesis, question, and source form an open set. Tasks that are asked together can attend to each other. And text can be produced with any of the strategies above, since they differ only in how the characters are asked for.

## 2.5 Representing the Answer

Standard classifiers treat labels as categories without description, so they cannot generalize to labels they have not seen (Pappas and Henderson, 2019). There are several ways to give labels meaning.

### 2.5.1 Labels in the Same Space as Text

Several models place labels and inputs in one space:

- Augenstein et al. (2018) do so for the labels of different tasks, and find that labels with a similar meaning end up close together.
- LEAM (Wang et al., 2018a) embeds labels alongside the words of the text.
- GILE (Pappas and Henderson, 2019) learns a joint space from label descriptions.
- UniST (Huang et al., 2022) covers several typing tasks at once, with labels and task descriptions expressed in words.
- Zhang et al. (2017) embed the labels of several classification tasks from their words, so that a new task can be tried without training.

A shared space for inputs and labels is therefore not new. In these models, however, labels are learned as symbols or described in words.

Pappas et al. (2020) take a further step for language modeling. The vector of a word is composed from its characters, its WordNet relations, and its definition, and the same composition serves the input and the output. It improves on models that learn a vector per word, most of all for less frequent words, and can give a probability to words it has never seen. This is close to what we do with labels, for one task and with all relations averaged into one.

### 2.5.2 Labels Described by Their Properties

Three other traditions describe labels by what they have in common. Where labels form a known hierarchy, using it improves results on rare and unseen labels, beyond what their descriptions offer, at a small cost for frequent ones (Rios and Kavuluru, 2018). In computer vision, a class that was never seen can be recognized because its *attributes* are known (Lampert et al., 2009).

Labels can also be placed by a knowledge graph. Wang et al. (2018b) predict classifiers for unseen image classes from their neighbors in WordNet, and show that a random graph brings results down to nearly chance. ZSL-KG (Nayak and Bach, 2022) does the same with ConceptNet, also for text: on two unseen intents it reaches 89.0%, against 80.0% for the best specialized method. Its main model does not appear to use the type of a relation, and a variant that does was no better on text and clearly worse on images. Whether typed relations help is therefore an open question, not a given.

Recommender systems face the same problem whenever a new item has no history. LightFM (Kula, 2015) represents users and items as the sum of the embeddings of their features, so that a new item can be recommended immediately and refined as data arrives.

### 2.5.3 Learning by Distance

Once labels have a position, prediction can become a matter of distance. Prototypical networks (Snell et al., 2017) represent each class by the average of its examples and assign new inputs to the nearest one. Without examples, they compute the position of a class from its attributes instead. SetFit (Tunstall et al., 2022) fine-tunes sentence encoders contrastively and performs well with very few examples per class.

Positions can also be adjusted afterwards. Müller et al. (2022) embed texts and labels with one encoder and then tune *only the label embeddings*. This is cheap and lets many tasks share the encoder, but scores about five to six points below fine-tuning the full model.

**For CASPr.** CASPr combines these ideas. It predicts by distance, places a label by its declared features as soon as it exists, and can refine that position with examples. What it adds is that the attributes are not a separate description of the classes, but the same tokens that describe the text and the task. Its objective asks only that the correct answer be closer than the others. It belongs to the family of margin losses used in multi-class classification (Weston and Watkins, 1999) and learning to rank (Joachims, 2002), and in UniST.

## 2.6 Learning Many Tasks Together

### 2.6.1 At the Same Time

Tasks can help each other, since they may share structure (Caruana, 1997). They can also get in each other's way. In decaNLP, the joint model fell behind separate models on most tasks (McCann et al., 2018), and Weller et al. (2022) find that training on all available tasks at once is almost always worse than combining them in pairs. The cost need not be large: UniST loses less than one point on each of its three tasks when they are trained jointly (Huang et al., 2022).

Much depends on how tasks are mixed. Drawing equally from every task scored well below drawing by dataset size, both in Weller et al. (2022) and in T5 (Raffel et al., 2020).

The mix can also change during training. Jean et al. (2019) give more room to tasks that lag behind their own single-task score. On two translation tasks, this worked about as well as a well-chosen fixed mix, but not better. Pilault et al. (2021) prefer the examples about which the model is most uncertain. With a pretrained model on the GLUE tasks, they report faster training and a higher score.

### 2.6.2 Which Tasks Belong Together

Caruana (1997) called the definition of relatedness one of the most important open problems, and intuition remains a poor guide. In computer vision, seemingly close tasks can combine badly (Standley et al., 2020). In NLP, Padmakumar et al. (2022) find that tasks with the same form of output make a good set, while a mismatched set can do real harm.

The evidence also conflicts on the case that matters most to us, learning from little data. Caruana (1997) reports that sharing helps most when data is scarce, and AdapterFusion gains most on small datasets by drawing on tasks with more data (Pfeiffer et al., 2021). Standley et al. (2020) find the opposite.

### 2.6.3 Adding Tasks Later

Neural networks tend to lose what they learned before when they are trained on something new, a problem known as catastrophic forgetting (Kirkpatrick et al., 2017). It affects languages as well as tasks. Adding up to 51 languages one by one leaves a model 4 to 17 points below training on all of them together (Winata et al., 2023).

Two remedies are common. One is to leave the shared model untouched and add small task-specific modules (Pfeiffer et al., 2021). The other is rehearsal. Scialom et al. (2022) teach a pretrained model eight new tasks in a row, and it forgets almost nothing as long as 1% of the earlier data is repeated. A model without pretraining, however, degrades even then, so a model trained from scratch cannot take this for granted.

**For CASPr.** CASPr makes one form of relatedness explicit, because tasks that involve the same concepts share the same tokens. Whether that makes tasks help each other more than they hurt each other is our second research question. It also offers a third remedy against forgetting: a new label, task, or language can first be described with existing features and then tuned at the level of its own tokens, before the shared model is touched at all. How far this goes is our third research question.

## 2.7 Templates, Placeholders, and Redacted Text

### 2.7.1 Replacing Words With Slots

Replacing specific words with a slot is common practice. Dialogue systems replace slot names and values with generic symbols, known as delexicalization, so that a model can handle values it has never seen (Henderson et al., 2014; Mrkšić et al., 2015). Anonymization masks personal information to protect the people a text describes. Most systems delete it or insert a category such as `[PERSON]`, although a less specific description would preserve more of the meaning (Pilán et al., 2022).

### 2.7.2 Learning From Redacted Text

Classifiers trained on original text lose little when applied to redacted text (Saha et al., 2026). The reverse is harder. Two studies train an entity recognizer on text in which entities had been replaced, and test it on real text:

| Study | Trained on original text | On realistic replacements | On type markers |
|---|---|---|---|
| Sadani and Kumar (2026), synthetic documents | 96.0 | 65.6 | 0.0 |
| Berg et al. (2019), Swedish clinical text | 89.5 | 61.5 | not tested |

*F1 on original text. For Berg et al., the better of two models.*

With type markers, the model finds nothing at all. It had learned to recognize the marker, not what the marker stood for. Realistic replacements do better, but still at a price, and both studies point to a lack of variety in the replacements.

**For CASPr.** This illustrates the argument of this thesis. To that model, `[PERSON]` was a new symbol without any connection to real names. In CASPr, a placeholder carries the same features that describe real words, so that what is learned from one can apply to the other. Whether this connection is strong enough in practice is tested in Section 4.

## 2.8 Steering Predictions

Adjusting a model's behavior without retraining is mostly studied for generation. CTRL (Keskar et al., 2019) conditions a language model on control codes placed before the text, and shows by example that codes can be combined in ways not seen during training. More recent work changes the internal activations of a trained model to push it in a chosen direction. In a broad comparison, Xu et al. (2026) find that prompting still outperforms such methods overall, and that activation-based control weakens as the desired behavior becomes more specific.

Both approaches act from the outside. A prompt relies on the model's interpretation of a sentence, and an activation vector on a direction that must first be found.

**For CASPr.** CASPr offers a third option. The knowledge a prediction depends on is part of the input as declared features, and can be changed directly. This is limited to what the features can express. Whether it is predictable within those limits is our fourth research question.

## 2.9 CASPr as a Unifying Approach

### 2.9.1 The Closest Work in Each Area

For each part of a task, there is work that already does much of what CASPr sets out to do.

**The input.** Sennrich and Haddow (2016) attach linguistic features to every input token, each with its own embedding. This is the closest to how CASPr describes its input. Their features stop there: the task is fixed, and the output remains a vocabulary of plain symbols.

**The task.** GLiNER2 (Zaratiana et al., 2025) lets the user declare what is being asked, and serves several tasks with one small model. This is the closest to how CASPr treats a task. Its declaration is text, however, whose meaning a pretrained encoder has to supply.

**The answer.** Prototypical networks (Snell et al., 2017) can place a class by its attributes and predict by distance. This is the closest to how CASPr treats a label. The attributes describe the classes only, and play no role in the input or the task.

### 2.9.2 One Description for All Three

CASPr brings these three together. The table summarizes what related approaches declare, and in what form.

| Approach | About the input | About the task | About the answer |
|---|---|---|---|
| Sennrich and Haddow (2016) | Linguistic features | | |
| Chen et al. (2018) | Lexical relations | | |
| UDapter (2020), MAD-G (2021) | Typology of the language | | |
| Hyper-X (2022) | Learned language embedding | Learned task embedding | |
| Instructional Segment Embedding, ASIDE | What each token is for | | |
| T5, instruction following | | Text | Text |
| Schema Prompt (2022) | Learned keys | Learned keys | Text |
| LEAM, GILE, label tuning | | | Label words or descriptions |
| Pappas et al. (2020), language modeling | Characters, relations, definitions | | Characters, relations, definitions |
| UniST (2022) | | Text description | Label words |
| GLiNER2 (2025) | | Schema | Names and descriptions |
| Attribute-based classification, vision | | | Features |
| ZSL-KG (2022) | | | Neighbors in a knowledge graph |
| LightFM (2015), recommendation | Features | | Features |
| **CASPr** | **Features** | **Features** | **Features** |

Each column has been filled before, and several approaches fill two. Schema Prompt comes nearest to filling all three. Its keys name the parts of the input and the task, but they are symbols without features, and its answers are text. Pappas et al. (2020) use one description for input and answer, but have no notion of a task. To our knowledge, no existing approach for language describes all three with the same features, so that what is learned about a feature in one place is available in the others. That is the core of CASPr: not a new component, but a common form for components that have so far been developed apart.

### 2.9.3 What Has to Be Shown

The review also tells us what such an approach has to demonstrate:

1. A gain from declared features should be largest with little data. It should disappear when the features are shuffled, or they are no more than names. Whether it matters how two things are related, and not only that they are, has to be tested as well.
2. Learning tasks together has to be compared with learning them apart, under more than one way of mixing them.
3. Whatever is added later must be weighed against what is lost on the tasks and languages that were there before.
4. Steering has to be predictable. A correct hint should help, and a wrong one should not override clear evidence.
5. Word-level knowledge must be tested where sentence structure overturns it, as negation does.

Section 4 describes experiments that address each of these points.
