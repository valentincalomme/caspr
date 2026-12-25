# 1. Introduction

*Draft 13, with one word for one thing: a task is what is asked about a text. Draft 11 was accepted on 22 December 2026. Changed since, to match Section 3: the description of a token, premise as an identity, steering, generation without a limit on length, and the design checks (1.4, 1.5, 1.7). See `literature/references.md` for the sources, and `literature/reading-notes.md` for what they say.*

## 1.1 A Question from Practice

This work began with a frustration. While building multilingual chatbots, the author found that improving the French model did nothing for the Dutch or German models, despite shared vocabulary, grammar, and cultural context. Each language required its own pipeline, its own data, and its own maintenance, and a fix in one had to be repeated in all others.

The contrast with human multilingualism is striking. As a trilingual speaker, the author's own understanding of Dutch was deeply informed by French and English. A multilingual speaker who knows what an invoice is does not learn the concept again in every language, only another word for it. An influential model of bilingual memory similarly assumes that both languages draw on a shared conceptual store (Kroll et al., 2010).

This raised the question that motivates this thesis: **what if a model could learn a concept once, in one language, and apply it to others, efficiently, as a multilingual speaker can?**

## 1.2 From Written Rules to Learned Scale

The field has since found a partial answer to that question, and it is scale.

Early NLP systems relied on hand-written grammars and knowledge bases. These were insightful, but they were brittle and demanded a great deal of domain-specific engineering (Brill and Mooney, 1997). The shift toward statistical methods in the 1990s moved the burden from writing rules to collecting data, and neural networks accelerated this. Word2vec (Mikolov et al., 2013) popularized the insight that relations between words can be learned from text as geometry, and the Transformer (Vaswani et al., 2017) made training far easier to parallelize, which opened the way to much larger corpora. BERT (Devlin et al., 2019) and T5 (Raffel et al., 2020) showed that a single pretrained model can serve many tasks. LASER (Artetxe and Schwenk, 2019) and XLM-R (Conneau et al., 2020) showed that it can serve many languages.

Today's models therefore do transfer knowledge between languages and tasks. Recent work even suggests that they develop a shared semantic space, somewhat like the conceptual store attributed to multilingual speakers, although it appears to be anchored in the language that dominates the training data (Wu et al., 2025).

That transfer is far from complete, however. Models that answer a factual question correctly in one language often fail on the same question in another (Aggarwal et al., 2025; Wang et al., 2025). Larger models narrow this gap, but do not close it. When new facts are taught in English and tested in other languages, even the best of the models evaluated by Lasik et al. (2026), all of 8B parameters or fewer, recovers less than half. Following a model through pretraining, Liu et al. (2025) find that whether it recalls a fact depends mainly on how often that fact appeared in the training data, while transfer between languages plays a smaller role.

What transfer there is also remains implicit. The relations that make it possible are never stated. They emerge, given enough parameters and enough text, and that is costly. Capability has been tied closely to compute and data (Kaplan et al., 2020; Hoffmann et al., 2022): the Llama 3 models, which start at 8B parameters, were pretrained on about 15 trillion tokens (Grattafiori et al., 2024). In moving from written rules to learned patterns, the field gained robustness and coverage. It also stopped telling its models what it already knew. Brill and Mooney (1997) described the combination of the two, knowledge and data, as an open problem. We believe it is worth returning to.

## 1.3 The Need for Small, General, and Tunable Models

This thesis does not claim that smaller models can replace frontier models. It argues that the era of large language models (LLMs) has made a different kind of model more necessary, not less. Others have made a similar case for agentic systems, where models perform a small number of specialized tasks repetitively (Belcak et al., 2025).

**Data must be curated.** Whether synthetic or collected, data has to be triaged, labeled, validated, and filtered before it can be used. Even the test sets of widely used benchmarks have been estimated to contain more than 3% labeling errors on average (Northcutt et al., 2021). Models trained repeatedly on generated data can degrade (Shumailov et al., 2024). Verifying that data helps to prevent this, and a stronger model is not automatically a better verifier (Feng et al., 2024). Verification is a judgment task, not a generation task.

**Output must be judged.** Using an LLM to evaluate another LLM has become common practice, but its verdicts can be unstable under small changes in the wording or order of the prompt (Gu et al., 2024). Replacing one general opinion by a checklist of yes/no questions has been shown to improve agreement between judges, and to bring small models closer to human ratings (Lee et al., 2025), although checklists do not help in every setting (Furuhashi et al., 2025). Rich evaluation, in other words, tends to consist of many small, repeatable judgments.

**Data must stay local.** In fields such as healthcare, finance, and law, privacy and compliance rules often rule out external services (Maiya, 2025; Huang et al., 2025), and models may retain private information from their training data, larger ones more so than smaller ones (Carlini et al., 2021).

**Tasks are often niche.** Many practical problems do not fit the generation paradigm. Compact, schema-driven encoders such as GLiNER2 (Zaratiana et al., 2025) show that a single small model can serve several such tasks on ordinary hardware.

These needs point to models that are general enough to cover many tasks, small enough to run locally, and simple enough to be tuned, or trained from scratch, on one's own data. The difficulty is that structure emerges with scale, and a small model trained on little data does not have that luxury. What it cannot be expected to discover, it has to be told.

## 1.4 What Models Are Not Told

Much of what a model could be told is already available in machine-readable form: lexical relations in WordNet (Miller, 1995), inflection in UniMorph (McCarthy et al., 2020), syntax in Universal Dependencies (Nivre et al., 2020), and typology in databases such as WALS and Grambank, imperfect as these are (Baylor et al., 2023). We know which languages are related, that a dog is an animal, and that *a* is a vowel. Most of this knowledge never reaches the model directly. We see three places where it is lost.

**In the input.** Subword tokenization turns words into opaque units. Even with a fixed vocabulary, the same word can be segmented in many ways, and the model has to learn that these are equivalent. Showing it several segmentations during training improves translation quality (Kudo, 2018; Provilkov et al., 2020), which suggests that a single fixed one leaves something unlearned. Segmentation also treats languages unequally: the same text can be up to 15 times longer in one language than in another (Petrov et al., 2023). Byte-level models now match strong subword models at scale (Pagnoni et al., 2025; Hwang et al., 2025). Once text is normalized, characters offer a single, unambiguous segmentation. They are not a complete remedy. Sequences become longer, some languages still need more than four times the length of others (Petrov et al., 2023), and a character is as much a bare index as a subword is, unless the model is told something about it.

**In the task.** Existing architectures fit different tasks into one shape through conventions: a separator token between two texts or a mask that hides a word (Devlin et al., 2019), a prefix that names the task (Raffel et al., 2020). BERT's separator and sentence markers tell the model that there are two texts, a first and a second, but not that one is a premise and the other a hypothesis. What each convention means has to be learned from data, often again for every task. The same weakness has surfaced in LLMs. Merely changing the character that separates examples in a prompt moved the accuracy of three open models on a common benchmark by 18 to 29 percentage points (Su et al., 2025). Models also struggle to tell instructions from data, and recent work therefore marks what each token is for directly in its embedding (Wu et al., 2025b; Zverev et al., 2026).

Prompts are more expressive than separators, but they shift the problem: there are countless ways to phrase the same instruction, and the model must learn that they mean the same thing. It often does not. Changes in formatting alone, with no change in meaning, shifted accuracy by a median of 7.5 points in one study, and by 76 in the most extreme case (Sclar et al., 2024). Learning to follow instructions also takes scale. In an early study of instruction tuning, it helped the largest models on unseen tasks, but hurt those of 8B parameters and smaller (Wei et al., 2022). For a small model, a prompt is an expensive way of being told what to do.

**In the answer.** Classification heads reduce labels to indices, without description or semantics (Pappas and Henderson, 2019). Common training objectives then treat every wrong answer as equally wrong (Bertinetto et al., 2020). To such a model, confusing Dutch with German is exactly as bad as confusing Dutch with Japanese, and a new label starts from nothing.

In each case the information exists before training begins. The model is simply not given it, and has to spend data to recover it.

## 1.5 Modeling Tasks with Intent

We introduce **CASPr** (Character-Attentive Structured Projections), a framework built on the idea that every part of a task should say what it is.

In CASPr, inputs, tasks, and answers are all made of the same kind of token. It has a key, a value, and features, each of which links it to another token. A segment is not merely the text before a separator, it is declared to be the premise. A task is not a prefix, it is a token that names the concept being asked for. A label is not an index, it is a token with features of its own, so that Dutch and German are related before training starts. A placeholder is not a special symbol to be learned separately, it states what it stands for. Classification, sequence tagging, multi-input tasks, and the generation of text are expressed in the same way.

We expect three benefits from this.

**Less to learn.** The model has fewer ad hoc conventions to infer. Features still have to be learned, but they are named, shared, and reused: what is learned about a concept in one place is available wherever that concept appears.

**Easier to extend.** A new label, task, or language is introduced by describing it in terms the model already knows, rather than by starting over.

**Possible to steer.** Because knowledge enters as declared data, predictions can be influenced by changing that data: adding a feature to the input, stating in the task what the answer should be like, or choosing which tasks are asked together so that their answers can inform each other.

We summarize this position as **explicitness over scale**. It is not a return to hand-written rules. Features inform the model but do not constrain it, and the model remains free to learn that some of them are irrelevant.

Nor is it a claim that explicit knowledge always helps. The literature reviewed in Section 2 suggests that its value is conditional. It is greatest where data is scarce or absent, and tends to fade as data grows. It works by relating what is new to what is known, so it has little to offer when nothing related is known. These are also the conditions under which small models are trained and new tasks and languages are introduced, and they are where we expect CASPr to be useful.

## 1.6 Research Questions

1. **Explicitness.** To what extent does the token formalism reduce the data and compute needed to reach a given level of performance, compared to simpler alternatives, and which parts are responsible?
2. **Sharing.** How do tasks and languages help or hurt each other when they are learned together?
3. **Adaptation.** Starting from zero examples, how much data does a new task or language require, and can it be added without hurting existing ones?
4. **Steering.** To what extent can predictions be steered in a predictable way by changing declared features, without retraining?

Earlier work gives reason to doubt an easy answer to any of them. Declared features may act as little more than a name for the thing they describe (Scholivet et al., 2019). Studies disagree on whether sharing helps more or less when data is scarce (Caruana, 1997; Standley et al., 2020). A model without pretraining is especially prone to forgetting what it learned before (Scialom et al., 2022). And for steering language models, a plain prompt remains hard to beat (Xu et al., 2026). The experiments are designed with these objections in mind.

## 1.7 Contributions

The individual components of CASPr are not new. Character-level models (El Boukkouri et al., 2020), learning by distance (Snell et al., 2017), and multi-task training (Caruana, 1997) are well established. Labels have been embedded in the same space as text (Wang et al., 2018a; Pappas and Henderson, 2019; Huang et al., 2022), described by their attributes in computer vision (Lampert et al., 2009), and placed by means of a knowledge graph (Nayak and Bach, 2022). What we have not found is an approach for language that describes the input, the task, and the answer with the same features. The contributions of this thesis are:

1. A token formalism that represents inputs, tasks, and targets in the same way, with features shared between all three.
2. A single projection mechanism that covers classification, tagging, multi-input, and generation tasks.
3. An empirical study of what explicit representation is worth, in terms of data, compute, adaptation, and control. The main design choices are supported by small, controlled checks, which are reported in Appendix A and published with the code.
