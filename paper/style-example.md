> **Only an example of tone and style.** This is draft v4, and its content is outdated. Never take a claim, a design choice, or a citation from it.

# 👻 CASPr: Towards a More Natural Understanding of Language

**Character-Attentive Structured Projections with Rich Distances**

*[Author names and affiliations]*

---

## Abstract

Current language models achieve remarkable performance at extraordinary cost: billions of parameters, trillions of training tokens, and tokenization schemes that discard linguistic structure before learning begins. We argue that much of this cost stems from impoverished input representations that force models to rediscover linguistic structure from raw co-occurrence statistics, monolithic supervision signals that waste learning capacity, and a rigid sequence-to-sequence paradigm that shoehorns diverse tasks into a single format. We introduce CASPr (Character-Attentive Structured Projections), a framework for language understanding built on four core ideas: (1) a rich token formalism where every token, whether input character, task descriptor, or target label, is a structured composition of a key, a value, and a recursive set of weighted features with roles and polarities, fused through learned gating into a single embedding; (2) task-conditioned soft projection via cross-attention, where task queries combine task embeddings with encoded node representations to read from a shared encoded sequence, unifying diverse NLP tasks with optional inter-task attention for cooperative reasoning and target decomposition; (3) geometric learning over a normalized shared space, where the objective is relational rather than absolute, asking only that a projection land closer to its correct target than to any other, across three types of distance relationship (input-to-target, input-to-input, and target-to-target) with optional precedence orderings, providing richer supervision than cross-entropy and naturally limiting overfitting in multi-task settings; and (4) trainable target tokens that enable dynamic task extension through geometric placement and warm-starting. Because prediction is geometric, CASPr separates three outputs that a softmax collapses into one: the prediction, an interpretable ranking over the target space, and a confidence profile. CASPr operates in a paradigm of open vocabularies, open tasks, and open targets: any Unicode text is processable without modification, any task is definable through a task token and target set, and any label space is extensible at any time. Drawing on neurolinguistic evidence that multilingual speakers store knowledge in a shared representation accessed through language-specific pathways, CASPr mirrors this with a language-agnostic encoder and task/language-specific projections. We evaluate CASPr on [N] classical NLP tasks across [M] languages and demonstrate that a model with [X]M parameters trained on a fraction of standard data achieves competitive performance with models several times larger, including educated zero-shot transfer to Dutch, a language entirely absent from training. We also demonstrate constrained generative tasks, template-based learning from partially specified inputs, and present case studies on post-deployment attention correction and task-agnostic outlier detection.

---

## 1. Introduction

Natural language processing (NLP) has been central to artificial intelligence since the field's inception. At the 1956 Dartmouth conference, linguists were explicitly involved in founding discussions, and Alan Turing's "imitation game" (Turing, 1950) had already made language the benchmark for machine intelligence.

### 1.1 From Symbolic to Neural NLP

Early NLP systems relied on symbolic, knowledge-driven methods (Winograd, 1972; Schank and Abelson, 1977). These were insightful but brittle and expensive to maintain. The shift toward statistical methods (Church and Mercer, 1993) established data-driven NLP.

Neural networks accelerated this. Word2vec (Mikolov et al., 2013) revealed learnable geometric properties of language. Recurrent networks (Elman, 1990; Hochreiter and Schmidhuber, 1997) and attention (Bahdanau et al., 2014) enabled richer context modeling. The Transformer (Vaswani et al., 2017) removed recurrence, enabling massive scaling. BERT (Devlin et al., 2019), GPT (Radford et al., 2018), and T5 (Raffel et al., 2020) showed pretraining yields state-of-the-art results across tasks and languages. LASER (Artetxe and Schwenk, 2019) demonstrated multilingual support without proportional architectural growth. RLHF (Christiano et al., 2017; Ouyang et al., 2022) yielded today's global-scale LLMs.

### 1.2 Persistent Challenges

Despite these advances, fundamental challenges remain.

**Scale, cost, and accessibility.** Costs have grown exponentially (Kaplan et al., 2020; Hoffmann et al., 2022). Llama 3's 8B model required 15 trillion tokens (Dubey et al., 2024). Only a handful of organizations can train competitive systems (Strubell et al., 2019). The "densing law" shows capability per parameter doubles every 3.5 months (Xiao et al., 2025), but data appetite persists and high-quality text is finite.

**Tokenization and preprocessing.** Subword tokenization introduces systematic biases across languages (Petrov et al., 2023), brittleness to typos (Kaushal and Mahowald, 2022), and morphological blindness (Batsuren et al., 2024). Preprocessing steps like lemmatization or diacritic removal strip meaningful information. Word-based segmentation assumptions fail for non-Western languages and non-standard modalities such as DNA (Ji et al., 2021), source code (Karampatsis et al., 2020), or music (Donahue et al., 2019). Being forced to use large foundational models also forces use of their tokenizers, which may be inappropriate for specialized domains.

Critically, subword tokenization is not bijective. BPE vocabularies contain overlapping tokens: "cat", "ca", "at", "c", "a", "t" all exist as separate entries with separate embeddings. The model must independently learn that "cat" and "c"+"a"+"t" refer to the same thing. The same word may be segmented differently in different contexts due to the greedy merge algorithm. Provilkov et al. (2019) showed that deliberately randomizing segmentation ("BPE-dropout") improves generalization, inadvertently proving that fixed tokenizations create spurious patterns the model overfits to. Character-level tokenization is the only bijective text representation: there is exactly one way to tokenize any input, and the mapping is perfectly invertible with zero information loss.

Moreover, BPE tokens vary wildly in information content. "a" carries one character's worth of information in the same d-dimensional embedding that "understanding" must use to encode 13 characters of phonological, morphological, and semantic content. Short tokens are overprovisioned; long tokens are underprovisioned. Character tokens carry roughly uniform information per token, allowing smaller embedding dimensions and more uniform information density across the sequence. Longer sequences with smaller embeddings can be denser and more uniformly packed than shorter sequences with larger embeddings.

**Data governance, privacy, and ethics.** Modern LLMs train on vast data with opaque provenance, complicating "right to be forgotten" compliance (Biega et al., 2020). Private information may persist in weights (Carlini et al., 2021). Data sourcing raises bias concerns (Bolukbasi et al., 2016; Bender et al., 2021) and annotation labor ethics (Tubaro and Casilli, 2019). Benchmarks contain labeling mistakes (Northcutt et al., 2021). LLM-generated training data risks homogenization feedback loops (Shumailov et al., 2023; Kandpal et al., 2023).

**Interpretability and control.** Models remain opaque. Practitioners rely on prompt engineering and RAG (Lewis et al., 2020) because modifying foundational models is unrealistic.

**Neglect of linguistic knowledge.** As models grow, explicit linguistic structure is underutilized (Kornai, 2010). Neurolinguistic research shows multilingual speakers store knowledge in a shared amodal representation accessed through language-specific pathways (Crinion et al., 2006; Abutalebi and Green, 2007; Patterson et al., 2007). Current architectures entangle knowledge with surface form, requiring redundant cross-lingual learning.

### 1.3 From Frustration to Framework

The first author's experience building multilingual chatbots crystallized these frustrations. Improving the French model did not improve the Dutch or German models, despite shared vocabulary, grammar, and cultural context. Each language required its own pipeline, tokenizer, and maintenance. A bug fix in one language had to be replicated across all others. As a trilingual speaker, the author's own understanding of Dutch was deeply informed by French and English. Yet the systems maintained strict separation, wasting effort on redundant learning.

Linguistics has accumulated centuries of systematic knowledge: phonology, morphology, syntax, semantics, typology. This knowledge is codified in grammars, dictionaries, morphological databases, phonetic alphabets, typographic standards, and Unicode specifications. Yet current NLP models ignore virtually all of it, choosing to rediscover these patterns from raw text through brute-force learning. CASPr's position is that this knowledge should be a first-class input: not rigid rules, but features that inform representations. The model can learn that certain features are irrelevant (via gated fusion), can discover patterns beyond what features encode (via the encoder), and can override priors when data suggests otherwise (via gradients). But it starts with centuries of knowledge rather than from scratch.

### 1.4 Core Design Principles

CASPr operates in a paradigm of **open vocabularies, open tasks, and open targets**. The character-level input has no fixed vocabulary: any Unicode text is processable. Tasks are not hard-coded: any task is defined by a task token and target set. Targets are not fixed: new labels can be introduced through geometric placement at any time. This contrasts with current models where vocabulary is fixed at tokenizer training time, task sets at pre-training time, and label sets at fine-tuning time.

### 1.5 Key Claims

1. **Data efficiency.** Rich input representations and distance-based learning compensate for model scale.
2. **Educated guessing on unseen languages.** Training on French, English, and German enables above-chance Dutch performance.
3. **Natural multi-task regularization.** Contrastive learning self-balances across unbalanced task mixtures.
4. **Dynamic task extension.** New labels via geometric placement without retraining.
5. **Constrained generation.** The projection framework extends to word-level and phrase-level generative tasks.
6. **Separable confidence.** Geometric prediction yields a confidence profile that distinguishes states a single softmax probability collapses: decisive-and-typical, genuinely ambiguous, far from everything, and plausibly placed but arrived at by an unfamiliar route.

### 1.6 Contributions

1. The CASPr token formalism: recursive key-value-features with roles, polarities, gated fusion, and feature dropout.
2. Task-conditioned projection via cross-attention with inter-task attention and target decomposition.
3. Three-type distance-based learning with precedence orderings and trainable targets.
4. Masking as a first-class feature: unified templates, placeholders, redaction, and MLM.
5. A word-level curriculum exploiting dictionaries, morphological databases, and taxonomies.
6. Empirical validation across classical NLP tasks with zero-shot cross-lingual transfer.
7. Case studies on attention correction and outlier detection.

---

## 2. Related Work

### 2.1 Tokenization and Its Limitations

Subword tokenization via BPE (Sennrich et al., 2016) and Unigram (Kudo, 2018) introduces biases (Petrov et al., 2023), brittleness (Kaushal and Mahowald, 2022), morphological blindness (Batsuren et al., 2024), and arithmetic interference (Singh and Strouse, 2024). BPE-dropout (Provilkov et al., 2019) shows randomized segmentation helps, indicating fixed tokenizations create harmful patterns. "Tokens with Meaning" (2025) argues morphologically pure tokens improve efficiency.

Alternatives: ByT5 (Xue et al., 2022), BLT (Pagnoni et al., 2024), MambaByte (Wang et al., 2024), T-FREE (Deiseroth et al., 2024), PIXEL (Rust et al., 2023; Lotz et al., 2023), CharacterBERT (El Boukkouri et al., 2020), Charformer (Tay et al., 2022), "Strawberry Problem" (2025), Hierarchical Autoregressive Transformers (2025). CASPr goes further by providing character features explicitly and applying the same formalism to inputs, tasks, and targets.

### 2.2 Geometric Structure and Cross-Lingual Transfer

Conneau et al. (2018) aligned monolingual embedding spaces without parallel data, building on Mikolov et al.'s (2013b) isometry observation. Neurolinguistic evidence supports shared conceptual stores (Crinion et al., 2006; Green, 2003; Patterson et al., 2007). CASPr mirrors this cognitive structure architecturally.

### 2.3 Distance-Based, Contrastive, and Prototypical Learning

Contrastive losses: Hadsell et al. (2006), SimCLR (Chen et al., 2020), CLIP (Radford et al., 2021), SimCSE (Gao et al., 2021). DML for NLP: Sosnowski et al. (2022a, 2022b). SetFit (Tunstall et al., 2022) matches models 27x larger with 8 examples per class. Prototypical Networks (Snell et al., 2017) classify by distance to prototypes. CASPr generalizes this with jointly trained structured targets, analogous to collaborative filtering (Koren et al., 2009).

### 2.4 Rich Label Representations

DELE (Xiao et al., 2023), Label Supervised Contrastive Learning (Zhang et al., 2024), Hierarchical Contrastive Learning (2025), MetaEval (Sileo et al., 2022). CASPr applies a uniform rich-token formalism to labels with dynamic extension.

### 2.5 Multi-Dimensional Similarity

Cohan et al. (2020), AspectCSE (Schopf et al., 2023), Huang et al. (2021), interpretable text embeddings survey (2025).

### 2.6 Tree-Structured and Hierarchical Attention

Nguyen et al. (2020) showed hierarchical priors compensate for data shortage. HDT (He et al., 2024). CASPr defines structure through its token formalism rather than external parses.

### 2.7 Multi-Task and Universal Architectures

Collobert and Weston (2008), Collobert et al. (2011), PTSL (Di et al., 2024), T5 (Raffel et al., 2020), MulT (Bhattacharjee et al., 2022), decaNLP (McCann et al., 2018). CASPr enables cooperative inter-task reasoning within a single forward pass.

### 2.8 Continual Learning and Attention Supervision

Catastrophic forgetting: Kirkpatrick et al. (2017), Lopez-Paz and Ranzato (2017). Adapters: Houlsby et al. (2019). Attention interpretability: Jain and Wallace (2019), Wiegreffe and Pinter (2019). Supervised attention: Liu et al. (2017), Bao et al. (2018).

---

## 3. CASPr

### 3.1 Design Philosophy

CASPr is designed around a central hypothesis: **if we make every component of the representation pipeline linguistically informed, the model can be dramatically smaller and more data-efficient**, because it no longer needs to rediscover linguistic structure from co-occurrence statistics.

The architecture mirrors a model of multilingual cognition: a shared conceptual store (the encoder) produces language-agnostic representations, which are projected into task- and language-specific expression spaces (the projectors). Just as a trilingual speaker stores the concept of "democracy" once and expresses it differently in French, English, or Dutch, CASPr learns a single representation that is projected differently for different tasks and languages.

CASPr reconceptualizes NLP tasks as structured projections into shared spaces. Rather than training a model to generate text for every task, CASPr frames each task as a mapping to the nearest target in a learned metric space. This view, inspired by Prototypical Networks (Snell et al., 2017) but generalized to structured multi-feature targets, allows CASPr to handle sentiment analysis, NER, POS tagging, language detection, textual entailment, morphological generation, dictionary matching, and more within a single architecture. Learning is based on distances (between inputs and targets, between inputs and other inputs, and between targets themselves), making supervision richer, more interpretable, and naturally regularizing.

CASPr operates in a paradigm of **open vocabularies, open tasks, and open targets**. The character-level input has no fixed vocabulary: any Unicode text is processable without modification. Tasks are not hard-coded into the architecture: any new task is defined by a task token and its target set. Targets are not fixed: new labels, languages, or classes can be introduced through geometric placement at any time. This stands in contrast to the closed paradigm of current models, where the vocabulary is fixed at tokenizer training time, the task set is fixed at pre-training time, and the label set is fixed at fine-tuning time. In CASPr, all three are open and extensible.

Linguistics as a field has accumulated centuries of systematic knowledge about language: phonology, morphology, syntax, semantics, typology, and their interactions. This knowledge is codified in grammars, dictionaries, morphological databases, phonetic alphabets, typographic standards, and Unicode specifications. CASPr's position is that this accumulated knowledge should be a first-class input to the model, not as rigid rules that constrain behavior, but as features that inform representations. The model is free to learn that certain features are irrelevant for certain tasks (via gated fusion), to discover patterns beyond what features encode (via the encoder), and to override feature-based priors when data suggests otherwise (via gradient updates). But it starts with centuries of human knowledge rather than starting from scratch. The features are the standing-on-shoulders; the learning is the seeing-further.

A core principle of CASPr is that **much of what a model needs to know can be provided for free** through features, structured training data, and explicit target relationships. Because the model does not depend on billions of tokens to discover basic linguistic structure, it can be retrained from scratch far more easily than current large models. If a training data source must be removed for governance reasons, if the task set changes, or if a better feature set becomes available, retraining is feasible on modest hardware within hours rather than requiring months of compute. This positions CASPr not just as a more efficient architecture, but as a more **governable** one: the ability to retrain from scratch is itself a feature.

A key tenet of CASPr is **governance by design**. Knowing where the data comes from, understanding why predictions are made, measuring how close to a mistake the model was, and assessing whether the model is confident in its prediction are not afterthoughts but first-class citizens of the architecture. The rich token formalism makes inputs inspectable. The distance-based learning makes predictions interpretable (how far from the correct target? how close to the nearest wrong target?). The target space geometry makes error analysis meaningful (confusing Dutch for German is less concerning than confusing Dutch for Japanese). The curated, word-level training data is auditable. These properties are not incidental; they are design goals.

CASPr is ultimately motivated by a belief that the current trajectory of NLP, where scale and capital are the primary drivers of capability, is not the only path forward. The human brain processes language with extraordinary efficiency on roughly 20 watts. We know that smaller, faster, cheaper, greener, and more transparent systems are preferable when they achieve comparable quality. CASPr is a bet that linguistically informed representations, structured supervision, and geometric learning can close the gap between what massive models achieve through brute force and what principled architectures can achieve through design. It is formed by sustainability concerns, by a commitment to accessibility and reproducibility, and by the conviction that the centuries of knowledge accumulated by linguists should not be left on the shelf while we burn through ever more compute and data.

The name CASPr reflects a design metaphor: like a ghost, features pass through boundaries. Tokens are enriched by features that compose fluidly, task boundaries are soft projections rather than hard switches, distances are multi-dimensional, and even target labels are living embeddings that shift and grow.

### 3.2 The Rich Token Formalism

The core contribution of CASPr is a representation language for tokens that makes linguistic knowledge explicit, composable, and applicable uniformly to inputs, tasks, and targets.

#### 3.2.1 Token Structure: Key, Value, Features

A CASPr token τ is a triple:

    τ = (k, v, F)

where:
- **k** (key): a categorical identifier of what kind of thing this token represents (e.g., `character`, `language`, `sentiment_label`, `task`, `span`, `placeholder`).
- **v** (value): which specific instance of that kind (e.g., `"a"`, `"french"`, `"positive"`, `"ner"`, `"premise"`, `"[fruit]"`).
- **F** = {f₁, f₂, ..., fₘ}: a set of **features** that enrich the token.

This triple structure is universal: it applies identically to input characters, task descriptors, target labels, span markers, and abstract placeholders. Crucially, **targets can serve as inputs and inputs can serve as targets**. A language target token ("French") is the same kind of object as an input character token, and features learned for one benefit the other. When the model learns that the feature script=latin is informative for input characters, that knowledge automatically applies to target tokens carrying the same feature. This symmetry means that enriching any part of the representation enriches all parts.

Character-level tokenization is the only **bijective** text representation: there is exactly one way to tokenize any input, and the mapping is perfectly invertible with zero information loss. Every other scheme (BPE, Unigram, WordPiece) is many-to-one, with multiple token sequences representing the same text. The model must waste capacity learning equivalence classes between different tokenizations of the same content, a cost that grows with vocabulary size and is entirely avoidable.

A subtle additional advantage is resilience to character-level transformations. If input text has been modified by a simple substitution cipher (each letter replaced by another), a character-level model sees a sequence of characters with modified identities but preserved structural features: word boundaries, punctuation patterns, character frequencies, and positional features all remain intact. BPE tokenization would produce an entirely different (and likely meaningless) token sequence for the same ciphered text. While handling encrypted input is not a primary use case, this resilience illustrates the robustness of character-level processing: the representation degrades gracefully under transformations because much of the information is carried in features rather than identity alone.

#### 3.2.2 Features: Recursive, Weighted, Polarized

A feature fᵢ is itself a structured object:

    fᵢ = (kᵢ, vᵢ, rᵢ, pᵢ, wᵢ, Fᵢ)

where:
- **kᵢ, vᵢ**: the feature's own key and value.
- **rᵢ** (role): a relation embedding specifying how this feature relates to its parent token. Roles include `property`, `context`, `class`, `relation`, `constraint`, and `negation`. Inspired by relation embeddings in knowledge graphs, the role determines how the feature interacts with the token it enriches.
- **pᵢ** (polarity): a value in {-1, 0, +1} indicating whether the feature affirms, is neutral toward, or negates the parent token's semantics. The word "unhappy" might carry a sentiment feature with polarity -1, explicitly encoding negation rather than relying on the model to discover it.
- **wᵢ** (weight): a scalar in [0, 1] representing the confidence or relevance of the feature (default 1.0).
- **Fᵢ**: an optional nested feature set, enabling recursion.

Examples:

    Input character:
    τ = (key=character, value="a", features={
        (key=case,           value=lowercase,  role=property, polarity=0, weight=1.0),
        (key=vowel,          value=true,       role=property, polarity=+1, weight=1.0),
        (key=script,         value=latin,      role=property, polarity=0, weight=1.0),
        (key=accent,         value=none,       role=property, polarity=0, weight=1.0),
        (key=position,       value=word_start,  role=context,  polarity=0, weight=1.0),
        (key=vertical_ext,   value=x_height,   role=property, polarity=0, weight=1.0),
        (key=shape_class,    value=round,       role=property, polarity=0, weight=1.0),
        (key=phonetic_class, value=open_vowel,  role=property, polarity=0, weight=1.0)
    })

    Target with relational features and precedence:
    τ = (key=language, value="dutch", features={
        (key=family,     value=germanic,  role=property,  polarity=0,  weight=1.0),
        (key=script,     value=latin,     role=property,  polarity=0,  weight=1.0),
        (key=proximity,  value="german",  role=relation,  polarity=+1, weight=0.8),
        (key=proximity,  value="english", role=relation,  polarity=+1, weight=0.5),
        (key=proximity,  value="finnish", role=relation,  polarity=-1, weight=0.9)
    })

In practice, recursion is shallow (1-2 levels), but the formalism supports arbitrary depth.

#### 3.2.3 Character Representation: Base Value with Feature Modifiers

Uppercase/lowercase, accented, and presentation variants of the same base character share the same value and differ only in features:

    "a" → (value="a", features={case=lower, accent=none})
    "A" → (value="a", features={case=upper, accent=none})
    "á" → (value="a", features={case=lower, accent=acute})
    "ä" → (value="a", features={case=lower, accent=diaeresis})
    "Â" → (value="a", features={case=upper, accent=circumflex})

The model knows from the start that these are all "a": they share the same base embedding. Feature dropout on accent features teaches the model to handle text where accents are stripped. This also resolves the Unicode normalization problem: precomposed "é" (U+00E9) and decomposed "e" + combining acute (U+0065 + U+0301) both normalize to the same CASPr representation.

The same principle applies to digits:

    "2" → (value="2", features={numeric_value=2, is_even=true, is_prime=true})
    "²" → (value="2", features={numeric_value=2, presentation=superscript})

And to emoji:

    "👍"   → (value=U+1F44D, features={emoji_cat=gesture, sentiment=positive})
    "👍🏽" → (value=U+1F44D, features={emoji_cat=gesture, sentiment=positive, skin_tone=medium})

This is the only bijective representation: every text input maps to exactly one CASPr token sequence, and the mapping is perfectly invertible.

#### 3.2.4 Complete Character Feature Set

All features are deterministic, derivable from Unicode specifications and standard linguistic lookup tables, at zero computational cost.

**Identity and script features:**

| Feature          | Example Values                    | Source        |
|------------------|-----------------------------------|---------------|
| base_value       | 'a', '2', '.'                     | Unicode NFD   |
| case             | upper / lower / none              | Unicode       |
| accent_type      | none / acute / grave / diaeresis   | Unicode NFD   |
| script_family    | latin / cyrillic / han / arabic    | Unicode block |
| char_type        | letter / digit / punct / space     | Unicode cat.  |

**Phonological features:**

| Feature              | Example Values                    | Source        |
|----------------------|-----------------------------------|---------------|
| is_vowel             | true / false                      | Lookup table  |
| phonetic_class       | plosive / fricative / nasal / ...  | IPA mapping   |
| voicing              | voiced / unvoiced / n/a            | IPA mapping   |
| place_of_articulation | bilabial / alveolar / velar / ... | IPA mapping   |

These phonetic class features are derivable from Unicode codepoints for most scripts. They immediately give the model awareness that "p" and "b" differ only in voicing, that "t" and "d" differ only in voicing, and that vowels cluster together. This is information that standard models must learn from co-occurrence patterns over millions of examples.

**Typographic features (from established typography):**

| Feature          | Example Values                    | Source        |
|------------------|-----------------------------------|---------------|
| vertical_extent  | ascender / x_height / descender    | Typography    |
| width_class      | narrow / medium / wide             | Typography    |
| shape_class      | round / angular / vertical         | Typography    |

In typography, character vertical extent is described by reference lines: ascenders (b, d, f, h, k, l, t) extend above x-height; descenders (g, j, p, q, y) extend below baseline; x-height characters (a, c, e, m, n, o, etc.) stay within x-height. Visual similarity between characters correlates with confusion patterns: humans confuse "b" and "d" (both ascender, round, vertical, differing only in orientation); OCR confuses "rn" with "m" (similar shape when adjacent).

**Positional features:**

| Feature          | Example Values                    | Source        |
|------------------|-----------------------------------|---------------|
| position_in_word | start / middle / end / single      | Whitespace    |

**Numeric features (digits only):**

| Feature          | Example Values                    | Source        |
|------------------|-----------------------------------|---------------|
| numeric_value    | 0-9                               | Unicode       |
| is_odd           | true / false                      | Arithmetic    |
| is_prime         | true / false                      | Arithmetic    |

**Punctuation features:**

| Feature          | Example Values                    | Source        |
|------------------|-----------------------------------|---------------|
| punct_class      | sentence_terminal / bracket / ...  | Unicode       |
| is_paired        | true / false                      | Lookup        |
| direction        | opening / closing / none           | Lookup        |
| pair_with        | ")" / "]" / none                  | Lookup        |
| language_hint    | spanish (for "¿") / none           | Lookup        |

The language_hint feature on punctuation like "¿" or "«»" is particularly interesting: certain punctuation marks are strong language indicators, and encoding this as a feature gives the model that information for free.

**Emoji features:**

| Feature          | Example Values                    | Source            |
|------------------|-----------------------------------|-------------------|
| emoji_category   | people / nature / food / ...       | Unicode CLDR      |
| emoji_sentiment  | positive / negative / neutral      | Novak et al. 2015 |
| is_modifier      | true / false                      | Unicode           |
| base_emoji       | unmodified base codepoint          | Unicode           |

Emojis are a stress test for tokenization: BPE tokenizers split multi-byte emoji into meaningless byte fragments. CASPr handles them naturally as tokens with rich features. Moreover, emojis serve as **language-independent semantic anchors**: "J'adore 😍" and "I love 😍" share the emoji, which creates a cross-lingual bridge.

**Whitespace features:**

| Feature          | Example Values                    | Source        |
|------------------|-----------------------------------|---------------|
| space_type       | word_boundary / line_break / tab   | Unicode       |
| is_structural    | true / false                      | Heuristic     |

Many features are shared across languages: a Latin "a" carries identical features in English, French, Dutch, and German. This shared feature substrate enables cross-lingual transfer without parallel data.

#### 3.2.5 Information Density Argument

Character-level tokenization carries an information-theoretic advantage that is often overlooked. With BPE tokens, every token gets the same d-dimensional embedding regardless of how much information it carries. The token "a" is overprovisioned (most of its d dimensions are wasted), while "understanding" is underprovisioned (13 characters of phonological, morphological, and semantic information crammed into the same d dimensions). The model must cope with wildly uneven information density across its vocabulary.

With character tokens, every token carries roughly the same amount of information. The embedding dimension d can be much smaller than BPE embeddings. The information that BPE crams into one 768-dimensional "understanding" token, CASPr spreads across thirteen tokens at perhaps 128 or 256 dimensions each. Through self-attention, information flows freely between these tokens, and the model can organize morphological structure naturally ("under-stand-ing" across three character groups) rather than compressing it into one vector.

CASPr sequences are longer but can use smaller embedding dimensions, and the resulting representation is denser and more uniformly packed. The efficiency question is not "how many tokens" but "how much useful information per float," and characters win on that metric.

This uniform information density aligns with findings from reading research and ophthalmology. Studies of eye movements during reading show that saccades (the jumps between fixation points) span roughly equal amounts of information across languages, not equal numbers of characters (Liversedge et al., 2016). Readers of Chinese fixate on fewer characters per saccade than readers of English, because each Chinese character carries more information. The reading system naturally chunks text into information-equivalent units. CASPr's character-level tokens, which carry roughly uniform information per token, are more aligned with this cognitive chunking than BPE tokens, which vary wildly in information content.

#### 3.2.6 Embedding via Gated Fusion

Each CASPr token τ = (k, v, F) is embedded into a fixed-dimensional vector eτ ∈ ℝᵈ through **gated fusion**.

**Step 1: Embed components.** The key, value, and each feature are embedded independently:

    eₖ = Embed_key(k) ∈ ℝᵈ
    eᵥ = Embed_value(v) ∈ ℝᵈ

For each feature fᵢ ∈ F, its embedding incorporates role and polarity:

    e_fᵢ = GatedFuse(Embed_key(kᵢ), Embed_value(vᵢ), Embed_role(rᵢ), pᵢ · u_polarity, Recurse(Fᵢ))

**Step 2: Aggregate features.** Same-key features are first pooled via attention pooling:

    For each unique key k present: z̄_k = AttentionPool({e_fᵢ : kᵢ = k})

The pooled per-key representations are combined via weighted sum:

    e_F = Σᵢ wᵢ · e_fᵢ

**Step 3: Gated fusion.** A learned gate determines each component's contribution:

    g = σ(W_g [eₖ; eᵥ; e_F] + b_g) ∈ ℝ³
    eτ = g₁ · (Wₖ eₖ) + g₂ · (Wᵥ eᵥ) + g₃ · (W_F e_F)

The gating is crucial: not every feature is equally relevant, and the model learns which features matter for which contexts. A vowel feature may be irrelevant for sentiment but critical for language detection.

**Step 4: Normalize.** The fused embedding is projected onto the unit sphere. This is not a numerical convenience but a requirement of the formalism. A token fused from a key, a value, and five features would otherwise carry a systematically larger norm than a feature-free token, roughly √k for k components, so a richly annotated label would win distance comparisons for reasons unconnected to the input. Normalization is what allows a feature-heavy token and a bare one to be compared on equal terms, which is a precondition for the shared space claim to mean anything.

A useful consequence: for unit vectors, ‖q − e‖² = 2 − 2(q · e), so ranking by distance and ranking by inner product are exactly equivalent. The geometric and the algebraic descriptions of the comparison coincide, and neither has to be reconciled with the other.

#### 3.2.7 Feature Dropout and Masking as a First-Class Feature

During training, features are stochastically dropped:

    F̃ = {fᵢ ∈ F : Bernoulli(1 - p_drop) = 1}

This serves four purposes: robustness, graceful degradation, simulation of variable annotation quality, and regularization.

More fundamentally, CASPr treats masking not as a preprocessing step but as a **first-class part of the representation**. A masked token is simply a token with fewer features, and masking exists on a spectrum of observability:

    Level 1 - Full observation:
        All characters present with all features.
    Level 2 - Identity masked, features retained:
        Characters replaced with UNKNOWN but each carries position_in_word, is_vowel, etc.
        The model knows: 7 characters, vowel pattern is CCVCVCC.
    Level 3 - Partial characters known (hangman):
        Some characters visible, others carry only features.
        "p, ?, a, ?, ?, n, g" with position and vowel features on masked characters.
    Level 4 - Only morphological hints:
        All characters masked, span node carries suffix="ing", pos=verb, tense=gerund.
    Level 5 - Only categorical hints:
        Span node with pos=verb, lang=english.
    Level 6 - Only structural:
        Span node with length=7 or length_bucket=medium.
    Level 7 - Fully opaque:
        Span node with no features. Pure prediction from context.

Each level strips away more information. Feature dropout handles the transitions automatically. Templates, redacted data, hangman, and standard masked language modeling are all points on this observability spectrum, not separate mechanisms.

Each task can specify which features are **required** (never dropped) and which are **droppable**. A word language detection task requires char_identity for disambiguation but can drop is_vowel. A word category task requires both char_identity and language (since "chat" is ambiguous without knowing the language: it is French for "cat" and English for "to converse"). The task token's features encode this, and the feature dropout mechanism respects it.

#### 3.2.8 Hierarchical Input Structure

A CASPr input is a tree of segments, and all text lives at the leaves. Reading the leaves left to right reproduces the source exactly, so structure is expressed by position in the tree rather than by markers inside the text, and nothing is lost in the process.

The tree has exactly two kinds of element, and keeping them distinct is what makes the representation work.

**Segments are structural.** Mandatory, non-overlapping, and ordered: siblings partition the text between them. A segment holds either text or children, never both. Removing one changes what the input *is*, not merely what is known about it.

**Spans are annotational.** Optional, freely overlapping, and always scoped to a range of characters within one segment's own text. Since only leaves hold text, spans appear only on leaves. Spans are declared, never inferred by the model. Removing one loses information about a region, but the input is still the same input.

The short version: segments say what the thing is, spans say something about a region of it.

Both carry a token. A span token carries its offsets as typed fields, `start` and `length`, rather than as features, since they describe what the token denotes rather than an attribute someone declared about it:

    Span(key=span, value=..., start=3, length=4, features={unit=word, pos=noun})

`length` rather than an `end` field, since it keeps validation a pair of independent non-negativity checks instead of a comparison between the two, and `end` remains available as `start + length` wherever it is convenient to read. Offsets are local to the containing segment, so the same line appearing inside a different method carries identical offsets. Depth and parentage are not features, because they are positions in the tree rather than properties of the node.

A multi-input task like textual entailment places each part as a child segment under a shared root:

    Root segment (features={language=en})
    ├── Segment: text="A man is playing a guitar."   (features={role=premise})
    └── Segment: text="A person is making music."    (features={role=hypothesis})

The root has no text of its own once it has children, but it still carries input-level features that reach both parts. The `role` feature does the work BERT's segment embeddings A and B do, except that it is an arbitrary named value in the shared embedding space rather than a binary index. That generalizes directly: question answering uses `role=question` and `role=context`, translation quality uses `role=source` and `role=target`, and the key `role` is shared across all of them.

The root segment token also serves as the global memory ledge, a principled analogue of BERT's CLS: it is the whole-input anchor because it is the root of the tree, not because it was appended as a special symbol.

Attention is scoped to follow the tree via a mask derived from the structure, and the mask is a swappable policy rather than a fixed decision. Full attention over all characters, characters restricted to their own segment with span tokens carrying information across boundaries, and characters attending to their own segment plus every ancestor segment token are all reasonable, and they differ in both what can interact and what they cost. For a model positioned to run on modest hardware, the mask is what makes deep trees affordable: six thousand characters under full self-attention is thirty-six million pairs, where segment-local attention plus span tokens is block sparse.

Declaring spans is therefore a recorded modeling decision visible in the data rather than a hidden step inside the model. Where an input arrives as a bare string with no spans, adding them is a pre-processing responsibility, run once and written into the data. Tasks that need no word units at all can anchor at characters directly, which is the formulation available for languages with no clean whitespace segmentation.

**Soft tokenization.** While atomic units are always characters, span nodes aggregate character information at word or phrase level, allowing the model to develop word-like representations without a fixed vocabulary.

**Handling complex characters.** While this paper focuses on Latin-script languages, CASPr's architecture extends naturally to scripts with more complex characters. A Chinese character like "明" (bright) is composed of "日" (sun) and "月" (moon). A Korean syllable block like "한" decomposes into jamo: "ㅎ" + "ㅏ" + "ㄴ". Such characters can be represented either as single tokens with component features (value="明", features={left_component="日", right_component="月", meaning_hint=bright}) or, when deeper analysis is desired, as **spans of sub-character tokens** where each component is a separate token and the full character is a span node. This mirrors the hierarchy already used for words and sentences: just as a word is a span of characters, a complex character can be a span of sub-characters. The architecture handles this without modification.

**Span-level masking.** To mask a span, keep the span node and remove its inner character tokens. The node retains its features (pos, role, etc.) but its content is gone. If span_start and span_end are retained, the model knows the span length; dropping these features via dropout hides the length and increases difficulty.

**Multi-granularity labeling as implicit attention supervision.** Consider a French sentence with an English quote:

    Root: (features={task=language_detection})
    ├── Span "main_clause": labeled as french
    ├── Span "quote": labeled as english
    └── Sentence-level label: french

The model gets three supervision signals from one example. The sentence-level label "French" despite the English quote implicitly teaches the model that the quote span should receive less attention for sentence-level prediction. Multi-granularity labeling provides **implicit attention supervision** without explicit attention targets.

This applies equally to sentiment analysis. "I loved the movie, even though the ending was disappointing" can have span-level labels (movie-span = positive, ending-span = negative) and a sentence-level label (positive). The model learns not just what positive and negative language looks like, but how to weigh conflicting span-level signals into a sentence-level judgment.

#### 3.2.9 The Null Task

CASPr includes a general-purpose **null task**: a validation projection into a YES/NO space. The null task tests conditions ("Is this coherent text?", "Is this French?", "Does this contain a named entity?", "Is this code correct?") without creating a task-specific architecture for each question. It is a natural consequence of the projection formalism: any binary condition is a projection to two target tokens.

### 3.3 Task-Agnostic Encoder

The sequence of embedded tokens (flattened from the tree with structural position encodings) is processed by a standard transformer encoder. The encoder has no task information in its architecture; task context comes entirely through the token representations.

Because input representations are already linguistically rich, the encoder can be substantially smaller than in conventional approaches. The features handle "what is this character?" (its script, phonological class, position). The encoder focuses on "how do these characters relate to each other?", a higher-level question requiring less capacity.

The encoder produces representations for the **entire token sequence** (characters, span nodes, root) computed once and never modified by any task. They are the shared conceptual store that all tasks read from.

The choice of **cross-attention for task projection** (Section 3.4) rather than attention masking within the encoder is deliberate. If task projection were implemented through attention masking, the encoder would need to simultaneously build general representations AND pack task-relevant information into accessible positions. These are conflicting objectives. Cross-attention cleanly separates these two concerns: the encoder spreads information freely across the sequence for general understanding, and task queries extract what they need through a separate attention mechanism. This separation of concerns is also a subtle argument for character-level tokens: because each character carries a similar amount of information, the encoder can organize representations uniformly across the sequence, rather than dealing with BPE tokens of wildly varying information density.

### 3.4 Task-Conditioned Soft Projection via Cross-Attention

After encoding, task predictions are made through **cross-attention** where task queries attend to the shared encoded sequence. The fundamental operation is uniform across all task types:

**Step 1: Form a task query.** A task query combines a task token embedding with the encoded representation of the node being classified:

    query = Combine(task_token_embedding, encoded_node_embedding)

The task token carries what task is being performed. The encoded node carries what part of the input the prediction is about:

- Sentence-level classification (sentiment, language): node = encoded **root** of the tree, which has already attended to all characters during encoding.
- Span-level classification (NER span, quoted text language): node = encoded **span token**, which has attended to its children.
- Token-level classification (POS, character tasks): node = encoded **character** or **word-boundary span node**.
- Generation (what comes next): node = encoded **span token**, with the task token carrying mode=continuation.

**Step 2: Cross-attend to the encoded sequence.** The task query attends to the full encoded sequence (all characters, spans, and root) as keys and values:

    projected_vector = CrossAttention(query, keys=encoded_sequence, values=encoded_sequence)

**Step 3: Compare to targets.** The projected vector is compared to the task's target tokens via distance, and the nearest target is the prediction.

Because all task queries attend to the **same unchanged encoded sequence**, multiple tasks operate simultaneously:

    Q_lang    = Combine(task=language,  encoded_root)     → targets: {en, fr, de, ...}
    Q_sent    = Combine(task=sentiment, encoded_root)     → targets: {pos, neg, neu}
    Q_pos_w1  = Combine(task=pos,       encoded_span_w1)  → targets: {DET, NOUN, VERB, ...}
    Q_ner_w2  = Combine(task=ner,       encoded_span_w2)  → targets: {PER, ORG, LOC, O}

All queries cross-attend to the same sequence. Each produces one vector compared to its own targets.

#### 3.4.1 Inter-Task Attention and Target Decomposition

When multiple tasks are queried simultaneously, task query tokens can attend to each other in addition to the encoded sequence. This enables cooperative reasoning: language identification informs sentiment by providing a prior on polarity markers. POS predictions inform NER by signaling syntactic context.

Inter-task attention is trained with **task dropout**: stochastically blocking inter-task attention edges so each task can function independently while benefiting from cooperation when available.

Inter-task attention also enables **target decomposition**: breaking complex targets into conditionally dependent components predicted jointly. Language detection decomposes into: script family (Latin, high confidence from features), language family (Germanic, moderate confidence from patterns), specific language (Dutch, requiring finer distinction). Each level is a separate task query that attends to the others, so "specific language" conditions on "language family."

This creates something analogous to a **conditional random field conditioned on the target space**: inter-task attention learns constraints between facets of the same prediction. The decomposition produces an **interpretable ranking**: "this is Germanic, probably Dutch but possibly German" reads directly off the ordered distances, and it is interpretable because CASPr's targets carry meaning rather than being rows of a classification head. A standard classifier's runner-up logit says almost nothing; here it names the neighbouring concept the model was weighing.

We are careful to call this a ranking rather than a confidence hierarchy. The two are separate outputs and vary independently: a model can produce a perfectly sensible ranking over a projection that should not be trusted at all. Confidence is treated in Section 3.5.8.

The same applies to dependency parsing, where the model predicts both the dependency relation and the parent token simultaneously, with each query constraining the other. Ambiguous words like "chat" (French for cat, English for conversation) can be disambiguated by having the word-category query attend to the language query: if the language query predicts French, the category query narrows to "animal."

#### 3.4.2 Toward Generative Tasks via Continuation Tokens

The projection framework extends to generation without a feedback loop, which preserves the encode-once property Section 3.3 depends on. To produce k characters, k queries are issued against the same encoded sequence. They share a task key and an anchor, and are differentiated by a slot feature:

    Q_i = Combine(task=(generate, slot_index=i), encoded_anchor)   for i = 1..k
    → each cross-attends to the same encoded sequence, computed once
    → each projected into character target space → nearest target character

Nothing predicted is ever fed back in as input, so nothing is re-encoded. How the slots relate is a projection configuration rather than a change to the mechanism: **full** lets all slots attend to each other and predicts in one pass, **causal** restricts slot i to earlier slots, and **iterative refinement** predicts every slot, keeps the confident ones, and re-predicts the rest a fixed number of times over an encoding computed once.

None of these leak the answer during training, because a slot query carries its task and its position, never a gold character. The choice among them is a quality question rather than a correctness one. Full parallel prediction trades exposure bias for the multimodality problem: with nothing fed back there is no train/inference mismatch, but a model hedging between two valid continuations can blend them. That risk shrinks as k shrinks and as the output becomes more constrained, which is why it is acceptable for word forms and short continuations and would not be for open-ended sentence generation. No beam search, no cache.

CASPr can in principle learn any generative task. Character-level generation is less throughput-efficient than subword-level generation for long texts, but it imposes no inherent ceiling on generative capability. The architecture can be augmented with optional subword generation tokens for efficiency. Because the token formalism is modality-agnostic, CASPr's approach extends to generative tasks in other modalities (music, audio) where composable features and geometric target spaces apply equally.

### 3.5 Trainable Target Tokens and Distance-Based Learning

#### 3.5.1 Rich Targets

CASPr does not predict discrete class indices. Projected outputs are compared to target representations that are themselves CASPr tokens with the same key-value-feature structure. Targets carry meaning: a sentiment target encodes valence, an NER target encodes entity type semantics, a language target encodes family membership and proximity to other languages. The model receives partial credit: predicting a target close to the correct one incurs a smaller loss than predicting a distant one. The targets can be thought of as *task-conditioned semantic attractors* that start as example-based centroids and gradually refine through gradient updates and contrastive signals.

#### 3.5.2 Three Types of Distance-Based Learning

CASPr's training objective operates over three types of distance relationships. An important clarification: distance-based learning in CASPr is not about absolute distances ("should be close to X, far from Y") but about **relative ordering** ("should be closer to X than to Y, however close they are"). The model learns that a French sentence should be closer to the French target than to the Spanish target, but it does not prescribe how close either should be in absolute terms. This relative framing is more robust: it does not require calibrating absolute distance thresholds, and it naturally accommodates tasks with different cluster tightness.

**Input-to-target distance.** The primary classification objective. The model's projection should be closer to the correct target than to any incorrect target:

    L_I→T = Σ_{i ≠ correct} max(0, d_correct − d_i + margin)

The requirement is relational, not absolute. The objective does not ask the projection to reach the correct target; it asks the projection to be **closer to the correct target than to any other**. The loss is exactly zero the moment that ordering holds, and positive in proportion to the violation when it does not.

This is the central mechanical commitment of distance-based learning in CASPr, and three properties follow from it directly. A solved example produces exactly zero gradient, so an over-represented task cannot distort shared representations no matter how often it is sampled (Section 3.5.5). There is no pressure to keep improving a prediction that is already correct, so capacity flows to what is still wrong. And the loss family is uniform: the precedence term of Section 3.5.3 is the same hinge over a longer list of asserted orderings, making L_I→T the special case where the only assertion is "correct target first".

**Reporting is a separate function.** For inference and interpretation, distances are turned into a distribution over the target space:

    p(target_i) = (1/d_i) / Σ_j (1/d_j)

Distances of 0.1 and 0.2 to two candidate targets give 0.667 and 0.333. This never enters training. It exists so a prediction can be reported as a distribution rather than as a bare nearest-neighbour, and an ε guards the singularity at d = 0, capping the maximum reportable probability.

Note that this expression is **scale invariant**: multiplying every distance by a constant leaves every probability unchanged. It therefore describes how the targets are arranged around the projection and carries no information about where the projection sits, which is why it is a ranking statistic and why confidence requires the separate machinery of Section 3.5.8.

**Input-to-input distance.** Contrastive learning between pairs of inputs operates as a form of prototypical clustering. All French sentences should be closer to each other AND to the French target token than they are to any sentence in another language or any other language target. This creates a dual constraint: within-class inputs cluster together (cohesion), and each cluster aligns with its target token (alignment). The combination ensures that the input space and the target space develop compatible geometries.

    L_I→I = L_contrastive(h_input_a, h_input_b, margin)

The exponential nature of pairwise comparisons within a mini-batch is a practical advantage: a batch of 32 examples from 4 classes contains up to 496 valid pairs, each providing a learning signal. This combinatorial explosion of comparisons encourages smaller datasets, as each batch extracts far more information than a batch of independent classification examples would.

**Target-to-target distance.** Relational constraints between targets. "Neutral" sentiment should be geometrically between "positive" and "negative"; Dutch should be closer to German than to Finnish; B-PER and I-PER should be closer to each other than to B-ORG:

    L_T→T = L_relational(e_target_a, e_target_b, constraint)

This trains the target embedding space to have meaningful geometry, ensuring that partial credit reflects real linguistic relationships.

**Distances for continuous and graded labels.** Distance-based learning naturally handles tasks where discrete labels are inappropriate or oversimplified. Sentiment analysis is not a categorization task; it is a projection onto a spectrum. Two sentences may both be positive, but one may be far more positive than the other. In CASPr, the target space for sentiment is a continuous region, and the model projects inputs to specific points along it. An annotator can provide graded annotations ("strongly positive," "mildly positive") without forcing them into discrete bins. This provides more agency to annotators: they can place examples at specific distances from each other, encoding nuanced judgments that would be lost in categorical labels. The resulting model inherits this nuance, producing predictions that carry information about intensity, not just polarity.

#### 3.5.3 Precedence Constraints

Beyond pairwise target-to-target distances, CASPr supports **precedence orderings** over all targets for a given input. Rather than just "this French sentence should be closest to the French target," a precedence constraint specifies:

    French < Spanish < Italian < German < Polish < Arabic < Japanese

where "<" means "should be closer to." This single ordering provides O(n²) pairwise constraints from one label, each encoding linguistic knowledge about language families. The loss is:

    L_precedence = Σ_{i<j} max(0, d(pred, target_i) - d(pred, target_j) + margin_ij)

The margins between ranks can be graded: the gap between French and Spanish should be smaller than the gap between French and Japanese. Precedence constraints are not required for every example. Most training examples have simple labels. But even a few examples with orderings disproportionately shape the target space geometry, and that geometry benefits all examples. Simple labels provide the data; orderings provide the structure.

Precedence orderings encode **intrinsic linguistic knowledge** that would otherwise require massive exposure to discover. The ordering "Spanish is closer to Catalan than Catalan is to English, and Catalan is closer to Spanish than to English" encodes centuries of linguistic typology in a single constraint. A language model would need extensive multilingual exposure to discover this relationship statistically. CASPr can inject it directly, and the geometric structure it creates benefits all subsequent learning, even for languages not mentioned in the ordering.

The total loss combines all types:

    L = λ₁ · L_I→T + λ₂ · L_I→I + λ₃ · L_T→T + λ₄ · L_precedence

L_I→T dominates; L_I→I and L_T→T provide structural regularization; L_precedence is used when ordering information is available.

#### 3.5.4 Dense Supervision: Why Each Example Carries More

The combination of rich features, multi-granularity labels, three distance types, and precedence constraints means each CASPr training example carries far more learning signal than a standard example:

| Component           | Standard approach                  | CASPr approach                          |
|---------------------|------------------------------------|-----------------------------------------|
| Input tokens        | Opaque embedding                   | Key-value-features with role, polarity  |
| Input structure     | Flat sequence                      | Hierarchical tree with labeled spans    |
| Supervision signal  | Cross-entropy (binary right/wrong) | Relational (closer to X than to Y)       |
| Target labels       | One-hot integers                   | Rich tokens with trainable embeddings   |
| Target relationships| None                               | T→T distance constraints                |
| Error structure     | All errors equal                   | Precedence ordering over all classes    |

A standard model sees "this sentence is French" and gets one bit of supervision. CASPr sees the same sentence and gets: character features for every character (free), span-level language labels (multi-granularity), sentence-level label with partial credit (graded distance), target geometry constraints (T→T), and precedence ordering over the target space. One training example does the work of dozens. This density of supervision is a core argument for why CASPr does not need a massive model to learn effectively.

#### 3.5.5 Natural Regularization

A critical property of the ranking hinge: **the gradient vanishes exactly when the prediction is already correct.** Once the projection is nearer the correct target than any incorrect one, by more than the margin, the loss is exactly zero and produces no gradient at all. This means:

- **Unbalanced task mixtures are safe.** Solved examples contribute zero gradient regardless of frequency.
- **No complex task sampling schedule is needed for correctness.** The loss landscape self-balances, so sampling affects convergence speed rather than final quality.
- **Overfitting is structurally discouraged.** Zero loss produces zero gradient, and nothing pushes a correct prediction to become more extreme.

This contrasts with cross-entropy, where even confident correct predictions produce non-zero gradients pushing toward a harder one-hot distribution, causing over-represented tasks to perpetually distort shared representations. It also contrasts with a likelihood objective over the reporting distribution above, which is never zero on a correctly ranked example and would therefore keep pulling correct predictions toward coincidence with their targets indefinitely.

#### 3.5.6 Training the Target Tokens

Target token embeddings are learned jointly with the model, enabling:

**Geometric organization.** Related targets cluster through training: languages by family, sentiments by valence. Reinforced by L_T→T constraints and inspectable after training.

**Dynamic extension via geometric placement.** To add Dutch:

    e_Dutch⁰ = α · e_German + β · e_English + γ · e_French

where α, β, γ reflect known linguistic distances, then refined with available data.

**Warm-starting from data.** When labeled data exists for a new target:

    e_new⁰ = (1/|D_new|) Σ_{x ∈ D_new} Pool(Encoder(x))

**Dynamic task modification.** A 3-class sentiment task becomes 5-class by adding two target embeddings. No retraining of encoder or projector needed.

#### 3.5.7 True Warm Start: Initializing the Entire Embedding Space

Because every component of CASPr carries rich information, the entire embedding space can be meaningfully initialized before any gradient-based training begins. This goes beyond standard random initialization: CASPr enables a "true warm start" where prior knowledge shapes the starting geometry.

**Target token initialization from examples.** Given a small set of examples for each target (e.g., 10 French sentences, 10 English sentences), each target token can be initialized as the average representation of its examples. If no trained encoder is available yet, examples can be embedded using character features alone (bypassing learned components) and averaged. This places each target where its data naturally clusters, giving the model a reasonable starting geometry, analogous to initializing k-means with informed centroids rather than random ones.

**Target-to-target constraints as initialization structure.** Known relationships between targets (language families, sentiment polarity scales, NER ontologies) can adjust initial placement before training begins. If French and Spanish should be close and both far from Japanese, the initial embeddings are placed accordingly.

**Task and feature embedding initialization.** Task tokens can be initialized from the average of their associated target embeddings. Feature embeddings (e.g., for "is_vowel=true") can be initialized from the average of all character embeddings carrying that feature, bootstrapped from character identity embeddings and lookup tables.

The combined effect is that the model starts with a geometry reflecting known linguistic structure. Training refines this geometry rather than discovering it from scratch. This has a practical consequence: because the starting point is already reasonable, CASPr can be retrained from scratch more easily than models that depend on billions of tokens to discover structure statistically. The true warm start, combined with the rich feature set, means the cost of retraining drops from "prohibitive" to "routine."

#### 3.5.8 Prediction, Ranking, and Confidence Are Three Outputs

A projection produces three separable outputs, and treating them as one is a mistake we want to name explicitly because it is the default in classification architectures.

**The prediction** is the nearest target. **The ranking** is the full ordered set of distances, which in CASPr is interpretable because targets carry meaning. **The confidence** is whether any of it should be trusted. These vary independently: the same prediction can arrive with different rankings, and the same ranking can arrive with very different confidence.

The distance-derived probability of Section 3.5.2 is a ranking statistic, not a confidence. Because it is scale invariant, the configurations d = (0.1, 0.2, 0.3) and d = (0.5, 1.0, 1.5) yield identical probabilities even though the projection is five times further from everything in the second case. A low top probability is consequently ambiguous between two situations that demand opposite handling: two good fits competing, which should return both, and a projection sitting nowhere near anything, which should return a low-trust flag.

CASPr therefore treats confidence as a profile of separate signals rather than a single number:

| Signal | Read from | Catches |
|--------|-----------|---------|
| Separation, d₂ − d₁ | the top two distances | decisiveness against genuine ambiguity |
| Absolute proximity, d₁ | the winning distance | how good the fit is in absolute terms |
| Typicality | d₁ against the validation distribution for that target | an atypical fit for this specific target |
| Reconstruction error | the projected vector alone | projections reached by unfamiliar routes |

The first three are free: arithmetic on quantities already computed, plus one percentile table per target built once from the validation split. Only reconstruction requires a model, and Section 3.9 demonstrates it.

That last signal is not redundant, and the argument is structural rather than empirical. Two inputs can produce identical distance vectors while differing in trustworthiness, because the projected space is higher-dimensional than the manifold training projections occupy. A point can be near a target and off-manifold at once. If such a case exists, no function of the distances can express the difference, which is exactly what it means for an anomaly to hide by projecting close to a known target.

We note that this separation is only available because prediction is geometric. A softmax over a classification head produces one number that has already collapsed all four signals, and the collapse is irreversible.

### 3.6 Robust Multi-Task Training

#### 3.6.1 Validation-Guided Adaptive Sampling

Each task keeps a sliding window H(t) of its last W validation losses. Three signals are read off that window, because a single loss value cannot express any of them:

    difficulty(t)  = mean(H(t)) / max_k mean(H(k))            how unsolved
    instability(t) = 1 + var(H(t)) / (max_k var(H(k)) + ε)     how much still moving
    urgency(t)     = max(1, 1 + β · slope(H(t)))               whether it is being forgotten

These are combined multiplicatively and temperature-scaled:

    priority(t) = difficulty(t) · instability(t) · urgency(t)
    p(t)        = priority(t)^α / Σ_k priority(k)^α

The product is deliberate. A sum would let one large signal carry a task whose other two signals say it needs no budget, whereas the product requires a task to be at least somewhat unsolved before instability earns it anything. Urgency is the exception that makes the asymmetry work: a task with near-zero difficulty and rising loss is still pulled back, because urgency multiplies rather than averages.

We expect α ∈ [1.0, 2.0] to be optimal. A sampling floor p_min = 1/(C·K) with C = 10 ensures no task is starved to the point where the urgency signal has nothing to read.

Difficulty is the only one of the three that separates a task that has converged from one that is merely stuck, which is why variance appears as its own term rather than as a proxy for progress.

#### 3.6.2 Convergence Speed vs. Final Quality

We claim that task ordering and mixing affect convergence speed but not final quality under contrastive learning. Different orderings should converge to similar final performance while cross-entropy baselines show ordering-dependent final quality.

### 3.7 Pre-Training Curriculum

CASPr is pre-trained on a set of tasks organized into conceptual stages that mirror how humans learn language, whether as children acquiring a first language or adults learning a second. The staging provides structure for exposition, but in practice **all tasks are thrown into the blender simultaneously** and the adaptive task sampler (Section 3.6.1) handles prioritization. The stages describe when tasks are introduced (earlier tasks first), not when they are completed: Stage 0 tasks continue running alongside Stage 3 tasks throughout training. The contrastive loss's natural regularization (Section 3.5.5) ensures that solved tasks do not interfere with ongoing learning. The curriculum can also be viewed as a **feature dropout schedule**: early stages provide most features, later stages drop progressively more.

#### Stage 0: Character-Level Foundation

- **Character property prediction:** Given a character, predict its features (script, vowel status, phonetic class). Establishes feature grounding.
- **Bigram frequency:** Given a character pair and language, predict frequency ("th" is common in English, rare in French).
- **Pronounceability:** Given a short sequence, predict whether it is pronounceable ("str" valid in English/German; "ngx" invalid in most languages).

#### Stage 1: Fundamental Structure

- **Invalid text detection** via the null task: random bytes, shuffled characters, reversed text, word soup, typos, grammar violations.
- **Script and language family identification.**
- **Word boundary detection:** Given text with whitespace removed, predict word boundaries. Same task as hashtag segmentation (#NowThatcherIsDead) and camelCase/snake_case splitting in code.
- **Number comparison and arithmetic:** Using templates and digit features. With 10 examples (digits 0-9), teach odd/even. With a few dozen comparison pairs, teach ordering. Tests whether the model generalizes to unseen comparisons.

#### Stage 2: Word-Level and Morphological Understanding

Word-level tasks exploit curated lexical resources that are smaller, cleaner, and more governable than web-crawled text. Character-level processing is a prerequisite that unlocks this category of training data: BPE models cannot reliably learn morphological patterns because the unit of analysis keeps changing shape across contexts.

**Vocabulary / lexical knowledge tasks:**

- **Word group classification:** Words into semantic categories (colors, animals, cities, body parts, professions) across languages. "Rouge," "red," and "rot" map to the same group despite surface differences.
- **Dictionary-based structural learning:** Word-to-definition and definition-to-word matching using dictionary entries. Each entry is a compact, curated mapping far richer per token than raw text. "Ephemeral: lasting for a very short time" teaches word semantics in one example. Wiktionary covers 7+ million entries across hundreds of languages. Cross-lingual dictionary learning reinforces the shared conceptual store: "chat" (FR), "cat" (EN), "Katze" (DE) all map to similar definitions.
- **Acronym expansion:** "NATO" maps to "North Atlantic Treaty Organization." Character-level models can observe that N=North, A=Atlantic, etc.

**Morphological analysis tasks:**

- **Syllable splitting and morpheme identification.**
- **Morphological feature prediction:** Given word and language, predict number, gender, tense, person. Using UniMorph (Kirov et al., 2018), covering 169 languages.
- **Real word detection (null task):** "flurb" → NO, "cat" → YES, "caet" → NO (typo).

**Morphological generation tasks** (bridge between understanding and generation):

- **Pluralization:** "cat" → "cats", "chat" → "chats", "Katze" → "Katzen".
- **Conjugation:** "manger" + present + 1st singular → "mange".
- **Derivation:** "happy" + noun → "happiness"; "happy" + adverb → "happily".

Cross-lingual patterns emerge naturally from these tasks.

**POS tagging.** Token-level syntactic classification.

**Data governance advantage.** Word-level datasets are the most governable training data possible. A dictionary entry is a single, verifiable fact. You can inspect every entry, trace where knowledge came from, and remove an entry knowing exactly what was removed. Compare this to a sentence in a web crawl, where you cannot determine what the model learned, cannot verify accuracy, and cannot remove influence.

#### 3.7.1 Template-Based and Placeholder Learning

CASPr's hierarchical token structure supports abstract inputs where nodes carry features describing what they represent without specifying concrete content.

**Templates as training data.** "I ate a [fruit], and it was [positive_adjective]" encodes a structural rule: any matching sentence has positive sentiment. A placeholder is not a new kind of node. It is an ordinary span whose value says the region is a placeholder rather than explicit content, and whose features carry the meaning that the characters would otherwise have carried:

    (key=span, value=placeholder, features={category=food, subcategory=fruit})

This is the same construction as any other token, with the unusual property that the value carries little of the meaning and the features carry nearly all of it. Mechanically it is the span-level masking of Section 3.2.7 applied deliberately rather than as corruption: keep the span node, remove its inner character tokens, and let the features describe what was removed. One template thereby replaces hundreds of concrete examples, which is a direct contribution to the data-efficiency claim.

**Template expansion.** Concrete examples generated from word group vocabularies. The model trains on both abstract templates and instantiations.

**Partial and redacted inputs.** "The patient reported feeling [REDACTED] after the procedure" preserves structural information through placeholder features. CASPr can learn from redacted or anonymized datasets where structural information (the most transferable knowledge) is preserved.

**Morphological rules as templates.** "A word ending in 's' is typically plural in English" expressed with confidence 0.8 (not 1.0), encoding that exceptions exist. The model learns rules and exceptions simultaneously.

#### Stage 3: Semantic and Cross-Lingual

Sentiment analysis with graded targets. NER as span-level recognition. Semantic similarity with I→I distance. Cross-lingual alignment via parallel text. Textual entailment. Short phrase translation. Dictionary matching across languages. Emoji sentiment analysis.

#### 3.7.2 The Knowledge Lifecycle: Features vs. Tasks

A natural question: if a property can be provided as a feature, why also train a task that predicts it?

Features are **injected knowledge**: things known before the model runs. Tasks are **learned knowledge**: patterns the model discovers and embeds. The same piece of linguistic knowledge at both levels is not redundant but complementary. When you provide is_vowel as a feature on a known character, the model gets the answer for free. When you train vowel prediction as a task, the model learns the *pattern*: which positions, contexts, and shapes correlate with vowelness. The feature gives the fact; the task gives the generalization.

The payoff comes with **masked characters**: the model cannot read a masked character's features. But if it has learned vowel patterns, it can predict whether position 3 of a 5-character English word is likely a vowel, narrowing candidates from 26 to 5. This is a massive information gain from one learned pattern.

Knowledge follows a **graduation lifecycle**: it starts as explicit features (injected by the practitioner), becomes training tasks (the model learns to predict them), and eventually becomes implicit encoder knowledge (the model internalizes the patterns). Testing this graduation (train the task, then drop the feature, measure downstream impact) is an informative ablation that measures how well knowledge has been internalized.

### 3.8 Case Study: Post-Deployment Attention Correction

Because CASPr uses distance-based learning, the same contrastive principle applies to any intermediate representation. We demonstrate this as a practical post-deployment tool.

Consider grammatical gender prediction in French. A model may correctly predict "chaise" as feminine but attend to "ch-" (spuriously correlated) rather than "-aise" (morphologically informative). A contrastive adjustment on the attention matrix nudges attention using approximately 50 corrective examples. This supports both positive guidance (attend more to endings) and **negative guidance** (attend less to beginnings) without prescribing where attention should go. Only attention weights are adjusted; encoder, projector, and targets remain frozen.

### 3.9 Case Study: Outlier Detection via Projection Geometry

Every CASPr prediction produces a projection in the target space. During training, the model learns to project inputs into specific regions, with each region corresponding to a known target.

The key insight is not that anomalies will necessarily be far from all targets. In fact, anomalous inputs may "hide" by projecting close to known targets. The signal comes from distinguishing **educated projections** from **random projections**: inputs the model has learned to handle land in expected regions with consistent internal patterns, while inputs the model has never seen may land in positions that look superficially normal but lack the consistency of learned projections.

A lightweight autoencoder (2-layer MLP) trained to reconstruct projected representations captures this distinction. In-distribution inputs are projected through learned pathways and have low reconstruction error. Out-of-distribution inputs may land near known targets but arrive there through unfamiliar pathways, producing higher reconstruction error. This distinguishes a model that "knows" its answer (educated guess) from one that is guessing randomly.

Demonstrated on language detection: a model trained on English, French, and German projects Italian into the Romance region (near French) with moderate reconstruction error (reasonable priors but no Italian training). Dutch projects into the Germanic region with similar moderate error. Finnish produces high error. Random strings produce maximal error. The gradient from "educated guess" through "reasonable extrapolation" to "no basis for prediction" is itself informative and falls naturally from the projection geometry.

---

## 4. Experimental Setup

### 4.1 Model Configurations

| Config      | Layers | Heads | Hidden | Params |
|-------------|--------|-------|--------|--------|
| CASPr-Tiny  | 4      | 4     | 256    | ~5M    |
| CASPr-Small | 6      | 6     | 384    | ~20M   |
| CASPr-Base  | 8      | 8     | 512    | ~60M   |

These sizes are deliberately small. The claim is that rich input representations and distance-based learning compensate for model size.

### 4.2 Training Data

- **Stage 0-1:** Synthetically generated (~1M examples). Zero real corpus cost.
- **Stage 2:** Wiktionary dictionary entries for EN, FR, DE. UniMorph morphological databases (Kirov et al., 2018). Curated word group vocabularies from Wiktionary category pages. Wikipedia subsets in EN, FR, DE (~100M characters per language, approximately 1% of BERT's training data).
- **Stage 3:** Curated parallel, similarity, and NLI corpora (~10M sentence pairs). Bilingual dictionary and phrase book extracts for short translation. SemEval-2018 Task 2 for emoji sentiment.
- **Cross-lingual holdout:** Dutch is excluded from all training entirely.

### 4.3 Baselines

- **BERT-base** (Devlin et al., 2019): 110M parameters, ~3.2B training words.
- **BERT-small**: comparable parameter count to CASPr-Small.
- **mBERT** (Devlin et al., 2019): multilingual BERT.
- **XLM-R-base** (Conneau et al., 2020): cross-lingual baseline.
- **ByT5-small** (Xue et al., 2022): byte-level model.
- **PIXEL** (Rust et al., 2023): 86M parameters, pixel-based.
- **T-FREE** (Deiseroth et al., 2024): tokenizer-free trigram embeddings.

All baselines at matched data budget where possible, or evaluated at matched compute.

### 4.4 Evaluation

#### 4.4.1 Token-Level Tasks

- **POS tagging:** Universal Dependencies (EN, FR, DE; zero-shot NL).
- **NER:** CoNLL-2002/2003 (EN, DE; zero-shot NL).
- **Chunking:** CoNLL-2000.

#### 4.4.2 Sequence-Level Tasks

- **Sentiment analysis:** SST-2, SST-5 (Socher et al., 2013), multilingual Amazon Reviews (Keung et al., 2020).
- **Language detection:** including unseen languages.
- **Invalid text detection:** across corruption types (null task evaluation).

#### 4.4.3 Pair-Level Tasks

- **Textual entailment:** MNLI (Williams et al., 2018), XNLI (Conneau et al., 2018b).
- **Semantic similarity:** STS Benchmark (Cer et al., 2017), cross-lingual STS.
- **Paraphrase detection:** MRPC (Dolan and Brockett, 2005).

#### 4.4.4 Word-Level and Generative Tasks

- **Word group classification:** Classify words into semantic categories (colors, animals, cities, etc.) across EN, FR, DE, and zero-shot NL. Dataset: curated from Wiktionary.
- **Morphological generation:** Given base forms, produce plurals and conjugations. Dataset: UniMorph (Kirov et al., 2018) for EN, FR, DE; zero-shot NL.
- **Dictionary matching:** Given a word, retrieve its definition from a candidate set (and vice versa). Dataset: Wiktionary extracts.
- **Short phrase translation:** Translate words and short phrases (≤5 words) between EN/FR/DE. Evaluate with chrF at character level.
- **Word boundary detection:** Given text with whitespace removed, predict word boundaries. This is the same task as hashtag segmentation and camelCase splitting.
- **Emoji sentiment analysis:** SemEval-2018 Task 2.

#### 4.4.5 Source Code Tasks

To demonstrate that CASPr's formalism generalizes beyond natural language, we include two source code tasks where the AST provides hierarchical structure and rich features that map directly to CASPr's token formalism:

- **Variable name prediction:** Mask a variable name in a short Python function and predict it character by character. The masked span node retains AST features (role=parameter, used_in=sum_call) while its character content is removed.
- **Bug detection (null task):** Given a short code snippet, determine whether it contains a bug (typo in variable name, wrong operator, etc.).

#### 4.4.6 Educated Guessing on Unseen Languages

The model is trained on EN, FR, DE only. We evaluate on languages never seen during training, at varying linguistic distances:

- **Dutch** (close: Germanic, Latin script, shares extensive vocabulary with English and German)
- **Italian** (moderate: Romance, Latin script, shares patterns with French)
- **Finnish** (distant: Uralic, Latin script, different morphological structure)
- **Arabic** (very distant: Semitic, different script)

The hypothesis is not specific to any one language. It is that **educated guessing is possible whenever sufficient feature overlap exists** between training and test languages, and that guess quality degrades gracefully as linguistic distance increases. We expect Dutch to perform best, Italian next, Finnish worse, and Arabic worst, but all above chance for tasks where character features carry information. Even a made-up language using Latin script and Germanic morphological patterns should receive above-chance performance, because the features (not the language) are what the model has learned to exploit. CASPr does not memorize languages; it learns patterns that transfer through features.

Comparisons: CASPr (no target language) vs. mBERT (trained on target) vs. CASPr + 100 sentences (warm-started target) vs. XLM-R vs. random.

#### 4.4.7 Multi-Task Robustness

- Five task orderings: simultaneous, curriculum, reverse, random, single-then-all.
- Deliberately unbalanced mixtures (80/5/5/5/5).
- Per-task gradient norm tracking (contrastive vs. cross-entropy).

#### 4.4.8 Target Token and Distance Dynamics

- Visualization of target space evolution during training.
- Geometric vs. random Dutch initialization.
- Mid-training class addition (3 to 5 sentiment).
- Target-to-target constraint impact on target geometry.
- Precedence constraint impact on error patterns.

### 4.5 Ablation Studies

1. Feature ablation (rich tokens vs. plain character embeddings).
2. The ranking hinge of Section 3.5.2 vs. softmax cross-entropy over inner products. Note that the reciprocal-distance expression in that section is a reporting function for inference and never enters this comparison; the actual training objective being ablated is the relational hinge, which asserts only that the correct target sit nearer than every incorrect one, not a probability model at all.
3. Three-type vs. single-type (I→T only) distance learning.
4. Precedence constraints vs. no precedence.
5. Soft projector via cross-attention vs. per-task classification heads.
6. Gated fusion vs. simple sum.
7. Feature dropout (rates 0, 0.1, 0.2, 0.3; structured vs. random).
8. Polarity features (with vs. without).
9. Trainable vs. fixed target tokens.
10. Curriculum vs. joint training.
11. Hierarchical vs. flat input structure.
12. Inter-task attention vs. independent task heads.
13. Template-based training (with vs. without templates).
14. Word-level curriculum ablation: no word-level pre-training vs. vocabulary tasks only vs. morphological tasks only vs. generation tasks only vs. all combined.
15. Knowledge lifecycle: train the vowel/POS prediction tasks, then drop corresponding features, measure downstream impact.

### 4.6 Training Details

- **Optimizer:** AdamW (Loshchilov and Hutter, 2019) with linear warmup and cosine decay.
- **Hardware:** Single NVIDIA RTX 3090 or 4090.
- **Training time:** Target < 48 hours for CASPr-Base.
- **Multi-task sampling:** Adaptive with α = 1.0 (ablated).
- **Gate initialization:** Bias initialized negative to prefer identity early.
- **Feature dropout:** p_drop = 0.15 (ablated).

---

## 5. Results

### 5.1 Main Results

*[Table 1: Performance across all tasks for CASPr-{Tiny, Small, Base} vs. baselines. Metrics: accuracy for classification, F1 for NER/POS, Spearman for STS, chrF for translation.]*

### 5.2 Educated Guessing on Unseen Languages

*[Table 2: Zero-shot performance across NL, IT, FI, AR at varying linguistic distances. Expected: performance degrades gracefully with distance. Dutch significantly above random on structural tasks. Italian above random on Romance-pattern tasks. Finnish above random where Latin-script features help. Arabic near random for most tasks but possibly above chance for universal structural patterns.]*

### 5.3 Data Efficiency

*[Figure 1: Learning curves showing performance vs. training data fraction. Expected: CASPr reaches 90% of peak at approximately 1/10 the data required by BERT-base.]*

### 5.4 Multi-Task Robustness

*[Table 3: Performance under five orderings. Mean ± std for contrastive vs. cross-entropy.]*

*[Figure 2: Per-task gradient norms under 80/5/5/5/5 imbalance. Contrastive: dominant task gradient drops to near-zero. Cross-entropy: dominant task gradient persists.]*

### 5.5 Distance Type and Precedence Analysis

*[Table 4: Ablation of distance types. I→T only vs. +I→I vs. +T→T vs. all three vs. all three + precedence. Expected: all three outperforms any subset; precedence has strongest effect on target geometry and error patterns.]*

### 5.6 Word-Level Curriculum Ablation

*[Table 5: Downstream task performance as a function of word-level pre-training. No word-level vs. vocabulary only vs. morphological only vs. generation only vs. all combined. Expected: each category helps different downstream tasks; combined outperforms any subset; the gap between all-word-level and no-word-level measures the value of structured lexical knowledge.]*

### 5.7 Component Ablation Results

*[Table 6: Each row removes one element from CASPr-Small. Expected importance ordering: distance learning, character features, gated fusion, feature dropout, trainable targets, polarity.]*

### 5.8 Word-Level and Generative Task Results

*[Table 7: Word group classification, morphological generation, dictionary matching, short translation, word boundary detection. Per-language including zero-shot NL. Expected: dictionary and word group tasks show strong cross-lingual transfer; morphological generation transfers regular patterns well but requires data for irregulars.]*

### 5.9 Source Code Results

*[Table 8: Variable name prediction and bug detection. Compare CASPr with AST features vs. CASPr without vs. baselines. Expected: AST features provide substantial gains; character-level processing naturally handles camelCase/snake_case identifiers.]*

### 5.10 Template Learning Analysis

*[Table 9: Effect of template-based training. No templates vs. templates only vs. templates + concrete examples. Expected: templates alone provide meaningful signal; combined yields best results.]*

### 5.11 Knowledge Lifecycle Analysis

*[Table 10: Train feature-prediction tasks (vowel, POS), then drop corresponding features at inference, measure downstream impact. Expected: if the encoder has internalized the patterns, feature removal has minimal effect, demonstrating knowledge graduation from explicit features to learned representations.]*

### 5.12 Target Token Dynamics

*[Figure 3: t-SNE of language detection target space showing EN, FR, DE and unseen NL, IT, FI, random strings.]*

*[Figure 4: Sentiment class addition with geometric vs. random initialization.]*

### 5.13 Attention Correction Case Study

*[Table 11: French gender prediction attention alignment before/after correction with ~50 examples.]*

### 5.14 Outlier Detection Case Study

*[Table 12: Anomaly scores for in-distribution vs. out-of-distribution inputs.]*

*[Figure 5: t-SNE of projection space with language clusters and unseen language positions.]*

### 5.15 Qualitative Analysis

*[Figure 6: Gating weights by task, showing which features receive highest gate values.]*

*[Figure 7: Feature dropout degradation curves showing graceful performance decline.]*

*[Figure 8: Inter-task attention patterns showing which tasks attend to which.]*

*[Figure 9: Target token trajectories during training showing language clustering evolution.]*

---

## 6. Conclusion

We introduced CASPr (Character-Attentive Structured Projections), a framework for language understanding that replaces opaque token embeddings with structured, composable representations carrying explicit linguistic knowledge. By unifying inputs, tasks, and targets under a single key-value-feature formalism, and by training through three types of distance-based learning with precedence constraints over trainable target tokens, CASPr addresses fundamental bottlenecks in current NLP: the rigidity of tokenization, the poverty of cross-entropy supervision, the wastefulness of forcing all tasks into sequence-to-sequence generation, and the conflation of knowledge with its surface expression.

Our experiments demonstrate [key findings to be filled]. The Dutch experiment shows that shared character-level features enable meaningful zero-shot transfer to unseen languages, supporting the hypothesis that linguistic knowledge can be encoded explicitly rather than discovered statistically from massive data. The multi-task robustness results confirm that contrastive distance-based learning naturally self-balances across unbalanced task mixtures. The word-level curriculum ablation demonstrates that structured, curated resources (dictionaries, morphological databases) provide learning signal far denser per example than raw text corpora, and that character-level models are uniquely positioned to exploit these resources. The target token dynamics show that meaningful geometric structure emerges in the target space and that new labels can be introduced through geometric placement.

CASPr is not designed to be a frontier conversational AI. However, the projection-based framework is not inherently limited to classification. Operating at the character level, CASPr can in principle learn any generative task, albeit less efficiently than architectures with subword vocabularies optimized for generation throughput. The architecture can be augmented with optional subword generation tokens for efficiency. Through continuation tokens and structured projection, CASPr performs word translation, morphological generation, and definition matching within the same architecture. This positions CASPr not as a pure encoder but as a unified system for structured language understanding and constrained generation, suitable for applications like multilingual chatbots where classification, tagging, and simple generation coexist. Because the token formalism is modality-agnostic, CASPr's philosophy of rich features, geometric supervision, and meaningful targets could extend to other modalities including music, code, and structured data.

We believe the core insight, that linguistically informed representations can substitute for scale, points toward a future where capable NLP models can be trained by researchers and practitioners with modest resources, not only by hyperscalers.

**Limitations.** CASPr operates at the character level, creating longer sequences than subword models, which may limit applicability to very long documents without hierarchical pooling. The current feature set is limited to deterministic Unicode properties and linguistic lookup tables; richer features (full IPA transcription, etymological data) would strengthen transfer but add complexity and external dependencies. The polarity mechanism has not been extensively validated beyond simple negation cases. Inter-task attention's computational cost scales quadratically with the number of simultaneous tasks. Template-based learning requires template design, which introduces its own form of human effort, though arguably more transparent and reusable than data annotation. The cross-attention projection mechanism adds computational cost compared to simple classification heads, though it provides greater flexibility and inter-task reasoning.

---

## 7. Future Work

### 7.1 Generative Extensions

Extending CASPr to longer-form autoregressive generation with enriched representations and distance-based decoding. The architecture can be augmented with optional subword-level generation tokens alongside the character-level backbone for throughput efficiency.

### 7.2 Multi-Dimensional Distances

Explicitly separating the distance space into named dimensions (semantic, syntactic, stylistic, language identity) so the model learns that two sentences can be close in topic but far in sentiment. The task-conditioned projector could learn to weight dimensions differently per task.

### 7.3 Attention Supervision at Training Time

Applying contrastive objectives to attention during pre-training could accelerate learning. Attention supervision could be generated from syntactic parses, saliency maps of larger models, or annotated rationale datasets, a form of knowledge distillation that transfers reasoning patterns rather than outputs.

### 7.4 The Full Polyglot Experiment

Holdouts at increasing linguistic distance: Dutch (easy, cognate), Italian (medium, Romance but unseen), Finnish (hard, different family), Mandarin (very hard, different script and family), mapping the limits of educated guessing as a function of feature overlap.

### 7.5 Phonetic Features and Cross-Script Transfer

Full IPA transcription as a parallel feature sequence would bridge scripts that share no characters. The Japanese "タクシー" (takushī) and English "taxi" share no character features but have similar phonetic representations. Phonetic features could enable cross-script transfer that even PIXEL (which relies on visual similarity) cannot achieve.

### 7.6 Complex Embeddings

Selectively using complex-valued embeddings (RotatE-style rotations) for task projections to enable norm-preserving transformations and asymmetric relation modeling. Preliminary exploration suggests benefits for tasks with directional relationships.

### 7.7 Continuous Learning

New tasks require only new task tokens and target embeddings. Studying catastrophic forgetting resistance under prolonged incremental task addition, with the hypothesis that contrastive learning's zero-gradient-at-convergence property provides natural protection.

### 7.8 Markup Language Representation

CASPr tokens can be serialized as structured markup (HTML/XML-like). This opens the door to models that read annotated text natively, where text and its annotations (POS tags, entity labels, semantic roles) are part of the same token stream, enabling learning from richly annotated corpora without a separate pipeline.

### 7.9 Inter-Task Reasoning and Task Dropout

Deeper exploration of cooperative reasoning between task queries. Can task dropout during training create robust inter-task representations? Can learned task adjacency graphs reveal which tasks benefit from cooperation?

### 7.10 Isometric Task Spaces

If multiple projectors are trained for the same task with different initializations, their target spaces should be approximately isometric (the same geometric relationships hold, just rotated). If isometry also holds across different tasks, those tasks share geometric structure that could be exploited through Procrustes-style alignment, mirroring Conneau et al.'s (2018) cross-lingual alignment but at the task level.

### 7.11 Neurolinguistic Parallels

The shared-encoder + language-specific-projector architecture mirrors hypotheses about bilingual cognition. Representational similarity analysis could test whether CASPr's internal representations correlate with neural patterns in multilingual speakers.

### 7.12 Beyond Text: Cross-Modal Applicability

The challenges CASPr addresses (opaque tokenization, monolithic supervision, scale dependence, lack of explicit structure) recur across modalities.

**Audio and music.** Musical notes are natural CASPr tokens: key=note, value=C4, features={duration=quarter, instrument=piano, dynamic=forte}. Music generation becomes projection into a target space of possible next notes, with distance-based learning exploiting the well-understood geometric structure of consonance and harmonic function.

**Source code at scale.** Full AST-based code understanding, code completion, type inference, and cross-programming-language transfer (Python and JavaScript share structural patterns despite different syntax).

**Images.** The token formalism could represent visual elements at higher abstraction: image patches with features, scene graphs as tree-structured inputs, or document images where text and visual elements coexist.

**Structured data.** Database records and knowledge graph triples as CASPr tokens with schema features.

**Molecular sequences.** DNA, RNA, and protein sequences where each residue carries well-understood biochemical features (hydrophobicity, charge, structural propensity) directly analogous to character features.

The broader claim is not that CASPr is a universal architecture, but that the *philosophy* of CASPr (make tokens rich, make supervision geometric, make targets meaningful, make structure explicit) addresses challenges that transcend any single modality.

---

## References

Abutalebi, J. and Green, D.W. (2007). Bilingual language production: The neurocognition of language representation and control. *Journal of Neurolinguistics*, 20(3):242-275.

Artetxe, M. and Schwenk, H. (2019). Massively multilingual sentence embeddings for zero-shot cross-lingual transfer and beyond. *Transactions of the ACL*, 7:597-610.

Bahdanau, D., Cho, K., and Bengio, Y. (2014). Neural machine translation by jointly learning to align and translate. *arXiv:1409.0473*.

Bao, Y., Gallé, M., and Labeau, M. (2018). Deriving machine attention from human rationales. *Proceedings of EMNLP*.

Batsuren, K. et al. (2024). A large-scale morphological analysis of world languages. *Proceedings of ACL*.

Bender, E.M. and Friedman, B. (2018). Data statements for natural language processing. *Transactions of the ACL*, 6:587-604.

Bender, E.M., Gebru, T., McMillan-Major, A., and Shmitchell, S. (2021). On the dangers of stochastic parrots: Can language models be too big? *Proceedings of FAccT*.

Bhattacharjee, D. et al. (2022). MulT: An end-to-end multitask learning transformer. *Proceedings of CVPR*.

Biega, A.J. et al. (2020). Operationalizing the legal principle of data minimization for personalization. *Proceedings of SIGIR*.

Bolukbasi, T. et al. (2016). Man is to computer programmer as woman is to homemaker? Debiasing word embeddings. *Proceedings of NeurIPS*.

Carlini, N. et al. (2021). Extracting training data from large language models. *Proceedings of USENIX Security*.

Caruana, R. (1997). Multitask learning. *Machine Learning*, 28:41-75.

Cer, D. et al. (2017). SemEval-2017 Task 1: Semantic textual similarity. *Proceedings of SemEval*.

Chen, T. et al. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of ICML*.

Christiano, P.F. et al. (2017). Deep reinforcement learning from human preferences. *Proceedings of NeurIPS*.

Church, K.W. and Mercer, R.L. (1993). Introduction to the special issue on computational linguistics using large corpora. *Computational Linguistics*, 19(1):1-24.

Cohan, A. et al. (2020). Learning disentangled representations of texts with application to biomedical abstracts. *Proceedings of EMNLP*.

Collobert, R. and Weston, J. (2008). A unified architecture for natural language processing. *Proceedings of ICML*.

Collobert, R. et al. (2011). Natural language processing (almost) from scratch. *JMLR*, 12:2493-2537.

Conneau, A. et al. (2018). Word translation without parallel data. *Proceedings of ICLR*.

Conneau, A. et al. (2018b). XNLI: Evaluating cross-lingual sentence representations. *Proceedings of EMNLP*.

Conneau, A. et al. (2020). Unsupervised cross-lingual representation learning at scale. *Proceedings of ACL*.

Crinion, J. et al. (2006). Language control in the bilingual brain. *Science*, 312(5779):1537-1540.

Deiseroth, B. et al. (2024). T-FREE: Subword tokenizer-free generative LLMs via sparse representations. *Proceedings of EMNLP*.

Devlin, J. et al. (2019). BERT: Pre-training of deep bidirectional transformers. *Proceedings of NAACL*.

Di, J. et al. (2024). Projected task-specific layers for multi-task reinforcement learning. *arXiv:2309.08776*.

Dolan, W.B. and Brockett, C. (2005). Automatically constructing a corpus of sentential paraphrases. *Proceedings of IWP*.

Donahue, C. et al. (2019). Adversarial audio synthesis. *Proceedings of ICLR*.

Dubey, A. et al. (2024). The Llama 3 herd of models. *arXiv:2407.21783*.

El Boukkouri, H. et al. (2020). CharacterBERT: Reconciling ELMo and BERT for word-level open-vocabulary representations. *Proceedings of COLING*.

Elman, J.L. (1990). Finding structure in time. *Cognitive Science*, 14(2):179-211.

Gao, T., Yao, X., and Chen, D. (2021). SimCSE: Simple contrastive learning of sentence embeddings. *Proceedings of EMNLP*.

Green, D.W. (2003). The neural basis of the lexicon and the grammar in L2 acquisition. In van Hout et al. (Eds.), *The Lexicon-Syntax Interface in Second Language Acquisition*. John Benjamins.

Gunel, B. et al. (2020). Supervised contrastive learning for pre-trained language model fine-tuning. *Proceedings of ICLR*.

Hadsell, R., Chopra, S., and LeCun, Y. (2006). Dimensionality reduction by learning an invariant mapping. *Proceedings of CVPR*.

He, Z. et al. (2024). HDT: Hierarchical document transformer. *Proceedings of CoLM*.

Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8):1735-1780.

Hoffmann, J. et al. (2022). Training compute-optimal large language models. *Proceedings of NeurIPS*.

Houlsby, N. et al. (2019). Parameter-efficient transfer learning for NLP. *Proceedings of ICML*.

Huang, J.Y., Huang, K.H., and Chang, K.W. (2021). Disentangling semantics and syntax in sentence embeddings. *Proceedings of NAACL*.

Jain, S. and Wallace, B.C. (2019). Attention is not explanation. *Proceedings of NAACL*.

Ji, Y. et al. (2021). DNABERT: pre-trained bidirectional encoder representations from transformers model for DNA-language in genome. *Bioinformatics*, 37(15):2112-2120.

Kandpal, N. et al. (2023). Large language models struggle to learn long-tail knowledge. *Proceedings of ICML*.

Kaplan, J. et al. (2020). Scaling laws for neural language models. *arXiv:2001.08361*.

Karampatsis, R.M. et al. (2020). Big code != big vocabulary: Open-vocabulary models for source code. *Proceedings of ICSE*.

Kaushal, A. and Mahowald, K. (2022). What do tokens know about their characters and how do they know it? *Proceedings of NAACL*.

Keung, P. et al. (2020). The multilingual Amazon Reviews corpus. *Proceedings of EMNLP*.

Kirkpatrick, J. et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13):3521-3526.

Kirov, C. et al. (2018). UniMorph 2.0: Universal morphology. *Proceedings of LREC*.

Koren, Y., Bell, R., and Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer*, 42(8):30-37.

Kornai, A. (2010). The algebra of lexical semantics. *Proceedings of Mathematics of Language*.

Kudo, T. (2018). Subword regularization: Improving neural network translation models with multiple subword candidates. *Proceedings of ACL*.

Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Proceedings of NeurIPS*.

Liversedge, S.P. et al. (2016). Universality in eye movements and reading: A trilingual investigation. *Cognition*, 147:1-20.

Liu, L. et al. (2017). Exploiting task-oriented resources to learn word embeddings for clinical abbreviation expansion. *Proceedings of BioNLP Workshop*.

Lopez-Paz, D. and Ranzato, M. (2017). Gradient episodic memory for continual learning. *Proceedings of NeurIPS*.

Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization. *Proceedings of ICLR*.

Lotz, J.F. et al. (2023). Text rendering strategies for pixel language models. *Proceedings of EMNLP*.

McCann, B. et al. (2018). The natural language decathlon: Multitask learning as question answering. *arXiv:1806.08730*.

Mikolov, T. et al. (2013). Efficient estimation of word representations in vector space. *arXiv:1301.3781*.

Mikolov, T., Le, Q.V., and Sutskever, I. (2013b). Exploiting similarities among languages for machine translation. *arXiv:1309.4168*.

Nguyen, X.P. et al. (2020). Tree-structured attention with hierarchical accumulation. *Proceedings of ICLR*.

Northcutt, C.G. et al. (2021). Pervasive label errors in test sets destabilize machine learning benchmarks. *Proceedings of NeurIPS*.

Novak, P.K. et al. (2015). Sentiment of emojis. *PLoS ONE*, 10(12):e0144296.

Oord, A. van den, Li, Y., and Vinyals, O. (2018). Representation learning with contrastive predictive coding. *arXiv:1807.03748*.

Ouyang, L. et al. (2022). Training language models to follow instructions with human feedback. *Proceedings of NeurIPS*.

Pagnoni, A. et al. (2024). Byte Latent Transformer: Patches scale better than tokens. *arXiv:2412.09871*.

Patterson, K. et al. (2007). Where do you know what you know? *Nature Reviews Neuroscience*, 8(12):976-987.

Pennington, J. et al. (2014). GloVe: Global vectors for word representation. *Proceedings of EMNLP*.

Peters, M. et al. (2018). Deep contextualized word representations. *Proceedings of NAACL*.

Petrov, A. et al. (2023). Language model tokenizers introduce unfairness between languages. *arXiv:2305.15425*.

Provilkov, I., Emelianenko, D., and Voita, E. (2019). BPE-dropout: Simple and effective subword regularization. *Proceedings of ACL*.

Radford, A. et al. (2018). Improving language understanding by generative pre-training. *OpenAI Technical Report*.

Radford, A. et al. (2021). Learning transferable visual models from natural language supervision. *Proceedings of ICML*.

Raffel, C. et al. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *JMLR*, 21(140):1-67.

Rust, P. et al. (2023). Language modelling with pixels. *Proceedings of ICLR*.

Schank, R.C. and Abelson, R.P. (1977). *Scripts, Plans, Goals, and Understanding*. Lawrence Erlbaum.

Schopf, T. et al. (2023). AspectCSE: Sentence embeddings for aspect-based semantic textual similarity. *Proceedings of RANLP*.

Sennrich, R. et al. (2016). Neural machine translation of rare words with subword units. *Proceedings of ACL*.

Shumailov, I. et al. (2023). The curse of recursion: Training on generated data makes models forget. *arXiv:2305.17493*.

Sileo, D. et al. (2022). Analysis and prediction of NLP models via task embeddings. *Proceedings of LREC*.

Singh, A.K. and Strouse, D. (2024). Tokenization counts: The impact of tokenization on arithmetic in frontier LLMs. *arXiv*.

Snell, J. et al. (2017). Prototypical networks for few-shot learning. *Proceedings of NeurIPS*.

Socher, R. et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. *Proceedings of EMNLP*.

Sosnowski, W. et al. (2022a). Distance metric learning loss functions in few-shot scenarios of supervised language models fine-tuning. *arXiv:2211.15195*.

Sosnowski, W. et al. (2022b). Revisiting distance metric learning for few-shot natural language classification. *arXiv:2211.15202*.

Strubell, E. et al. (2019). Energy and policy considerations for deep learning in NLP. *Proceedings of ACL*.

Tay, Y. et al. (2022). Charformer: Fast character transformers via gradient-based subword tokenization. *Proceedings of ICLR*.

Tubaro, P. and Casilli, A.A. (2019). Micro-work, artificial intelligence and the automotive industry. *Journal of Industrial and Business Economics*, 46:333-345.

Tunstall, L. et al. (2022). Efficient few-shot learning without prompts. *arXiv:2209.11055*.

Turing, A.M. (1950). Computing machinery and intelligence. *Mind*, 59(236):433-460.

Vaswani, A. et al. (2017). Attention is all you need. *Proceedings of NeurIPS*.

Wang, J. et al. (2024). MambaByte: Token-free selective state space model. *arXiv:2401.13660*.

Wiegreffe, S. and Pinter, Y. (2019). Attention is not not explanation. *Proceedings of EMNLP*.

Williams, A. et al. (2018). A broad-coverage challenge corpus for sentence understanding through inference. *Proceedings of NAACL*.

Winograd, T. (1972). Understanding natural language. *Cognitive Psychology*, 3(1):1-191.

Xiao, L. et al. (2023). Description-enhanced label embedding contrastive learning for text classification. *IEEE TNNLS*.

Xiao, Y. et al. (2025). Densing law of LLMs. *Nature Machine Intelligence*.

Xue, L. et al. (2022). ByT5: Towards a token-free future with pre-trained byte-to-byte models. *Transactions of the ACL*.

Yu, J. et al. (2024). Unleashing the power of multi-task learning: A comprehensive survey. *arXiv:2404.18961*.

Zhang, W. et al. (2024). Label supervised contrastive learning for imbalanced text classification. *Proceedings of W-NUT at EACL*.

(2025). The Strawberry Problem: Emergence of character-level understanding in language models. *Proceedings of EMNLP*.

(2025). Tokens with Meaning: A hybrid tokenization approach for NLP. *arXiv:2508.14292*.

(2025). Hierarchical autoregressive transformers: Combining byte- and word-level processing. *Proceedings of ICLR*.

(2025). Interpretable text embeddings and text similarity explanation: A survey. *Proceedings of EMNLP*.

(2025). Hierarchical contrastive learning for multi-label text classification. *Scientific Reports*.

(2023). Anchoring fine-tuning of sentence transformer with semantic label information for efficient few-shot classification. *Proceedings of EMNLP*.

---

## Appendix

### A. Complete Feature Specification and Unicode Implementation

*[Full table of all character features with mapping to Unicode categories, blocks, and properties. Typographic features derived from standard typography references. Phonological features from IPA mappings. Implementation as deterministic lookup functions.]*

### B. Per-Task Token Sequence Construction

*[Full examples showing the complete CASPr token sequence for: sentiment classification, NER, POS tagging, textual entailment, language detection, invalid text detection via null task, dictionary matching, morphological generation, template-based input, source code with AST features.]*

### C. Target Token Initialization Mathematics

*[Detailed formulation of geometric placement, warm-starting, and combined strategies. Analysis of sensitivity to initialization weights. Precedence constraint encoding.]*

### D. Gated Fusion Implementation Details

*[PyTorch-style pseudocode for the complete CASPr-Fuse block including same-key pooling, cross-attention with role/polarity biases, gated fusion, and feature dropout.]*

### E. Three-Type Distance Loss Formulation

*[Mathematical details of the ranking hinge for I→T, contrastive loss for I→I, relational constraint loss for T→T, and precedence loss as its generalization. Margin selection. Formal statement of the zero-gradient-at-correct-ranking property. Separately, the reciprocal-distance reporting distribution, its ε guard, and its scale-invariance proof.]*

### F. Template Examples

*[Complete template examples for: sentiment rules, morphological patterns, anonymized/redacted inputs, cross-lingual structural patterns, number comparison rules.]*

### G. Cross-Attention Projection Implementation

*[Detailed specification of the Combine function, cross-attention mechanism for task queries, inter-task attention with task dropout, and the full prediction pipeline for each task type.]*
