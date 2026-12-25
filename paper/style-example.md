> **Only an example of tone and style.** This is the introduction of draft v4, and its content is outdated. Never take a claim, a design choice, or a citation from it. The whole draft is in the Git history, before 25 December 2026, 21:45.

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
