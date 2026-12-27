# CASPr reading notes

What the cited papers say, and what it means for CASPr. Last updated 27 December 2026. Full citations and links are in `literature/references.md`.

**How to use this file.** Look here before searching again. Part 1 holds the findings that affect our design. Part 2 holds the papers read in full. Part 3 holds the one source that could not be opened. Numbers were taken from the papers by a reading tool, so check a number against the paper before it goes into the thesis. Points marked "Idea" are suggestions, not decisions.

## 1. What matters for CASPr

1. **Features matter most when there is no data.** UDapter's ablation is the clearest evidence we have. With training data, declared features and learned embeddings score the same (87.3 vs 87.1). Without it, 36.5 vs 9.0. This fits RQ1 and RQ3, and suggests the gap closes as data grows. Caveat: a shared model without language embeddings reaches 35.3.
2. **They help by relating new to known.** In MAD-G, declared features stop helping when no related language was in training. In CASPr, a new token whose features are all unfamiliar should not be expected to work. (C)
3. **Not every feature helps.** Chen et al. got nothing extra from 15 relations over 5, and got worse on synonyms. Sennrich and Haddow found that overlapping features don't add up. Test features separately. (A)
4. **Where knowledge enters matters.** In Chen et al., most of the gain came from one of three places. If A shows no gain, the entry point may be the cause, not the features.
5. **Uniform sampling hurts in two independent studies.** Weller et al.: 63.2 uniform, 73.3 by size. T5: 76.1 equal, 81.9 by softened size. We mix adaptively and keep uniform as a baseline. (B)
6. **Sharing can be cheap.** UniST loses less than one point per task when trained jointly. (B)
7. **Tuning only label vectors costs about five to six points** against full tuning. Keeping them near their starting point helps. Idea: keep tuned tokens near the position their features give them. (C)
8. **Replacing entities by realistic names is not free.** F1 drops from 89.5 to 61.5 on real text. In Sadani and Kumar: 96.0 on original text, 65.6 with generated names, 0.0 with markers. (E)
9. **Role embeddings and separators work best together** in Wu et al. (2025b). Add that combination to A.
10. **A token as its own vector plus its features** is supported by LightFM: adding an identity vector to the features helped slightly for known items (0.763 vs 0.744) and did no harm for new ones.

11. **Features may work as a name tag.** Scholivet et al. could read the language off its features in 95% of cases, and features beat a plain label by less than one point. Without a shuffled-features control, A can be explained away.
12. **Little data and small models may make sharing harder.** Standley et al. (vision) found smaller gains from joint training in both cases. Kaplan et al. (2020) also report that larger language models are more sample-efficient. Our answer has to be that declared knowledge changes this, and B has to show it.
13. **Negation turns word relations around.** Balaur improved on plain hypernymy and failed on the negated kind. Report both in NLI.
14. **Gains for the new can cost the old.** LinguAlchemy lost 6 to 13 points on seen languages. Always re-test. (C)
15. **Variety is what replacements lack.** Both papers on training with replaced personal data point to it. Word lists with features should supply it. (E)
16. **Roles added at the input can fade** in deeper layers, according to ASIDE. Check whether they survive.
17. **Saying what the task is matters, phrasing it in many ways doesn't help.** Mueller et al.: 51.0 without a description, 75.6 with one fixed form, 73.7 with several.
18. **Small character models can beat small subword models.** ByT5 beat mT5 at its two smallest sizes, and lost at the larger ones.
19. **Tiered targets may cost accuracy.** Bertinetto et al.: milder mistakes, but more of them. Measure both. (S3)
20. **Rehearsal is a cheap defense against forgetting,** but was not enough for a model without pretraining. (C)
21. **Script and word order are features worth declaring,** next to language family (Liu et al., Pires et al.).
22. **Marking where words start helps characters** (Gigant et al.).
23. **NLI from other tasks:** in AdapterFusion, small NLI sets such as RTE and CB gained most from other tasks. SICK only drew level with full tuning. (B)
24. **Placing a label by its attributes is not new.** Prototypical networks and Lampert et al. did it for images. New in CASPr is that text, task and label share the same features.
25. **Unit length makes Euclidean and cosine distance equivalent for ranking,** and Snell et al. found cosine much worse. Revisit the normalization.
26. **Easy tasks first can be the worst order** (decaNLP). Don't assume word pairs should come before NLI.
27. **Few languages for a small model.** XLM-R lost performance beyond about 15 languages, with models far larger than ours.
28. **NLI in one language can damage the others** (LASER: 69.9 to 61.9). Check this if we only have English NLI.
29. **Characters need enough training.** BLT loses to subwords on small training budgets, Charformer trails in zero-shot transfer, ByT5 wins at small sizes. Mixed evidence, so S2 deserves a small run after all (idea).
30. **Instructions need scale.** FLAN hurt unseen tasks at 8B and below. Good reason for declared tasks in a small model. But a bare task name did worse than an instruction, so queries need real features. (D5)
31. **Features can be predicted, not only given** (Caruana). Same tokens, extra signal.
32. **Placeholders must be mixed with real words in training,** or the model meets them only on one side (BERT's `[MASK]`). (E)
33. **WordNet is English and doesn't pick word senses.** We need multilingual sources and a rule for ambiguity. (A)
34. **Little data is not little compute.** BabyLM winners made up for it with hundreds of passes. Report both.

## 2. Papers read in full

### Chen et al. (2018), KIM: knowledge in NLI
- **What:** five WordNet relations per word pair, added to an existing NLI model (ESIM): synonym, antonym, hypernym, hyponym, co-hyponym. Hypernymy is graded: 1 minus distance divided by 8.
- **Numbers:** SNLI 88.0 to 88.6 with all data. With 0.8% of the data, 62.4 to 72.6. Lexical test set 65.6 to 83.5. MultiNLI 76.8 to 77.2 (matched) and 75.8 to 76.4 (mismatched).
- **Where the gain comes from at 0.8%:** local inference alone 70.3, attention alone 66.6, composition alone 63.4, all three 72.6.
- **Also:** the best weight on knowledge in the attention fell from 20 (0.8% of data) to 0.2 (all data).
- **Limits:** synonyms got worse (99.7 to 92.1). Fifteen relations and learned relation embeddings gave no gain. Uses pretrained word vectors (GloVe 840B). Only word-level knowledge. The baseline is 88.0 in one table and 87.9 in another.
- **For CASPr:** the precedent for A. What we would add: one general mechanism, more languages, no pretrained vectors. Graded hypernymy corresponds to our feature weight.

### Üstün et al. (2020), UDapter: declared language features
- **What:** 289 features per language from URIEL (103 syntax, 28 phonology, 158 sound inventory), turned into a 32-dimensional embedding that generates adapters and the parser layer.
- **Numbers:** 13 training languages: 87.3, against 86.0 for separate models and 83.0 for a shared one, better on all 13. 30 languages without data: 36.5 against 35.3 for the shared model.
- **Ablation:** with data, features 87.3 vs learned embeddings 87.1. Without data, features 36.5, embedding of a related language 20.4, average of learned embeddings 9.0.
- **Limits:** the gain over the plain shared model without data is only 1.2 points, and mixed per language. The paper gives 35.3 for the shared model in its tables and 36.3 in its text. Missing feature values were filled by prediction. 550M parameters.
- **For CASPr:** the strongest support for declared features in zero-shot, and a template for our baselines. Don't quote 36.5 vs 9.0 without mentioning that the plain shared model reaches 35.3. It shows that learned embeddings fail on new languages, more than that features beat everything.

### Ansell et al. (2021), MAD-G
- **What:** the same 289 URIEL features generate adapters for mBERT, trained on 95 languages.
- **Numbers (POS):** languages in its own training but not in mBERT's: 65.9, against 40.8 for a plain adapter. MAD-X, with a separate adapter per language, reaches 68.8. Languages mBERT already knows: no gain (76.7 vs 78.4).
- **Fully unseen languages:** mixed. POS 44.4 vs 45.5 for a plain adapter, NER 60.7 vs 52.3. With a relative in its training 40.6 vs 37.9, without one 34.0 vs 33.4.
- **Limits:** no test of which features matter. The authors say the benefit depends on related languages in training.
- **For CASPr:** the expected limit in C. Hold out one language with a relative in training and one without. Don't say that it works for unseen languages in general.

### Üstün et al. (2022), Hyper-X
- **What:** one network generates adapters from a task, a language and a layer embedding. All are learned freely, no typology (confirmed in the paper and in the released code).
- **Numbers:** unseen task-language pairs: NER 62.3, equal to MAD-X, against 52.8 for mBERT. POS 67.9 vs 69.0 for MAD-X.
- **Limits:** two tasks only. Entirely new tasks not tested. Without balanced sampling, one large task dominated training.
- **For CASPr:** closest to "task and language are both tokens". The difference is declared features, and tasks the model has never seen.

### Huang et al. (2022), UniST
- **What:** one RoBERTa encoder for texts and labels, a task description in words appended to the text, cosine similarity, margin ranking loss with one negative (margin 0.1), nearest label wins.
- **Numbers:** joint training costs 0.8, 0.1 and 0.1 points on its three tasks. Better than earlier work on rare and unseen types.
- **Limits:** labels are text only, no attributes. Only typing tasks. One task needs a separate model to find candidates.
- **For CASPr:** covers the task and the answer, not the input. We share the joint space, the ranking loss and nearest-label prediction. We differ in declared features instead of words, tokens instead of a prompt, no pretraining, and more kinds of tasks. Not named as "closest" in the text, but credited in 2.5 and in the table.

### Müller et al. (2022), label tuning
- **What:** one encoder embeds texts and labels, then only the label vectors are tuned, with a penalty for moving away from the start. The start comes from a sentence describing the label.
- **Numbers (average F1, 11 English datasets):** 0 examples 52.0. With 8, 64 and 512 examples: label tuning 57.8, 64.6, 69.3; full tuning 63.9, 69.9, 74.8.
- **Also:** learning from a tuned model's predictions closes most of the gap with 8 examples (63.3). Storage is about 7.5 kB for a task with 10 labels.
- **Limits:** no comparison with averaging the examples. English, German, Spanish.
- **For CASPr:** precedent for step 3 of C. The paper does not compare with the mean of the examples, so our step 2 vs step 3 adds something.

### Zaratiana et al. (2025), GLiNER2
- **What:** labels and fields written as text in the prompt, marked with learned special tokens. 205M parameters.
- **Data:** 254,334 examples, 135,698 real and labelled by GPT-4o, 118,636 synthetic.
- **Numbers:** classification 0.72 on average, GPT-4o 0.84, DeBERTa-v3 0.69. Entity F1 0.590, GPT-4o 0.599. About 130 to 208 ms on CPU, from 5 to 50 labels.
- **Limits:** structured extraction was not evaluated. Languages not stated. Two claims in the text contradict its own tables.
- **For CASPr:** the practical benchmark for "small, general, local". Its labels cost input length, ours do not.

### Pappas and Henderson (2019), GILE
- **What:** labels as the average of the word vectors in their description, projected into a joint space with the document.
- **Numbers:** unseen labels 12.95 average precision vs 10.55 for the best earlier model, but still 91.9% top-prediction errors. With 0.1 to 0.5% of the data: en-ar 46.1 vs 36.6, en-de 42.9 vs 39.4, but en-es 39.0 vs 41.5.
- **For CASPr:** label meaning helps most with little data, but not in every language. Zero-shot over large label sets stays hard, so keep ours small.

### Augenstein et al. (2018), disparate label spaces
- **What:** all labels of eight pair-classification tasks in one matrix, scored by dot product, plus transfer between label embeddings.
- **Numbers:** some large gains over separate models (Topic-2 63.9 to 80.5), one loss (laptop reviews 76.7 to 74.9). The label embeddings on their own are a mixed gain over ordinary multi-task training.
- **Also:** labels with the same sentiment end up together across tasks. NLI labels stay apart, which the authors link to poor transfer.
- **For CASPr:** precedent for S1. A warning for B: NLI may not benefit from unrelated tasks.

### Weller et al. (2022), all tasks or pairs
- **What:** DistilRoBERTa on nine GLUE tasks, five seeds.
- **Numbers:** all tasks together 73.3, pairs on average 77.3, best pair 80.7. All together by sampling: uniform 63.2, dynamic 67.2, by size 73.3.
- **Heuristic:** train together when the target task is the smaller one, otherwise one after the other.
- **Limits:** no comparison with training on a single task. One exception (RTE), where all together beats the average pair.
- **For CASPr:** test the sampling in B. Our plan (small NLI, many word pairs) fits the "target is smaller" case.

### Winata et al. (2023), adding languages one by one
- **What:** XLM-R on MASSIVE (51 languages) and WikiAnn (40).
- **Numbers:** 4 to 17 F1 below training on everything at once. Forgetting is far worse for entities (-16.9) than for intents (-3.2). Lowering the learning rate per language cuts it to -4.2 on entities.
- **Also:** ordering languages by family did not help.
- **For CASPr:** a ready protocol and dataset for "without hurting existing tasks" in C, on MASSIVE.

### Sennrich and Haddow (2016), linguistic input features
- **What:** lemma, POS, morphology, dependency label and subword position, each with its own small embedding, joined by concatenation. Total size kept constant.
- **Numbers:** +1.5 (de-en), +0.6 (en-de), +1.0 (en-ro) BLEU. With extra synthetic data the en-de gain disappears.
- **Limits:** features come from taggers and parsers, which make errors on noisy text. Only source-side features.
- **For CASPr:** keep the total size constant when comparing features on and off. Concatenation is an alternative to our weighted sum (fusion is open).

### Kula (2015), LightFM
- **What:** users and items as the sum of their feature vectors, dot product plus biases.
- **Numbers (AUC, MovieLens):** new items 0.716, against 0.500 for a model without features. Known items: features plus identity 0.763, features only 0.744, no features 0.762.
- **Limits:** early stopping used the test set. Two datasets.
- **For CASPr:** features cost nothing when data is plentiful and decide everything when it is absent.

### Wu et al. (2025b), Instructional Segment Embedding
- **What:** a learned vector per role (system, user, data, output) added to every token.
- **Numbers:** robustness 50.8 to 66.4 on average on one benchmark, with instruction following unchanged (72.8 vs 72.1).
- **Why not delimiters:** only a few tokens carry the information, and it fades in long input.
- **Limits:** on its own it did not improve the clean benchmark, and the authors advise combining it with delimiters. Hardly any protection against adaptive attacks.
- **For CASPr:** supports the role as a feature on every token. Same mechanism as BERT's sentence A/B embedding, so say that ours is open and combinable, not that it is new.

### Berg et al. (2019), training on replaced personal data
- **What:** Swedish clinical text with personal data replaced by realistic values, by rule.
- **Numbers (F1 on real text):** CRF 61.5 when trained on replacements, 89.5 on real text. LSTM 57.7 vs 77.7. First names 83.0, places 55.6, care units 24.0 (CRF).
- **Why:** 20% unique values in the replaced corpus, 78% in the real one.
- **For CASPr:** the strong baseline for E. Lack of variety is the problem, which is what word lists with features could address.

### Wu et al. (2025), Semantic Hub
- **What:** similar inputs from different languages, code, images and audio have similar inner representations.
- **Evidence:** steering with English words works about as well as with words from the target language.
- **Limits:** the space is anchored in the dominant language, English for Llama, Chinese for Baichuan-2. Effects differ between models. The parallel with the brain is an analogy to general semantic memory, not to bilinguals.
- **For CASPr:** supports 1.2, with that nuance. Wang et al. (2025) call the space language-independent, but for LLaMA2 it reads as English there too.

### Petrov et al. (2023), unequal tokenization
- **Numbers:** Shan needs 15 times the tokens of English with the GPT-4 tokenizer. French 1.6, German 1.6 times. At character level, Shan needs 4.6 times as many as Yue Chinese. At byte level Burmese and Tibetan need more than 4 times as many as Chinese.
- **Limits:** the conclusion says 13 times, the abstract 15.
- **For CASPr:** the extreme cases are far from our languages. For Dutch, French and German the argument is weaker.

### Northcutt et al. (2021), label errors
- **Numbers:** at least 3.3% on average over ten test sets. Text: Amazon reviews 3.9, IMDB 2.9, 20news 1.1.
- **For CASPr:** supports "data must be curated". Also: smaller models can be the better choice when labels are noisy.

### Kroll et al. (2010), bilingual memory
- **What:** defends the shared conceptual system, revises other parts of the 1994 model.
- **For CASPr:** motivation only. Say "assume".

### Mircea and Cheung (2023), Balaur
- **What:** BERT-Large-sized model trained from scratch, with an extra contrastive loss that pulls words towards their WordNet relatives (hypernym, hyponym, synonym, antonym).
- **Numbers (after fine-tuning on SNLI only):** SNLI 85.4 to 86.5. Hypernymy without negation 65.5 to 76.9. With negation 0.5 to 0.1. Hypernym prediction itself improves only a little.
- **Limits:** adding the relations to an already pretrained model caused forgetting. Single-token words only. Large variance between seeds on the negated set.
- **For CASPr:** support for giving relations from the start, in a model trained from scratch. A clear warning about negation in NLI.

### Peters et al. (2019), KnowBert
- **What:** WordNet and Wikipedia entities linked to words and attended to inside BERT.
- **Numbers:** word sense disambiguation 73.1 to 74.9 with WordNet, above BERT-large (73.9). Other tasks were only reported for WordNet and Wikipedia together, with one about equal to BERT-large.
- **Limits:** 265M extra frozen parameters. Entering lower in the network worked worse, so the place matters.
- **For CASPr:** same lesson as Chen et al. on where knowledge enters.

### Rijhwani et al. (2020), soft gazetteers
- **What:** how likely a word span is a person, place or organization, taken from English Wikipedia, as input features.
- **Numbers (F1):** Kinyarwanda 67.2 to 69.9, Oromo 71.1 to 71.8, Sinhala 49.7 to 61.0, Tigrinya 75.4 to 77.0. Finding unseen names: recall 36.0 to 43.1.
- **Limits:** the average hides one large gain. A perfect list would give over 93, so coverage is the bottleneck.
- **For CASPr:** knowledge from one language used in another through features. Soft values, not yes/no, fit our weights. In E, the quality of the word lists will decide the result.

### Scholivet et al. (2019), typology for parsing
- **What:** WALS word-order features against a plain language label, in one parser for 37 languages.
- **Numbers (LAS):** no language information 63.6, label 66.9, 22 features 67.6, one parser per language 69.3. Six features alone 66.4, below the label. Without training data: inconclusive over three languages.
- **Limits:** the language can be read off the features in 95% of cases, so part of the gain is identification. No shuffled-feature control.
- **For CASPr:** run that control ourselves. It is the most likely objection to experiment A.

### Adilazuarda et al. (2024), LinguAlchemy
- **What:** an extra loss that makes the text encoding predict the language's URIEL features.
- **Numbers (MASSIVE intents):** unseen languages: mBERT 0.45 to 0.64, XLM-R 0.79 to 0.80. Seen languages: mBERT 79.7 to 66.8, XLM-R 86.8 to 80.9.
- **Limits:** a real cost for seen languages. Syntax and geography score almost the same. Its tables contradict each other in one place.
- **For CASPr:** fails our "without hurting existing tasks". A direct comparison is possible on the same dataset.

### Zverev et al. (2026), ASIDE
- **What:** data tokens get their embedding rotated by 90 degrees, instructions stay as they are. No extra parameters.
- **Numbers:** separation score up by 12 to 44 points over delimiters alone. Attack success on one benchmark 14.7% to 4.9%. Usefulness roughly unchanged. It did not find a consistent gain for segment embeddings.
- **Why:** an added role vector is partly undone within the first layers, the rotation lasts longer.
- **Limits:** two roles only.
- **For CASPr:** our roles are added at the input, so they may fade in the same way. Idea: measure in A whether the role can still be read from the last layer. If not, add it again there.

### Jaegle et al. (2022), Perceiver IO
- **What:** encode once, then query with cross-attention.
- **Numbers (GLUE average):** one learned query per task 81.8, a shared token 81.5, separate training 81.0. Raw bytes 81.0 against subwords 81.2 at about the same compute.
- **Also:** the queries do not see each other. This follows from the described design, the paper does not say it outright.
- **What goes into a query:** depends on the task. A learned vector per task for GLUE, only positions for audio and video, positions with the input at that point for optical flow, only the input's own features for StarCraft. They say that adding the input helps for optical flow, without a test in numbers.
- **For CASPr:** supports one query per task, and characters without a penalty. Attention between queries is a real difference. All three of our query options have a counterpart here.

### Mueller et al. (2022), conflict in text-to-text models
- **Numbers:** GLUE 78.1 separately, 76.2 together with separate heads. Text-to-text 77.6 and 75.6. On decaNLP, together wins by 4 to 6 points for both.
- **Also:** several phrasings per task lowered the average (75.6 to 73.7). No task description at all was far worse (51.0). Sharing label words between tasks gave no benefit.
- **Limits:** T5-Small, nine tasks.
- **For CASPr:** saying what the task is matters a lot, and one fixed form beats many phrasings. That fits "features vs prompts". But sharing label words did not help by itself, a point against S1.

### Standley et al. (2020), which tasks together
- **What:** all combinations of five vision tasks, at a fixed compute budget.
- **Numbers:** average effect of joint training +13.5% with all data, +2.6% with 200,000 examples. Which tasks combine well in a small network says nothing about a large one (correlation 0.08).
- **Also:** transfer between tasks does not predict success together. Depth and surface normals, both about 3D, combined poorly.
- **For CASPr:** goes against the hope that sharing helps most with little data and a small model. Vision only, but it needs an answer in B.

### Padmakumar et al. (2022), more or related tasks
- **What:** XLM-R trained first on groups of 29 tasks, grouped by output form (tagging, classification, question answering), then on 12 new ones.
- **Numbers:** no preparation 68.3, all groups 76.5. Matching group about equal to all. Mismatch hurts: classification first lowers tagging from 80.1 to 72.4.
- **Limits:** "related" means the same output form, not the same topic.
- **For CASPr:** B should include tagging next to classification, since that is where harm shows.

### Rios and Kavuluru (2018), structured label spaces
- **What:** labels as the average of their description, passed through the label hierarchy.
- **Numbers (recall at 10, unseen labels):** description only 0.221 and 0.442, with hierarchy 0.362 and 0.495. Frequent labels lose about one point.
- **Limits:** thousands of labels, few unseen ones. Some figures in the abstract don't match the tables.
- **For CASPr:** the best evidence that relations between labels help unseen labels, beyond their descriptions.

### Wang et al. (2018a), LEAM
- **What:** labels as vectors among the words, started from the label's words where it has them, used to weigh the words of the text.
- **Numbers:** best on the two largest of five datasets, second or third on the others. About 65,000 parameters.
- **Also:** an extra loss makes each label vector classify as its own label.
- **Limits:** no unseen labels.
- **For CASPr:** cite for the shared space, not for zero-shot. Its extra loss is a simple version of our target-to-target loss.

### Tunstall et al. (2022), SetFit
- **What:** fine-tune a sentence encoder on pairs from the same or another class, then train a simple classifier.
- **Numbers (average):** 8 examples per class 62.3, against 43.0 for fine-tuning RoBERTa-large. 64 examples 75.3 against 69.7. The 15M version trains in seconds.
- **Limits:** ignores label names, no zero-shot.
- **For CASPr:** the natural pretrained baseline for C from 8 examples upwards. It cannot take part at zero.

### Sadani and Kumar (2026), replacing personal data
- **What:** mainly a paper on generating replacements with a small model. The tagging experiment is a side result.
- **Numbers (F1 on original text):** trained on original 0.960, on type markers 0.000, on generated names 0.656. On a smaller set 0.908, 0.000, 0.506, and 0.346 when a small language model wrote the names.
- **Why:** variety. The small model produced 10 different person names, the name generator 31.
- **Limits:** spaCy model, synthetic English documents. Type markers only, no generic marker.
- **For CASPr:** the exact target for E4: anything above 0.000 shows the features carry meaning, 0.656 is the bar to beat.

### Saha et al. (2026), Redakto
- **What:** classifiers trained on original text, tested on redacted text.
- **Numbers (macro F1, court cases, XLM-R):** original 0.86, type marker 0.86, random 0.85, generic 0.84. For BERT the generic marker was the best of the three.
- **Limits:** two English tasks, one only shown in a figure. No training on redacted text, no realistic replacements.
- **For CASPr:** redaction barely matters when the model learned from real text. Our question starts where the training text is redacted too.

### Aggarwal et al. (2025), facts across languages
- **What:** 805 questions about 13 countries, each in 13 languages, 14 open models.
- **Numbers (error):** for well-resourced languages 3.8% when the language belongs to the country, 29.8% when it does not. Llama-3-70B: 2.4% and 9.9%. Llama-3.2-1B: 34.7% and 66.0%.
- **Limits:** country facts only. No Dutch or German. The abstract says 10,000 facts, which counts the language versions.
- **For CASPr:** transfer improves with size, which small models can't rely on.

### Wang et al. (2025), Lost in Multilinguality
- **What:** LLaMA2-7B and BLOOM-560M on 2,619 facts in 17 languages, Dutch included.
- **Numbers:** skipping the last layers with a linear map raises accuracy from 71.5 to 76.1 and from 43.2 to 51.7.
- **Limits:** gives no share of errors caused by the last layers, only curves and examples. For LLaMA2 the "language-independent" space reads as English.
- **For CASPr:** motivation only. Say "cases", not "many errors".

### Lasik et al. (2026), knowledge conductivity
- **What:** teach invented facts about people in English, test in another language. Half of the facts are also shown in the target language.
- **Numbers:** best is Llama 8B on French, 46.8. Italian 46.1, Polish 27.9, Chinese 26.6, Japanese 14.9.
- **Limits:** up to 8B parameters, three kinds of facts.
- **For CASPr:** relatives of the source language do better, same pattern as MAD-G.

### Liu et al. (2025), facts during pretraining
- **What:** OLMo-7B followed over 400,000 steps, 1,197 facts in 12 languages.
- **Numbers:** correlation between how often a fact occurs and recall: 0.93.
- **Also:** transfer mostly concerns names and small answer sets. A shared script helps more than a shared family.
- **For CASPr:** script is a feature worth declaring next to language family.

### Pires et al. (2019), multilingual BERT
- **Numbers (entity F1, no target data):** English to Dutch 77.4, English to German 69.7, German to Dutch 76.3. With target data 82 to 91.
- **Also:** transfer works without shared words, best with shared word order. It fails on transliterated text and on systematic differences in word order.
- **For CASPr:** reference scores for Dutch and German. Word order is another feature to declare.

### Xue et al. (2022), ByT5
- **Numbers:** GLUE at the smallest size 80.5 against 75.6 for mT5, next size 85.3 against 83.0. From Large upwards mT5 wins. XNLI without target data, smallest size: 69.1 against 67.5.
- **Also:** far more robust to noise. Sequences about 4 times longer. Inference is 1.5 to 2.6 times slower on single words, 3.7 to 6.4 on summaries, up to 9.5 on sentence pairs, training about 1.3 times. An encoder three times deeper than the decoder worked best.
- **For CASPr:** the best support for characters in a small model, and a heavy encoder with a light query step.

### Gigant et al. (2026), what subwords contribute
- **What:** simulates each benefit of subwords in a byte model of 1.7B parameters, English.
- **Finds:** processing more text per step helps most. Marking where subwords start helps, even when the marks are later removed. Marking the end helps too, but leaks what comes next. Bigger vocabulary, distances and per-subword loss matter little.
- **Limits:** results in figures only, first half of training.
- **For CASPr:** marking word starts as a character feature is cheap and supported.

### Hwang et al. (2025), H-Net
- **Numbers (bits per byte, lower is better):** 1.3B scale 0.715 against 0.730 for a subword model. Better by a wider margin on Chinese, and under noise.
- **Also:** learned chunks mostly follow spaces and words.
- **Limits:** training up to twice as slow.
- **For CASPr:** a learned segmentation ends up near words, which supports giving words explicitly.

### Kudo (2018) and Provilkov et al. (2020), several segmentations
- **Numbers:** Kudo: +1 to +3.7 BLEU on small sets, about +0.5 to +1.4 on large ones, up to +10 on patents outside the domain. Provilkov: +0.5 to +2.4 over BPE, and +1.6 to +2.3 with misspelled input.
- **Limits:** translation only. On very large data, using it on both sides hurts.
- **For CASPr:** one fixed segmentation costs most with little data. Characters avoid the problem.

### Scialom et al. (2022), continual learning
- **What:** eight generation tasks added one by one to T0 (3B and 11B).
- **Numbers:** repeating 1% of old data keeps 98 to 99.8% of the best possible result. Without any, the model forgets. The same model without pretraining degrades even with repetition.
- **For CASPr:** test rehearsal in C, and don't expect 1% to be enough.

### Pfeiffer et al. (2021), AdapterFusion
- **Numbers (16 tasks):** full tuning 75.5, one module per task 76.1, combined 77.3. Small NLI sets gain most: RTE 65.4 to 76.8, CB 82.5 to 92.1. Large ones nothing.
- **SICK:** 87.3, better than one module alone (86.2), but equal to full tuning (87.3).
- **Also:** MultiNLI and Quora question pairs are the most useful sources for small tasks. Forgetting is avoided by design, not measured.
- **For CASPr:** knowledge from other tasks helps small NLI data. Supports the main test in B.

### Zhu et al. (2023), intents and slots together
- **What:** both tasks decoded against the same set of label embeddings.
- **Numbers:** mostly less than one point better than without.
- **Limits:** the link between intents and slots is cited from others, not shown. Closed label sets.
- **For CASPr:** don't expect more than small gains in S5.

### Sclar et al. (2024) and Su et al. (2025), formatting
- **Sclar:** formatting only, wording unchanged. Median difference 7.5 points, 76 at most (LLaMA-2-13B). Persists with larger models and more examples. Separators are among the most influential choices.
- **Su:** 30 separators between examples. Range on MMLU 18.3 (Llama), 23.5 (Qwen), 29.4 (Gemma) and 45.6 points (GPT-4o). Training with random separators did not fix it.
- **For CASPr:** solid support for 1.4. Quote ranges in points, not "23%".

### Lee et al. (2025), CheckEval
- **Numbers:** agreement between 12 judges from 0.09 to 0.48. Agreement with people rises most for small models: Llama-8B 0.24 to 0.41, Mistral-Small 0.18 to 0.45, Mistral-Large only 0.52 to 0.55.
- **Limits:** people write the first questions. The 0.45 in the abstract can't be traced to its tables.
- **For CASPr:** small yes/no questions are where small models become useful. A good practical argument.

### Bellibatlu et al. (2026), JudgeSense
- **Numbers:** agreement lost through rewording: coherence 0.18, factuality 0.06, the other two too small to be sure.
- **Limits:** nobody checked that the rewordings mean the same. Size tested in one family only. An earlier version was withdrawn after review.
- **For CASPr:** weak source. No longer cited, replaced by Gu et al. and Sclar et al.

### Bertinetto et al. (2020), better mistakes
- **What:** image classification with a class hierarchy in the loss.
- **Numbers:** mistakes become less severe (6.97 to 6.58), but there are more of them (31.6% to 37.2% error). A random hierarchy made severity clearly worse, though sometimes with fewer errors.
- **For CASPr:** tiered targets may cost accuracy. Report both, with a random hierarchy as control. Relevant for S3 and the objective.

### Keita et al. (2025), NSL-MT
- **What:** sentences with deliberate grammar errors as negative examples, translation into Zarma, Bambara and Fulfulde.
- **Numbers (BLEU, 15,000 pairs):** NLLB, which has seen many African languages, 38 to 43 on Zarma and about +2 on the others. AfriMT5 19 to 37, 28 to 45, 25 to 43.
- **Limits:** training takes about four times longer. "Five times less data" holds for one language and one model.
- **For CASPr:** knowledge helps most where the model lacks it.

### Xu et al. (2026), controlling language models
- **Numbers (0 to 4):** prompting 3.1, best activation method 2.6. For broad behavior about equal, for specific behavior 3.0 against 1.7 or less.
- **Limits:** scored by an LLM. No fine-tuning compared.
- **For CASPr:** steering is hardest when specific, which is what declared features are meant for. Fair comparison in D: prompting.

### Snell et al. (2017), prototypical networks
- **What:** class position is the average of its examples, nearest class wins. Without examples, the position is computed from the class's attributes.
- **Numbers:** images, five examples 68.2, one example 49.4. Euclidean 68.2 against cosine 51.5 with five examples. Unseen birds from 312 attributes: 54.6% over 50 classes, best earlier method 50.9%.
- **Also:** training with more classes at once than at test time helps. Vision only.
- **For CASPr:** direct precedent for placing a label by its features. Our addition is that the features are shared with text and task. The distance result is a reason to revisit unit length.

### McCann et al. (2018), decaNLP
- **What:** ten tasks as question, context, answer. One model, trained from scratch on word vectors, one task per batch in turn.
- **Numbers (alone vs together):** NLI 72.8 vs 69.2, translation 25.5 vs 13.7, SQuAD 75.5 vs 74.3. Better together: relation extraction 15.6 vs 34.7.
- **Order:** easy tasks first 499.6, all together 562.7, SQuAD first 571.7.
- **Also:** 62% on SNLI without training on it. Replacing label words by synonyms barely mattered.
- **For CASPr:** the closest setting to ours, without a pretrained transformer. Generation suffers most from sharing, so keep our generation task small. Don't start with easy tasks by default.

### Conneau et al. (2020), XLM-R
- **Numbers (trained on English only):** XNLI French 84.1, German 82.9. Entities Dutch 80.8, German 71.4.
- **Also:** at a fixed size, going from 7 to 15 languages helps, beyond that all lose: 71.8 to 67.7 at 100. No language label is given, to handle mixed-language text better.
- **For CASPr:** few languages for a small model. A declared language may hurt on mixed text, so allow it to be absent.

### Artetxe and Schwenk (2019), LASER
- **What:** one encoder for 93 languages, trained on 223 million translated sentence pairs, never told the language.
- **Numbers (XNLI, English training only):** English 73.9, French 71.9, German 72.6.
- **Also:** adding English NLI during training raised English to 75.2 and lowered other languages from 69.9 to 61.9.
- **For CASPr:** translation pairs are a strong signal. English-only NLI can damage transfer.

### Pagnoni et al. (2025), BLT
- **Numbers:** 8B: 61.1 on average against 60.0 for Llama 3. Spelling tests 54.1 against 27.5. Better on noisy text and into English from low-resource languages.
- **Limits:** subwords win when little is spent on training. Groups by spaces were weaker than learned groups.
- **For CASPr:** characters need enough training. Watch learning curves, not only final scores. Hashed character sequences as extra input helped clearly (0.850 to 0.826 bits per byte).

### Tay et al. (2022), Charformer
- **Numbers:** GLUE 83.6 against 84.3 for subword T5. XNLI without target data 66.6, plain bytes 57.4, mT5 75.4.
- **Also:** up to 93% faster than plain bytes.
- **For CASPr:** character models have trouble with zero-shot transfer between languages. ByT5 did not show this, so the evidence is mixed. A question for our own runs.

### El Boukkouri et al. (2020), CharacterBERT
- **What:** each word built from its characters by a small network, then a normal transformer over words.
- **Numbers:** small gains on medical tasks. With 40% misspellings about 5 points better than BERT. Size about the same, 105M.
- **Limits:** pretraining takes twice as long. English, medical text.
- **For CASPr:** words built from characters keep the sequence short. An alternative if characters are too slow.

### Rust et al. (2023), PIXEL
- **Numbers:** English GLUE 74.1 against 80.0 for BERT. Far better on scripts BERT doesn't know.
- **For CASPr:** background only.

### Minixhofer et al. (2025), Bolmo
- **Numbers:** character understanding 78.6 against 56.9, math 48.9 against 55.3, for less than 1% of the original training cost.
- **For CASPr:** background only.

### Bölücü and Can (2025), morphemes for small data
- **Numbers (GPT-BERT, 10M words):** world knowledge 50 to 70, entity tracking 25 to 62, BLiMP 68.7 to 69.1. At 100M words BLiMP drops from 79.6 to 70.1. Agreement with human reading times collapses.
- **Limits:** English. One run per setting. One test sits at exactly 100% everywhere, which looks like an error. The conclusion claims more than the table shows.
- **For CASPr:** weak evidence. Keep it to one careful sentence.

### Kirkpatrick et al. (2017), forgetting
- **What:** hold on to weights that mattered for earlier tasks.
- **Finds:** plain training forgets quickly. Mixing old and new data avoids it but needs storage. Similar tasks share weights, and shared labels keep the last layers shared.
- **For CASPr:** cite for the problem. The method is an alternative to rehearsal in C.

### Feng et al. (2024), verifying synthetic data
- **Finds:** selecting generated data with a verifier prevents collapse, even with an imperfect verifier. On news summaries, a stronger model was no better at selecting than chance, and the generator itself did better.
- **Limits:** two tasks and a simplified theory.
- **For CASPr:** a fitting, small verifier can be worth more than a big one. Good support for 1.3.

### Furuhashi et al. (2025), are checklists useful
- **Finds:** checklists help some models when comparing two answers, mostly when used selectively. No significant effect when scoring one answer.
- **For CASPr:** balances Lee et al. Keep both.

### Carlini et al. (2021), extracting training data
- **Numbers:** 604 memorized texts from GPT-2, 46 with names and 32 with contact details. The largest model memorized 18 times more than the smallest.
- **For CASPr:** supports both local training and small models.

### Belcak et al. (2025), small models for agents
- **What:** a position paper by NVIDIA, without experiments. Estimates that 40 to 70% of calls in three agent systems could go to small models.
- **For CASPr:** cite as an opinion others share, not as evidence.

### Gu et al. (2024), judging with LLMs
- **What:** survey. Lists many biases, and says that small wording changes can flip a verdict.
- **Also:** small judges tuned for the job do well on their own tests but generalize poorly.
- **Own test:** Qwen2.5-7B beat GPT-3.5 on most measures. Majority vote over five runs helped, asking for an explanation hurt. No method solved everything. Wording was not tested.
- **For CASPr:** a better source for prompt sensitivity than JudgeSense. The point on small judges is a fair objection to our use case.

### Huang et al. (2025) and Maiya (2025), local models
- **Finds:** both state that rules prohibit sending data out. Neither shows how common that is. Huang et al. name only healthcare and cite Nevo et al. (2024), Maiya lists defense, healthcare, finance and law. Maiya reports no evaluation at all.
- **For CASPr:** fine for a general statement, not as proof.

### Henderson et al. (2014), generic symbols in dialogue
- **What:** features where slot names and values are replaced by `<slot>` and `<value>`, next to the original words.
- **Numbers:** slots never seen in training 0.866, seen ones 0.877.
- **For CASPr:** the generic and the specific side by side, which is what a token with features is. Good precedent for E.

### Brill and Mooney (1997), from rules to data
- **Finds:** rule-based systems were brittle and took much domain work. Learned knowledge is harder to interpret. Combining both is an open problem.
- **For CASPr:** supports 1.2, and frames our work: the combination they called open.

### Wei et al. (2022), FLAN
- **What:** a 137B model tuned on 62 datasets with written instructions, tested on kinds of tasks it had not seen.
- **Numbers:** instructions 55.2, only the task's name 46.6 to 47.0, no template 37.3. NLI without examples: ANLI R2 43.9 against 35.4 for GPT-3.
- **Scale:** helps at about 100B, hurts unseen tasks at 8B and below. T0 later worked at 3B (used in Scialom et al.), so the limit has moved.
- **For CASPr:** the best argument against relying on instructions in a small model. Also a warning: a bare task name was worse than an instruction, so our query needs informative features, not just a name.

### Caruana (1997), multitask learning
- **Finds:** shared learning helps when tasks share noise-free signal, help select inputs, or let one task borrow what another learned more easily. Helped most with little data.
- **Also:** calls the definition of relatedness an open problem, and doubts there will be a theory that predicts which tasks help. Recommends stopping training per task at its own best point. A feature helped more as an extra output (error 0.0631) than as an extra input (0.0647).
- **For CASPr:** contradicts Standley et al. on little data, so B is a real question. Two ideas: predict features as well as feeding them, and track the best point per task.

### Warstadt et al. (2023), BabyLM
- **Numbers (overall score):** best model with 100M words 0.74, Llama 2 0.71, best baseline 0.60. With 10M words 0.66. On GLUE the winner is behind Llama 2 (0.78 vs 0.84).
- **Finds:** architecture, shorter training texts and more passes over the data helped. Curriculum learning, tried by 13 teams, gave no consistent gain.
- **Limits:** winners trained for hundreds to thousands of passes, so little data did not mean little compute.
- **For CASPr:** support for small-data training. Report compute next to data, or this objection comes back.

### Baylor et al. (2023), typological databases
- **Numbers:** WALS and Grambank agree on 69% of values on average. Word order 58% exactly, 98% when loosely matched. Noun-adjective order 80%.
- **Also:** French places the adjective after the noun in 34 to 72% of cases, depending on the kind of text. Dutch almost never does.
- **Limits:** says typology has had only limited effect on NLP results so far.
- **For CASPr:** use weights instead of yes/no for word order, taken from treebanks.

### Joachims (2002) and Weston and Watkins (1999), margin losses
- **Joachims:** every known preference becomes a constraint, with its own slack. Equal to classifying differences.
- **Weston and Watkins:** the right class must beat every other class by a margin, and the slack is summed over all wrong classes.
- **For CASPr:** our loss is closest to Weston and Watkins, including the sum over wrong classes, but without their margin. Joachims covers the ordered tiers.

### Mrkšić et al. (2015), dialogue across domains
- **What:** generic symbols for slots and values, next to the original words. One shared model first, then tuning per slot.
- **Numbers:** a model that never saw laptop dialogues scores 48.1 on them, one trained on laptops 74.7. Training on all domains and then tuning beats training on one domain in most cases.
- **For CASPr:** same pattern as our C: share first, then adapt. Zero-shot is useful but far from trained.

### Shumailov et al. (2024), model collapse
- **What:** OPT-125m trained again and again on its own output, up to nine rounds.
- **Numbers:** perplexity gets worse by 20 to 28 points. Keeping 10% of the original data leaves only minor damage.
- **Limits:** one small language model, tuned rather than trained from scratch.
- **For CASPr:** say "can degrade". The remedy is keeping real data, checking helps too (Feng et al.).

### Kaplan et al. (2020) and Hoffmann et al. (2022), scaling
- **Kaplan:** loss follows a power law in size, data and compute. Larger models need fewer examples for the same loss, by almost 100 times from smallest to largest. English web text, and a poor fit when data is scarce.
- **Hoffmann:** size and data should grow equally, about 20 tokens per parameter. Chinchilla 70B beats Gopher 280B, MMLU 67.6 vs 60.0.
- **For CASPr:** Kaplan's point on examples is the strongest general objection to small models with little data. The answer has to come from experiment A.

### Keskar et al. (2019), CTRL
- **What:** 1.6B model where a code at the start sets domain, style or task. Codes can be combined.
- **Limits:** shown through examples only, no measurements. Small changes in the prompt still change the result.
- **For CASPr:** the closest ancestor of steering by declared codes. D should give the numbers CTRL doesn't.

### Miller (1995), WordNet
- **What:** 118,000 word forms, 90,000 senses. Hypernyms for nouns only, verbs have their own weaker hierarchy.
- **Limits:** English only. Does not choose the right sense of a word.
- **For CASPr:** needs another source for Dutch, French and German (Open Multilingual Wordnet, not checked), and a rule for words with several senses.

### Devlin et al. (2019), BERT
- **What:** texts separated by `[SEP]`, and every token marked as sentence A or B.
- **Also:** `[MASK]` never appears after pretraining, which the authors handle by masking only 80% of the chosen words. Larger models gain most on small datasets.
- **For CASPr:** A and B are roles without meaning, the exact contrast for 1.4. The same mismatch applies to our placeholders: mix them with real words in training.

### Vaswani et al. (2017), Mikolov et al. (2013), Sennrich et al. (2016)
- **Vaswani:** more parallel, faster to train. Did well on parsing with 40,000 sentences. It makes no claim about larger corpora, that is our reading.
- **Mikolov:** credits "king - man + woman" to earlier work of its own group. Say "popularized".
- **Sennrich:** subwords help mostly with rare words. English-German +0.5 to +0.8 BLEU over a dictionary, more for Russian.

### Pilán et al. (2022), anonymization benchmark
- **What:** 1,268 European court cases. Anonymization covers everything that could identify someone, de-identification only fixed categories.
- **Also:** entity recognition alone gives weak protection. Replacing a term by a less specific one is better than deleting it or inserting `[PERSON]`, but the best replacement is an open problem.
- **Limits:** no test on a downstream task.
- **For CASPr:** a placeholder with features is exactly such a less specific description. A strong link for 2.7. Possible data for E. "Redacted" text in E is de-identified, not anonymous. Use the right word.

### Raffel et al. (2020), T5
- **What:** every task as text in, text out, named by a short prefix. Sizes from 60M to 11B.
- **Numbers (GLUE):** tuning per task after pretraining 83.3. All tasks at once: equal parts 76.1, by size with a cap 81.4, by softened size 81.9. All tasks first and then tuning per task 83.1, and 82.0 for a task left out of the first step.
- **Also:** the exact wording of the prefix had little effect. The authors call for cheaper, smaller models.
- **For CASPr:** second result against equal mixing. Also a hopeful one for C: a task that was left out learned almost as well afterwards.

### Grattafiori et al. (2024), Llama 3
- **What:** 8B, 70B and 405B models. About 15T tokens for the family, 15.6T for the largest. The paper gives no separate count for 8B. About 8% is multilingual.
- **Numbers (multilingual MMLU, seven languages):** 8B 58.6, 70B 78.2, 405B 83.2.
- **Also:** smaller versions were deliberately trained longer than optimal, because that gives better models for the same running cost.
- **For CASPr:** knowledge across languages drops sharply at small sizes, as in Aggarwal et al.

### McCarthy et al. (2020), UniMorph 3.0
- **What:** inflected forms with features, 118 languages, over 200 features in 23 dimensions. Forms: English 123,755, French 453,652, German 1,157,803 from one source.
- **Limits:** Dutch isn't mentioned in the paper. Inflection only, no word formation. An earlier check found about 25% errors in a sample, many since fixed, new rate unknown. One of the sources is licensed for non-commercial use only.
- **For CASPr:** good for French and German features. Dutch needs another source, such as Universal Dependencies. Check quality before use.

### Nivre et al. (2020), Universal Dependencies
- **What:** 17 word classes and 37 relations, 157 treebanks, 90 languages (version 2.5).
- **Numbers (words):** Dutch 306,503, English 620,509, French 1,157,171, German 3,753,947.
- **Also:** units are words, not what is between spaces: French "au" becomes "a le". Consistency between languages is unfinished.
- **For CASPr:** the one resource with all four languages. The difference between written form and word fits our segments and spans, but needs a rule.

### Su et al. (2021), RoFormer (rotary positions)
- **What:** queries and keys are rotated by an angle that grows with the position, so attention only depends on the distance between two tokens. The frequencies are fixed, and nothing is added to the token vector.
- **Numbers:** English to German 27.5 vs 27.3 BLEU. On GLUE mixed against BERT: better on QQP (86.4 vs 71.2), worse on MNLI (80.2 vs 84.6). Chinese long texts 69.8 with length 1024 vs 68.3 with 512.
- **Limits:** one position per token. Spans or intervals are not discussed.
- **For CASPr:** the mechanism we use. Don't cite it for better accuracy, the evidence there is mixed.

### Heo et al. (2024), rotary positions for images
- **What:** two coordinates per token. Either half of the dimensions per axis, or a learned mix of both axes per head (about 0.01% extra parameters).
- **Numbers:** ViT-B on 512 pixel images: 80.5 with added positions, 82.0 with split axes, 82.9 with the mix. On segmentation with ViT-L the mix was slightly behind the split (51.5 vs 51.8).
- **For CASPr:** precedent for two numbers per token. We use start and end where they use width and height. The learned mix is an option for later.

### Zhong et al. (2022), Schema Prompt. The closest work on describing a task
- **What:** every input is a set of keys and values (premise, hypothesis, options), plus the format of the task and the type of output. Keys are learned vectors, shared by all tasks that use them. Built on a pretrained T5, about 250M parameters in the base size (size from general knowledge).
- **Numbers (average of 16 unseen tasks):** no examples 49.15 against 40.86 for natural language prompts. 32 examples 56.96 against 52.11. New combinations of known keys: better on 4 of 6 tasks without examples, 6 of 6 with 32.
- **Limits:** weaker when a key has never been seen. Answers are text.
- **For CASPr:** "input, task and answer in one form" can't be claimed on keys and values alone. What we add: keys and values have features, answers are described in the same way, and it is trained from scratch.

### Pappas et al. (2020), one composition for input and output words
- **What:** a language model in which a word's vector comes from its characters, the average of its WordNet synonyms and hyponyms, and its definition. The same for input and output.
- **Numbers (perplexity, lower is better):** Penn Treebank 69.5 against 79.3 and 86.2. Without relations 70.8, without definitions 71.1, without both 73.2.
- **Limits:** types of relations are not told apart. Very sensitive when knowledge is missing at use: 187.8 without any.
- **For CASPr:** closest on sharing between input and answer. Also a warning: a model trained with features may fail when they are missing (compare 8.13).

### Ponti et al. (2021), factorized tasks and languages
- **Numbers (unseen combinations):** word class 65.0 against 64.0 for a joint model, entities 86.7 against 85.7. 33 languages.
- **Limits:** two tasks. A language without any data has no vector. Features are not used.
- **For CASPr:** the combination of a known task and a known language is a test to include in C.

### Zhang et al. (2017), multi-task label embedding
- Labels of several tasks embedded from their words. New tasks without training: 74.2 to 89.9 on sentiment, depending on how related they are.

### Jean et al. (2019), adaptive mixing by score
- **What:** draw a task more often when it lags behind its own single-task score. Two translation tasks.
- **Numbers (BLEU, test):** adaptive 26.35 and 40.70. Best fixed mix 26.16 and 41.00. No clear gain over a well-chosen fixed mix.
- **Limits:** needs the single-task score in advance. In one failed run the shares swung wildly and a task was forgotten.
- **For CASPr:** adaptive should be compared with a good fixed mix, not only with equal shares. Keep a minimum share.

### Pilault et al. (2021), mixing by uncertainty
- **What:** pick the examples with the highest uncertainty. BERT on GLUE.
- **Numbers:** up to 82.2, 1.7 points above another adaptive method, and faster to 80. One setting, no spread between seeds.

### Swayamdipta et al. (2020), dataset cartography
- **What:** follows, for each example, how sure the model is of the right label during training, and how much that varies.
- **For CASPr:** little variation has two causes: solved, or consistently wrong. So "settled" is not "solved". Many consistently wrong examples turn out to have wrong labels, which fits our use for checking data.
- **Limits:** the last fifth of the page (appendix) was not read.

### Yanaka and Mineshima (2022), JSICK
- See the table of datasets in the experiments doc. Baseline: a large pretrained Japanese model reaches 90.3%. A model that sees only the hypothesis 62.9%.

### Gu et al. (2018), producing a translation all at once
- **Numbers:** 2 to 5 BLEU below its word-by-word teacher, 15.6 times faster than beam search.
- **Why it is worse:** "Danke schön" and "Vielen Dank" are both right, so independent choices give "Danke Dank".
- **For CASPr:** the reason not to ask for all characters at once.

### Ghazvininejad et al. (2019), Mask-Predict
- **Numbers (English to German, BLEU):** 1 round 18.05, 4 rounds 25.94, 10 rounds 27.03, word by word 27.74. Without learning from a word-by-word model: 10.64, 22.25, 24.61.
- **Also:** longer sentences gain more from extra rounds. The length has to be predicted first.
- **Limits:** the last pages (about 6%) were not read.
- **For CASPr:** rounds are the option to return to if speed becomes a problem.

### Liu et al. (2022), DAB-DETR (boxes as queries, object detection)
- **What:** a query has a content part and a place. The place is a box: position, width and height. Content starts at zero, so at first a query is only a place.
- **Numbers (COCO, AP):** 42.2 after 50 epochs, against 40.9 for the closest earlier method at 50 epochs and 42.0 for DETR after 500. A box works better than a point: 45.0 against 44.0.
- **Limits:** images only. The best number (45.7) uses extra learned patterns.
- **For CASPr:** closest precedent for a query with a place. Their box is our interval, and size matters there too. Difference: they learn and update the box, we declare it.

### Schlichtkrull et al. (2018), R-GCN (sums over typed edges)
- **What:** a node's new vector is the sum of its neighbors, each through a matrix for its relation, plus the node itself through its own matrix. The sum is divided by the number of neighbors.
- **Numbers:** link prediction on FB15k-237 0.248 against 0.191 for the decoder alone (MRR). Entity classification: best on two of four datasets, worse than simple baselines on the other two.
- **Limits:** one matrix per relation means many parameters and overfitting on rare relations, so they share parts between relations. The fixed division hurts nodes with many neighbors, and they suggest attention.
- **For CASPr:** closest precedent for features as edges with roles. We have few roles, so the parameter problem is small. We take an average weighted by gates, in which the node takes part.

### Volkovs et al. (2017), DropoutNet (new items in recommendation)
- **What:** in training, the learned vector of a random share of users and items is set to zero, so that content features have to carry the prediction.
- **Numbers:** a share of 0.1 already improves new items by over 60%. Known items lose less than 1% up to a share of 0.7, then drop fast. They use 0.5. New articles 0.636 against 0.601 for the best earlier method (recall).
- **For CASPr:** direct support for hiding a token's own value in training. Our design check shows the same pattern.

### Bland et al. (2023), breaking redactions in PDF files
- **What:** how much the space left by a redacted name gives away.
- **Numbers:** in a fixed-width font, knowing only the number of characters leaks about 2.9 of 17.2 bits for a surname, with under 1% guessed right. In a proportional font the width leaks about 8.2 bits, and more when the file also keeps exact letter positions.
- **Limits:** PDF files, mostly from Word, and lists of names to guess from. The last part of the paper was not read.
- **For CASPr:** don't give a placeholder the true length of what it hides. An average or a drawn length says nothing about the original.

### Sun et al. (2019), RotatE (relations as rotations)
- **What:** a vector is read as pairs of numbers, and each relation rotates every pair by its own angle. "A relation B" holds if rotated A lands near B.
- **Why rotation:** it can express relations that go both ways, relations with a direction, inverses, and chains of relations (the angles add up). A relation that goes both ways needs angles of 0 or 180 degrees, and that is what they found for "similar to".
- **Numbers (MRR):** FB15k-237 0.338, against 0.332 for their own well-tuned simple baseline TransE. WN18RR 0.476, against 0.44 for ComplEx.
- **For CASPr:** precedent for letting a relation change the vector. We considered rotation for roles and chose number gates instead. Gains over a well-tuned baseline are small, so cite it for the idea.

### Vashishth et al. (2020), CompGCN (graph networks with typed edges)
- **What:** each neighbor is first combined with a vector for the relation (subtract, multiply or circular correlation), then all are summed with the node itself. Relations have vectors that are updated too.
- **Numbers:** link prediction on FB15k-237 0.355 against 0.248 for R-GCN (MRR). Up to three levels tried, no study of the number of levels.
- **Limits:** rotation is suggested as an extension and not tested.
- **For CASPr:** closest precedent for the merge. Ours adds groups by role and key, a gate per group, polarity, and uses the result inside a text model.

### Nayak and Bach (2022), ZSL-KG (labels from ConceptNet)
- **What:** the vector of a label is computed from its neighborhood in ConceptNet, two steps deep, with attention over the neighbors. Texts are compared with these label vectors, so unseen labels work.
- **Numbers:** unseen intents (SNIPS) 88.98, against 79.96 for the best specialized method and 82.47 for the best other graph method. Entity typing 45.21 and 26.69 strict accuracy, best overall but not on every measure.
- **Relations:** the main model appears to ignore the relation types. A version with types (R-GCN) reached 87.47 on intents, and was far worse on images (48.0 against 74.6).
- **Two levels** were used. A third level slightly hurt one of the variants.
- **Limits:** the intent test has only two unseen labels. Needs pretrained word vectors for the nodes. English only. The text read was an earlier version of the TMLR paper.
- **For CASPr:** the closest work on the label side. Differences: labels only, not input or task, no declared weights or negation. Its result on relation types is a warning: test roles against no roles.

### Wang et al. (2018b), unseen classes from a graph
- **What:** predicts the classifier of an unseen image class from word vectors and its place in a graph.
- **Numbers:** with 2, 4 and 6 levels 5.3, 8.2 and 10.8 (best guess correct). A random graph gives 1.0, close to chance.
- **For CASPr:** evidence that the declared structure matters, not just having neighbors. Supports our control with shuffled features. Here more levels did help, unlike in our design check.

### Faruqui et al. (2015), retrofitting
- **What:** moves each word vector toward its neighbors in a lexicon, after training. Own vector plus the average of the neighbors, about ten rounds.
- **Numbers:** German word similarity 53.4 to 60.3, French 46.7 to 60.6. Syntactic analogies dropped by 12 to 14 points with WordNet.
- **Limits:** all relations count the same, no antonyms.
- **For CASPr:** the earliest form of "identity plus average of the neighbors" in our list.

### Speer et al. (2017), ConceptNet 5.5
- **What:** multilingual knowledge graph. Over 8 million nodes and 21 million edges, 36 relations, 83 languages with at least 10,000 nodes.
- **Limits:** rarer words mostly get the vague relation RelatedTo. Most edges come from Wiktionary.
- **To check:** license, and how good the Dutch part is.
- **For CASPr:** source of role names, and possibly of features.

### Liu et al. (2020), K-BERT
- **What:** adds facts from a knowledge graph to the sentence as extra words, with their own positions, and hides them from the rest of the sentence.
- **Numbers:** Chinese only. Law questions 87.5 against 86.4, medical entities 94.2 against 92.5. No real gain for sentiment. Without hiding, it falls below BERT on law questions.
- **For CASPr:** extra tokens in the sentence are the alternative to merging features. They need protection against noise.

### How deep graph networks keep the scale (26 December 2026)
Eight papers, read with the reading tool. Not cited in the paper yet. The last 5% of Zhang et al. (2020) was not read.

- **Two separate problems.** Lengths can grow with every level (Zhou et al., 2021), and vectors can become all alike (Chen et al., 2020). Fixing the first does not fix the second.
- **Chen et al. (2020), GCNII:** every level mixes in the token's own starting vector with a fixed share, 0.1 or 0.2. On Cora, a plain network falls from 81.1 at 2 layers to 28.7 at 64. Theirs goes from 82.2 to 85.5. A second change, to the weights, was needed as well.
- **Gasteiger et al. (2019), APPNP:** `Z = (1 - a) * average of the neighbors + a * own start`. A share a of 0.05 to 0.2 works best. Without it, the result forgets where it started.
- **Li et al. (2016), GGNN:** `(1 - z) * old + z * new`, with a gate z per number. The messages themselves are summed, not averaged, and pass through tanh.
- **Arevalo et al. (2017), GMU:** the same mix for two sources, both through tanh first. F-score 0.541, against 0.521 for concatenation and 0.530 for a sum, on one dataset. For more than two sources the gates are not said to sum to 1.
- **Li et al. (2020), DeeperGCN:** scales the message to the length of the token itself, times a learned number. No clear gain of its own: +0.010 in one setting, none in another.
- **Zhao and Akoglu (2020), PairNorm:** subtracts the mean of all vectors, then keeps their average spread constant, so that single lengths may differ. Slightly worse on standard data (82.1 to 79.0), better when many inputs are missing (58.2 to 73.1).
- **Zhou et al. (2021), NodeNorm:** divides by a root of the spread, so that differences in length shrink and don't disappear. That did better than the strict version in most settings that need depth.
- **Zhang et al. (2020):** a penalty pulls lengths towards their shared average, without forcing them to be equal. Triplet loss on birds: 53.3 to 60.8. Large differences in length make learning uneven.
- **For CASPr:** support for a gated weighted average, for keeping a share of the token itself, and for similar rather than equal lengths. They work with 16 to 64 layers. We use two levels.

### Weights per number that share a total (26 December 2026)
Four papers, read with the reading tool, after a short search. All but Dwivedi et al. are cited in 3.2.6. The last sixth of Dwivedi et al. (2020) was not read.

- **Shen et al. (2018), DiSAN:** softmax over the words, separately for every number. 83.1 on SNLI against 79.8 with one weight per word, but the kind of attention changes too. The closest match for our shares per number.
- **Veličković et al. (2018), GAT:** softmax over the neighbors, and the node itself is one of them. One weight per neighbor, for the whole vector. No types of edges. On one dataset (PPI) 0.973, against 0.934 with equal weights.
- **Dwivedi et al. (2020), GatedGCN:** sigmoid gates divided by their sum over the neighbors, multiplied number by number. The node itself is added separately.
- **Xu et al. (2016):** `g * structure + (1 - g) * text` for an entity in a knowledge graph, number by number. The gate is learned per entity, so a new entity has none.
- **For CASPr:** our merge combines known parts: shares per number (DiSAN) and the token as one of the sources (GAT). What differs is that gates depend only on the kinds of token, role and feature, so they work for new tokens. This was not found in a short search, which does not show that it doesn't exist.

### The datasets of Section 4 (27 December 2026)
Ten papers, read with the reading tool, some from stored copies.

- **Marelli et al. (2014), SICK:** 9,840 pairs from descriptions of images and videos, simplified by hand and then rewritten by rules. Ten judgments per pair, 84% agree with the majority on average. 57% neutral, 29% entailment, 14% contradiction. The authors see cues in the wording: 72% of the neutral cases among the contrasting pairs have a subject with "a", against 19% of the contradictions.
- **Wijnholds and Moortgat (2021), SICK-NL:** translated with DeepL, 1,833 of 6,076 sentences corrected by hand. Labels taken over, not judged again. Word overlap 59% against 67% in English. All models do worse in Dutch, mBERT 84.5 against 87.0. On the official split, so not comparable with ours.
- **Conneau et al. (2018), XNLI:** 7,500 pairs in ten genres, translated by professionals into 14 languages. Labels copied. Two people agreed with the English label in 85% of 100 cases, and 83% in French. Seeing only the hypothesis gives about 53%.
- **Glockner et al. (2018), Breaking NLI:** 8,193 pairs that differ in one word: 7,164 contradiction, 982 entailment, 47 neutral. ESIM drops from 87.9 to 65.6, KIM from 88.6 to 83.5, and only looking words up in WordNet gives 85.8. The premises come from the training part of SNLI. The paper gives no license.
- **FitzGerald et al. (2023), MASSIVE:** 51 languages, 60 intents, 55 slot types. Workers could translate or adapt a slot. XLM-R Base, averaged over languages: 85.1 on intents and 73.6 F1 on slots, and 70.6 and 50.3 when trained on English only.
- **Bastianelli et al. (2020), SLURP:** the English source of MASSIVE. Crowd workers wrote what they would say to a home assistant, from 200 prompts.
- **Wang et al. (2024), HelpSteer2:** 10,681 prompts, two answers each, five criteria from 0 to 4. Agreement after filtering: helpfulness 0.79, correctness 0.79, coherence 0.43, complexity 0.43, verbosity 0.55. Answers average 1,493 characters. English only.
- **Wang et al. (2025b), HelpSteer3:** 40,476 comparisons on a scale of seven steps, 8,063 of them in 13 languages, 2.4% of those in Dutch. Agreement 0.89. The English reward model is more sensitive to the length of an answer.
- **Postma et al. (2016), Open Dutch WordNet:** 117,914 concepts, 51,588 with a Dutch word. Mostly built automatically. In samples, 87% of the entries were right for words with one meaning and 76% for words with several.
- **Bond and Foster (2013), Open Multilingual Wordnet:** wordnets linked through the concepts of the English one. Senses added from Wiktionary were 94% right on average, German 85%.
- **For CASPr:** "the longer answer" is a reference to report when answers are compared. Coherence and complexity have weak labels. The errors in the Dutch wordnet become errors in our features.

### Pasini et al. (2021), XL-WSD: which meaning a word has in a sentence
- **What:** test sets in 18 languages, with Dutch (4,400 words, from the example sentences of Open Dutch WordNet), German (862) and French. English training data from SemCor (226,036 words) and WordNet glosses. For Dutch and German the training data was translated by machine.
- **Numbers:** always the most common meaning is right in 44.6% of cases in Dutch and 76.0% in German. The best model gets 59.2 and 83.2.
- **License:** non-commercial, according to its website.
- **For CASPr:** declaring only the most common meaning of a word would often be wrong in Dutch. The Dutch test sentences come from the resource that we take meanings from, so hide those features.

### Teaching a model where to look (for the idea of a loss on attention, not cited yet)
- **Stacey et al. (2022), [2104.08142](https://arxiv.org/abs/2104.08142):** BERT on inference, with the words that people marked in e-SNLI. The attention of the last layer is pushed to those words with a squared error. SNLI 89.77 to 90.17, SNLI-hard 79.36 to 80.15, MultiNLI +0.8 to +0.9, ANLI -0.4. All with the full 550,000 pairs. Shuffled words made it worse than nothing, so the content matters. Three of the twelve heads were better than all.
- **Zhong et al. (2019), [1908.06870](https://arxiv.org/abs/1908.06870):** sentiment between two entities, small data (hundreds of examples per label). +5 to +8 points. Better than an extra task that predicts the words. 50 to 100 marked examples already give much of the gain. On one of the two datasets the attention looked right to people, but did not show what the answer depended on.
- **Carton et al. (2022), [2112.00071](https://arxiv.org/abs/2112.00071):** learning from marked words, with a mask on the text and not attention. +3 on MultiRC, +1 on FEVER, +0.4 on e-SNLI (not significant). Missing an important word is worse than marking one too many.
- **Mathew et al. (2021), HateXplain, [2012.10289](https://arxiv.org/abs/2012.10289):** 20,148 English posts with marked words. BERT 67.4 to 68.7 F1, a small recurrent model 57.5 to 62.9.
- **For CASPr:** gains are large for small models and little data, and small for BERT with much data. That is our situation, but nobody tested it on characters or with a separate attention per task, as far as these papers show.

### What the endings of long papers added
- **BabyLM (Warstadt et al.):** several submissions with built-in linguistic structure or ordered training saw little or no gain. Evidence against us, and now in 2.2.
- **PIXEL (Rust et al.):** less sample-efficient than subword models, by the authors' own account.
- **H-Net (Hwang et al.):** converting Llama 3.2 3B to bytes cost about 3 points. Its learned boundaries follow subwords better than spaces do.
- **Bolmo (Minixhofer et al.):** continued training alone already hurt the original model.
- **JudgeSense, Xu et al., FLAN, Huang et al. (2025):** nothing that changes our text.

## 3. Not readable
- Lampert et al. (2009): 50 animal classes described by 85 attributes, recognized without training images. The ancestor of our target features.
- The author's copy didn't open on 22 December 2026. Our sentence matches the abstract. Prototypical networks (read in full) make the same point.
