# Datasets for a variety of tasks

Which data could give CASPr more tasks and languages. A list to choose from, for the layer of experiment design. **Everything here is a proposal**: nothing is chosen, apart from what `docs/experiments.md` already settles. State as of 27 December 2026.

**How this was checked.** From the pages of the datasets and some papers, read on 27 December through a tool that summarizes pages, some from copies of a few weeks old. Only MASSIVE, WordNet, CLDR and num2words were downloaded and counted. "Not found" means that the page doesn't say it. Check the licence and look at rows before using a dataset. The papers behind the datasets have to be read before the thesis cites them.

Languages: the core is en, nl, fr, de. The broad group is es, zh, ja, ar, hi. Finnish (fi) is held out.

**What can be read now.** All datasets that Section 4 of the write-up names: SICK, XNLI, Breaking NLI (CC BY-SA 4.0), MASSIVE, HelpSteer2 and 3, DBRD, Tweet Sentiment Multilingual, MultiPICo, TextDetox, MultiNERD, Universal Dependencies, SQuAD-NL, XQuAD, UniMorph, WordNet, ConceptNet, Rosetta Code, and XL-WSD in seven languages. The licence of XL-WSD allows only non-commercial use, and copies may only be passed on to research institutions. Their files are in `data/manifest.toml`, and the choices in `specs/data/`.

## 1. Proposal: what to add first

Each one adds a kind of answer or a language that the others lack. The words Choice, Text, At and Rank are the kinds of answers in Valentin's document on inputs and tasks.

| Order | Dataset | Tasks | Kind of answer | Languages of ours |
|---|---|---|---|---|
| 1 | MASSIVE | Intent, slots, translation | Choice, on a text and on stretches. Text | All ten |
| 2 | Word tasks, made by us (section 3) | Kind of word, plural, conjugation, gender, case, numbers | Choice, Text | Depends on the task |
| 3 | Universal Dependencies | Part of speech, gender, number, case, tense, head of a word | Choice per word, At | All ten |
| 4 | MultiPICo | Irony | Choice, with the votes of about five people | en, nl, fr, de, es, ar, hi |
| 5 | MultiBLiMP | Which of two sentences is correct | Rank | en, nl, fr, de, es, ar, hi, fi |
| 6 | DBRD and Tweet Sentiment Multilingual | Sentiment | Choice | nl from the first, en, fr, de, es, ar, hi from the second |
| 7 | XL-WiC and WiC-NL | Does a word mean the same in two sentences | Choice on two texts | en, nl, fr, de, zh, ja |
| 8 | HelpSteer2 and HelpSteer3 | Judging answers of language models | Rank, and Choice for scores | en. Little nl, see section 4 |

- **Needs understanding, not only syntax:** 4, 7 and 8, next to NLI.
- **Next in line:** toxicity (no Dutch in the multilingual set), named entities (labels mostly made automatically) and question answering (long texts).

## 2. Candidates by task

"Script" in the last column: the page needs a loading script, which the current `datasets` library refuses. See section 4.

### One label for a text

| Task | Dataset | Our languages | Size | Licence | Watch out |
|---|---|---|---|---|---|
| Intent | [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) | All ten, 52 in total | 11,514 train, 2,033 dev, 2,974 test per language | CC BY 4.0 | Script. The [original file](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) is plain JSON lines and works |
| Topic | [SIB-200](https://huggingface.co/datasets/Davlan/sib200) | All ten | 1,004 per language, 7 topics | CC BY-SA 4.0 | Same sentences as FLORES and Belebele |
| Sentiment | [DBRD](https://huggingface.co/datasets/benjaminvdb/dbrd) | nl | 20,028 train, 2,224 test | CC BY-NC-SA 4.0 on its page, MIT according to [DUMB](https://github.com/wietsedv/dumb) | Book reviews, some very long. Only positive and negative |
| Sentiment | [Tweet Sentiment Multilingual](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual) | en, fr, de, es, ar, hi | 1,838 train, 323 dev, 869 test per language | CC BY 3.0, plus the terms of Twitter | Script |
| Toxicity | [TextDetox](https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset) | en, fr, de, es, zh, ja, ar, hi | 5,000 per language | OpenRAIL++ | **No Dutch.** Collected from many sources, so toxic may mean something else per language. The Japanese part was filtered by a model |
| Toxicity | [DALC 2.0](https://github.com/wietsedv/dumb) | nl | 6,817 train, 1,205 dev, 3,270 test | GPLv3 | Has to be downloaded by hand |
| Irony | [MultiPICo](https://huggingface.co/datasets/Multilingual-Perspectivist-NLU/MultiPICo) | en 2,999, de 2,375, ar 2,181, fr 1,760, nl 1,000, hi 786, es 4,683 | 18,778 pairs of a post and a reply, in 9 languages | CC BY 4.0 | No fixed split. Hard: language models without training scored an F1 of at most 0.57 |
| Sarcasm | [Sarcasm Headlines](https://huggingface.co/datasets/helinivan/sarcasm_headlines_multilingual) | en 22,837, nl 20,771 | 67,480 with Italian | Not found | The label is the newspaper (De Speld or NOS), so a model can learn the style of the paper instead |
| Emotion | [BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories) | en, de, es, zh, hi | 2,000 to 2,800 train per language | CC BY 4.0 | No Dutch, no French. Several emotions per text, so one yes/no task per emotion |
| Correct sentence | [Dutch CoLA](https://huggingface.co/datasets/GroNLP/dutch-cola) | nl | 19,893 train, 2,400 dev, 2,400 test | Not found | From grammar books |
| Correct sentence | [MELA](https://huggingface.co/datasets/Geralt-Targaryen/MELA) | en 9,590, zh 7,500, ja 1,660, fr 1,430, es 1,090, de 1,050, ar 1,020 | 46,900 in 10 languages | Apache 2.0 | |

### Labels on words and stretches

| Task | Dataset | Our languages | Size | Licence | Watch out |
|---|---|---|---|---|---|
| Part of speech, features, heads | [Universal Dependencies](https://huggingface.co/datasets/universal-dependencies/universal_dependencies) | All ten | Dutch: [Alpino](https://universaldependencies.org/treebanks/nl_alpino) 13,603 sentences, [LassySmall](https://universaldependencies.org/treebanks/nl_lassysmall) 17,120 | Differs per treebank. Both Dutch ones CC BY-SA 4.0 | Annotated by hand, then converted |
| Entities | [MultiNERD](https://huggingface.co/datasets/Babelscape/multinerd) | en, nl, fr, de, es, zh | 3.3 million sentences, 15 types | CC BY-NC-SA 4.0 | Training labels are automatic |
| Entities | [WikiAnn](https://huggingface.co/datasets/unimelb-nlp/wikiann) | en, nl, fr, de, es, fi and many more | 20,000 train, 10,000 dev, 10,000 test for these | Not found | Labels are automatic. Three types |
| Entities | [Universal NER](https://huggingface.co/datasets/universalner/universal_ner) | en, de, zh | Not found | CC BY-SA 4.0 | Annotated by people, on sentences of Universal Dependencies. No Dutch |
| Slots | MASSIVE, see above | All ten | 55 types. Two thirds of the requests have one | CC BY 4.0 | |
| Personal data | [PII Masking 300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k) | en, fr, de, others not listed | 178,000 train, 47,700 validation | [Own licence](https://huggingface.co/datasets/ai4privacy/pii-masking-300k/blob/main/LICENSE.md): academic use only, no redistribution | Fits experiment E |
| Made-up facts | [Mu-SHROOM](https://huggingface.co/datasets/Helsinki-NLP/mu-shroom) | en, fr, de, es, zh, ar, hi, fi | 50 dev and 150 or more test per language | CC BY 4.0 | Marks which part of a language model's answer is wrong. No labelled training data |

### Two or more texts

| Task | Dataset | Our languages | Size | Licence | Watch out |
|---|---|---|---|---|---|
| Inference | SICK, SICK-NL, JSICK, XNLI | See `docs/experiments.md` | | [XNLI](https://huggingface.co/datasets/facebook/xnli): not found | XNLI: en, fr, de, es, zh, ar, hi. 2,490 dev and 5,010 test |
| Same meaning | [PAWS-X](https://huggingface.co/datasets/google-research-datasets/paws-x) | en, fr, de, es, zh, ja | 49,401 train, 2,000 dev, 2,000 test per language | Free for any purpose | Training part is machine translated. Counting words can't solve it, by design |
| How similar | [STS-B in ten languages](https://huggingface.co/datasets/mteb/stsb_multi_mt) | en, nl, fr, de, es, zh | About 5,750 train, 1,500 dev, 1,379 test | Unknown | Machine translated |
| Paraphrases | [TaPaCo](https://huggingface.co/datasets/community-datasets/tapaco) | en 158,000, de 125,000, fr 117,000, es 85,100, fi 31,800, nl 23,600 | Number of sentences | CC BY 2.0 | Taken from Tatoeba |
| Meaning of a word | [XL-WiC](https://huggingface.co/datasets/pasinit/xlwic) | de 48,042, fr 39,428 train. nl 250 dev, 1,004 test. Also zh, ja | See left | CC BY-NC 4.0 | Script. People score 74% on German |
| Meaning of a word | [WiC-NL](https://github.com/wietsedv/dumb) | nl | 7,184 train, 1,330 dev, 1,330 test | CC BY 3.0 | Test words are new |
| Cause or effect | [COPA-NL](https://github.com/wietsedv/dumb) | nl | 400 train, 100 dev, 500 test | BSD | Small. [XCOPA](https://huggingface.co/datasets/cambridgeltl/xcopa) has 11 languages, of ours only zh |

### Comparing texts

| Task | Dataset | Our languages | Size | Licence | Watch out |
|---|---|---|---|---|---|
| Which sentence is correct | [MultiBLiMP](https://huggingface.co/datasets/jumelet/multiblimp) | nl 2,331, fr 2,548, de 2,298, fi 2,570, es 2,541, hi 1,447, ar 1,215, en 770 pairs | 128,321 pairs in 101 languages | CC BY 4.0 | Only agreement of subject and verb. Made automatically |
| Which sentence is correct | [BLiMP-NL](https://doi.org/10.34973/tj4p-y007) | nl | 8,400 pairs, 22 phenomena | Not found | Not on Hugging Face. Has ratings by people |
| Which answer is better | [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | en, and 8,063 comparisons in 13 other languages, with **about 190 in Dutch** (2.4%) | 38,459 train, 2,017 dev | CC BY 4.0 | Long: 2,110 characters of context and 1,157 per answer on average |
| How good is an answer | [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) | en | 20,324 train, 1,038 dev, five criteria from 0 to 4 | CC BY 4.0 | |
| Which answer is better | [Chatbot Arena 140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) | Many, counts not found | 135,634 | CC BY 4.0 for the prompts | Whole conversations |
| Which answer is better | [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) | nl 628, de 5,279, fr 4,251, fi 386 messages, more in en and es | | Apache 2.0 | Ranked replies |

### Writing or finding an answer

| Task | Dataset | Our languages | Size | Licence | Watch out |
|---|---|---|---|---|---|
| Translation | MASSIVE, see above | All ten, every pair | 16,521 requests | CC BY 4.0 | Same number means same request |
| Translation | [Tatoeba](https://huggingface.co/datasets/Helsinki-NLP/tatoeba) | Many | Not found per pair | CC BY 2.0 | Script. Short sentences |
| Translation | [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) | English with each of the others | 1 million for en-nl, en-fr and de-en | Unknown | Quality varies |
| Question answering | [SQuAD-NL](https://huggingface.co/datasets/GroNLP/squad-nl-v2.0) | nl | 130,319 train, 10,174 dev, 1,699 test | CC BY-SA 4.0 | Machine translated, test corrected by hand. Texts up to 4,000 characters |
| Question answering | [XQuAD](https://huggingface.co/datasets/google/xquad) | en, de, es, zh, ar, hi | 1,190 per language, test only | CC BY-SA 4.0 | |
| Question answering | [TyDi QA](https://huggingface.co/datasets/google-research-datasets/tydiqa) | en, ar, fi, ja | 49,881 train, 5,077 dev in the short version | Apache 2.0 | Written in each language, not translated |
| Multiple choice about a text | [Belebele](https://huggingface.co/datasets/facebook/belebele) | nl, and 121 other variants | 900 per language, test only | CC BY-SA 4.0 | Hard: needs reading. About 79 words per text |

**Left out:** [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus), because it asks not to be used for training. [MultiGEC](https://spraakbanken.gu.se/en/compsla/multigec-dataset) (correcting language learners), because it has whole essays, and no Dutch or French.

## 3. Grounding tasks, made by us

### Knowledge of language

**Knowledge of language.** Valentin's idea (27 December): learn words the way a language learner does, from lists. What kind of thing is it, what is the plural, how is a verb conjugated, which gender or case is it. These tasks have short texts and are cheap. They can feed RQ2: do they reduce the data that harder tasks need?

| Task | Example | Kind of answer | Data | Languages |
|---|---|---|---|---|
| Kind of word | "appel" is a fruit | Choice | WordNet, plus short lists by hand | en, nl. Others need another wordnet or a list |
| Months, days | "maart" is a month | Choice | [CLDR](https://www.npmjs.com/package/cldr-dates-full) | All ten |
| Countries, languages, units | "Finland" is a country | Choice | CLDR | All ten: 264 countries and regions, 574 to 701 languages, about 270 units |
| Numbers | 21 is "eenentwintig" | Text, and Rank for which is larger | [num2words](https://pypi.org/project/num2words/) | Eight. Not zh and hi |
| Plural | "dag" becomes "dagen" | Text | [UniMorph](https://github.com/unimorph/nld), [Wiktionary](https://kaikki.org/dictionary/Dutch/index.html) | en, nl, fr, de, es, fi, ar, hi in one or both |
| Conjugation | "lopen", he, past: "liep" | Text | UniMorph, Wiktionary | The same |
| Which form is this | "liep" is past, singular | Choice, one task per property | UniMorph, Universal Dependencies | The same |
| Gender | "huis" is neuter | Choice | Universal Dependencies, Wiktionary | nl, fr, de, es, ar, hi |
| Case | "dem Hund" is dative | Choice | Universal Dependencies, UniMorph | de, fi, ar, hi. In Dutch, pronouns only |

Which languages have gender and case is general knowledge. Only the Dutch treebanks were checked for it.

**The sources**
- **UniMorph does have Dutch.** Its [2.0 paper](https://ar5iv.labs.arxiv.org/html/1810.11101) lists 4,993 words with 55,467 forms, next to 22,765 words for English, 7,535 for French, 15,060 for German, 5,460 for Spanish and 57,642 for Finnish. Our notes said that Dutch isn't mentioned, which is about the 3.0 paper. The Dutch file is CC BY-SA 3.0. Its rows are verbs and adjectives only, no nouns (looked at on 27 December). Dutch and French plurals therefore come from Universal Dependencies.
- **Wiktionary**, as extracted by kaikki.org: 138,944 Dutch words, with forms and labels such as gender. Licence of the extracted file: not found. The current Dutch file is marked as outdated in its form, so it may move.
- **Universal Dependencies** marks gender, number, case and tense of words in sentences, annotated by hand for Dutch.
- **CLDR** (49.1.0, Unicode licence) is what software uses to show dates and names. It is clean and has all ten languages. It also gives the gender of 157 or 158 units in Dutch, French and German.

**What WordNet gives, counted today** with the reader in the library, taking only words whose most common meaning is of that kind:

| Kind | English | Dutch | Quality |
|---|---|---|---|
| Animal | 2,164 | 1,002 | Good, many rare ones |
| Bird | 447 | 202 | Good |
| Fruit | 121 | 95 | Botanical in English ("achene"). Dutch has mistakes, such as "lekker" |
| Vegetable | 36 | 62 | Good |
| Sport | 104 | 78 | Mixed |
| Colour | 83 | 54 | Dutch has mistakes, such as "opgewekt" (cheerful) |
| Month | 92 | 36 | Includes Hebrew and Hindu months, and old names such as "louwmaand" |
| Season | 8 | 15 | Dutch includes "regenmoesson" |

So WordNet suits large kinds, such as animals. For small ones (colours, seasons, fruit) a list by hand of 10 to 50 words per language is better, checked by Valentin for Dutch.

**Word tasks are grounding (Valentin, 27 December).** They inject knowledge, and are not results in themselves. A language uses fewer words than it seems. If the model learns most of them, with their part of speech, what they mean and their translations, that is a kind of pre-training. Together with the self-supervised tasks (masked text, shuffled words) and the features of characters (vowel, consonant, punctuation), it should give the model a basic idea of what language is.
- **What is measured:** whether the model keeps this knowledge while it learns new things. Not whether it guesses new words.
- **So small lists are training data:** months, days, seasons and colours are taught, not tested on unseen words.

**What this runs into (Open)**
1. **Grounding may come first (Valentin, 27 December).** CASPr is designed so that the order in which tasks come in matters less, because the sampler adapts. That is a hypothesis to test in B, not a result yet: in decaNLP, easy tasks first was the worst of three orders, without an adaptive sampler. So B compares grounding first with all tasks together.
2. **Word pairs keep their split for the experiments (Settled, Valentin, 27 December).** Narrow words stay in one split (WORD_PAIRS-12), so that RQ1 and RQ3 can say something about new words. A final model, outside the experiments, can train on all words.
3. **A word alone can have several right answers.** "Orange" is a fruit and a colour. In German, "Frauen" fits every case, and "See" has two genders. Options: leave such words out. Ask within a sentence, with Universal Dependencies. Or allow several right answers, which a label can't say today.
4. **Features can give the answer away.** If "apple" has the feature that it is a fruit, the task is only copying. `given_away_by` in Valentin's document covers this, if we fill it in for every word task.
5. **All forms of a word belong in one split.** Otherwise "liep" in training gives away "liepen" in test. This only matters for the forms that are tested.

### Knowledge grounding

Valentin (27 December): next to knowledge about language, knowledge about the world. Countries, cities, animals, plants, foods, first names, addresses. Same idea: injected, and measured by whether the model keeps it.

| What | Example | Kind of answer | Source | Licence |
|---|---|---|---|---|
| Countries, capitals, continents, languages spoken | "Gent" is a city in "België" | Choice, and At between two texts | [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing), names in every language from CLDR | CC0, and Unicode |
| Cities, with country and size | "Tampere" is in Finland | Choice | [GeoNames](http://www.geonames.org/export/), names in many languages | CC BY |
| Animals, plants, foods | "spinazie" is a vegetable | Choice | WordNet (section 3), Wikidata for other languages | WordNet licence, CC BY-SA 4.0, CC0 |
| First names, last names | "Sanne" is a first name, female | Choice | [Faker](https://github.com/joke2k/faker), lists per country | MIT |
| Addresses, phone numbers, dates | "Kerkstraat 12, 9000 Gent" is an address | Choice, on stretches | Faker, generated with a seed. Slots of MASSIVE | MIT, CC BY 4.0 |

- **Faker** (40.83.0, checked today) has names and addresses for nl_NL, nl_BE, fr_FR, de_DE, en_US, es_ES, fi_FI, ja_JP, zh_CN and hi_IN, and Arabic for several countries. For nl_NL: 502 first names, 1,130 last names and 2,424 places. Its streets are made up, such as "Gerritsingel 7, 1317 YB". With a seed it gives the same output, within one version. It could also give realistic replacements for redacted text, which showcase S9 does not need.
- **Left out:** the [name dataset](https://github.com/philipperemy/name-dataset) (730,000 first names, 105 countries), because it comes from a leak of Facebook users' data.
- **Facts are features too.** "Gent is in België" can be a label to learn, or a feature of the token `city:gent`. Section 3, question 4 applies: a task can't have its answer as a feature.
- **Some facts change,** such as populations and capitals. Take one dated download, as for every source.
- **Open:** whether knowledge tasks are on words only ("Gent" is a city) or also in sentences, with an entity task that finds "Gent" in "Anna houdt van Gent". The second links them to named entities.

## 4. What to decide or watch

**Texts that return in several datasets.** The rule is that a text is in one split only. These share texts, so they have to be split together:

| Shared | How |
|---|---|
| SIB-200, FLORES, Belebele | All take their texts from FLORES-200 |
| Universal Dependencies, MultiBLiMP, Universal NER | The other two are made from its sentences. It is also a gain: one sentence can have several kinds of labels |
| Tatoeba, TaPaCo | TaPaCo is taken from Tatoeba |
| SQuAD-NL, XQuAD | The test part of SQuAD-NL uses the texts of XQuAD |
| Open Dutch WordNet, XL-WiC in Dutch | The Dutch test comes from it, so its meanings as features could give away the answer |

**MASSIVE has the same problem inside.** Of the 2,974 test requests, 135 in Dutch, 115 in German, 150 in French, 21 in English and 237 in Arabic are also in training, ignoring capitals. So the official split breaks our rule. Splitting by text, with all translations together, costs a comparison with published scores. That is what we did for SICK, and now for MASSIVE (`specs/data/massive.md`).

**Open questions**
1. **How long may a text be?** Answered by Valentin on 27 December: in theory there is no limit, and in practice we focus on shorter texts. So long ones are left out by a filter on length, for example in HelpSteer3, which averages over 4,000 characters per comparison, and SQuAD-NL, which goes up to 4,000. The number is the setting `longest`. For HelpSteer it is now 1,000 characters per text, as a proposal. For the others it still has to be chosen from the lengths.
2. **Can we judge language models in Dutch?** With about 190 comparisons, HelpSteer3 can test a little in Dutch and not train. Only 22 of them have one turn and texts up to 1,000 characters. Options: train in English and test in Dutch, which is a real RQ3 experiment. Or judge in English only.
3. **How do we load from Hugging Face?** Not all datasets load the same way: those marked "Script" are refused by the current library. Options: add the `datasets` library, for one way of loading. Or download the files ourselves through `data/manifest.toml`, with a checksum, as for SICK. The second needs a reader for the parquet format, and also works for sources outside Hugging Face. HelpSteer is loaded the second way. Answered in practice on 27 December: the other datasets come the same way, and there is a reader for parquet now.
4. **Is data for non-commercial use only fine?** MultiNERD and XL-WiC have that limit, and SICK already does. For a thesis it is allowed, but the trained model may inherit questions.
