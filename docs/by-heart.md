# Can 32 samples be learned by heart?

For every task, dataset and language, a small model learned 32 samples until none of them gave any loss (Valentin, 27 December 2026). It shows that the data is read, examples are made, features are added, and the loss and training work. **It says nothing about how well a task is learned**: the score is on the same 32 samples. How the check works is in `specs/experiments/by_heart.md`.

```
uv run python -m caspr.experiments.by_heart experiments/by_heart.toml --only xnli
```

**The model:** 64 numbers per token, two layers in the encoder and one in the reader, no dropout, 4 samples per step, on a processor. State as of 27 December 2026.

## Learned by heart

Of 278 checks, 271 were learned: a score of 100% with no loss left. The others are below. "Steps" is how many it took, from the quickest language to the slowest.

| Dataset | Task | Languages | Steps |
|---|---|---|---|
| SICK | `entailment` | en, nl | 520 to 624 |
| XNLI | `xnli_entailment` | en, fr, de, es, zh, ar, hi | 336 to 528 |
| Breaking NLI | `one_word_entailment` | en | 392 |
| MASSIVE | `intent` | all ten | 256 to 448 |
| MASSIVE | `which_language` | all ten together | 624 |
| MASSIVE | `slot` | all ten | 512 to 768 |
| MASSIVE | `to_english` | nl, fr, de, es, zh, ja, ar, hi, fi | 1360 to 2624 |
| MASSIVE | `to_dutch` | en, fr, de, es, zh, ja, ar, hi, fi | 1640 to 2640 |
| HelpSteer2 | `correctness` | en | 1496 |
| HelpSteer2 | `more_correct` | en | 208 |
| HelpSteer2 | `verbosity` | en | 712 |
| HelpSteer2 | `helpfulness` | en | 656 |
| HelpSteer2 | `coherence` | en | 1744 |
| HelpSteer2 | `complexity` | en | 704 |
| HelpSteer3 | `preference` | en, fr, de, es, zh, ja | 136 to 200 |
| DBRD | `review_sentiment` | nl | 432 |
| Tweet Sentiment Multilingual | `tweet_sentiment` | en, fr, de, es, ar, hi | 392 to 512 |
| MultiPICo | `irony` | en, nl, fr, de, es, ar, hi | 312 to 488 |
| TextDetox | `toxicity` | en, fr, de, es, zh, ja, ar, hi | 296 to 512 |
| MultiNERD | `entity` | en, nl, fr, de, es, zh | 592 to 768 |
| Universal Dependencies | `word_class` | all ten | 608 to 1128 |
| SQuAD-NL | `dutch_answer` | nl | 1328 |
| XQuAD | `answer` | en, de, es, zh, ar, hi | 1408 to 2568 |
| Word pairs | `few_is_a` |  | 568 |
| Word pairs | `translation` |  | 568 |
| Word pairs | `same_kind` |  | 528 |
| Word pairs | `few_same_kind` |  | 928 |
| Word pairs | `is_a` |  | 576 |
| XL-WSD | `meaning` | en, nl, fr, de, es, zh, ja | 360 to 744 |
| WordNet | `kind_of_thing` | en, nl | 400 to 440 |
| UniMorph | `plural` | en, de | 600 to 760 |
| Universal Dependencies | `plural_from_treebank` | nl, fr | 616 to 1072 |
| UniMorph | `past_participle` | en, nl, fr, de | 520 to 1224 |
| UniMorph | `conjugation` | en, nl, fr, de | 616 to 1352 |
| UniMorph | `subjunctive` | nl, fr, de | 728 to 1512 |
| UniMorph | `conditional` | fr | 896 |
| Universal Dependencies | `gender` | nl, fr, de, es, hi | 312 to 504 |
| Universal Dependencies | `case` | de, fi, ar, hi, and pronouns in en, nl, es | 456 to 696 |
| Rosetta Code | `programming_language` |  | 360 |
| Rosetta Code | `same_problem` |  | 360 |
| Rosetta Code | `program_part` |  | 360 |

The self-supervised tasks were done on the requests of MASSIVE:

| Dataset | Task | Languages | Steps |
|---|---|---|---|
| MASSIVE | `hidden_character` | all ten | 496 to 936 |
| MASSIVE | `hidden_word` | all ten | 312 to 888 |
| MASSIVE | `missing_space` | all ten | 520 to 720 |
| MASSIVE | `shuffled_characters` | all ten | 264 to 632 |
| MASSIVE | `shuffled_words` | all ten | 232 to 608 |
| MASSIVE | `shuffled_in_words` | all ten | 224 to 560 |
| MASSIVE | `reversed_characters` | all ten | 248 to 584 |
| MASSIVE | `reversed_in_words` | all ten | 256 to 648 |
| MASSIVE | `random_characters` | all ten | 288 to 536 |
| MASSIVE | `random_words` | all ten | 256 to 664 |
| MASSIVE | `typo` | all ten | 272 to 656 |
| MASSIVE | `dropped_word` | all ten | 296 to 528 |

## Not fully checked

| What | Why |
|---|---|
| Comparing answers in Dutch (HelpSteer3) | 13 samples instead of 32, all learned. There are only 22 Dutch comparisons with one turn and at most 1,000 characters per text |
| The made-up word pairs for translation | 24 samples, all learned. There are no more |
| Plurals in Dutch and French (UniMorph) | The files have no nouns in these languages. Their plurals come from Universal Dependencies, and those were learned |
| The subjunctive in English | UniMorph has none there |
| English into English, Dutch into Dutch | Nothing to ask |
| The order of segments | No dataset here has texts in a fixed order |

## What the check found

- **Two settings of training mattered.** With a learning rate of 0.002, writing words got stuck at about half of the characters, and with 0.0005 it was learned. With 8 samples per step, questions of XQuAD stopped at 97%, and with 4 they were learned. 97% sounds high, but most words are not in the answer, so it is not.
- **Writing a text is much quicker since 28 December.** A translation into English took 18,542 to 38,775 steps, and now 1,360 to 2,624. Before, every character was an example of its own, and 4 characters were a step. Now a text is one example in which every character is asked for (`specs/model/producer.md`), and 4 texts are a step. Every character is still compared with all characters in texts like it, which are thousands for Chinese.
- **Words in Chinese and Japanese.** Slots could not be asked there, because a sentence without spaces counted as one word. Every character now counts as a word.
- **Words in Hindi and Arabic** were cut into pieces at their vowel signs. That is repaired.
- **Programs in Python** could mostly not be parsed, because the website puts a special space in empty lines. With normal spaces, 792 of 1,139 can.
- **Answers of XQuAD** stand one character off in 149 cases, 100 of them in Chinese. They are looked up nearby.

## What it doesn't check

- **The tasks that write a text were done again on 28 December,** one character at a time, and all 34 were learned. The rows of the other tasks are from the day before.
- **Two settings are mixed in this table.** Tasks with two or more texts were done again when texts got a number. The other checks were not repeated, because a single text always has the number 1.
- **Texts are short.** The limit is 100 characters if there are enough of those, then 200, 400 and 800, and at last that of the settings. For tasks that write a text it starts at 20.
- **Features** are those that CASPr knows by default: about characters and languages. No features of words are in it.
- **Not every row had exactly the same samples to draw from.** While checking, the number of records to choose 32 from went from 256 to 2,048, because few Chinese and Japanese requests have spaces. Only the tasks that needed it were repeated.
- **Examples that contradict an earlier one** are left out.
