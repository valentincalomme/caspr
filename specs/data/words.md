---
id: WORDS
built: yes
code: src/caspr/data/words.py
thesis: 3.1.4 Where Features Come From
needed for: A
---
# Features on words

## Purpose
Puts a span on every word of a text, and says what the word means if that is certain: `segment:word` means `concept:01316949-n`, which is_a `concept:00015388-n`. The meanings come from WordNet. The number is the name of a concept there, and is the same in English and Dutch.

## Promises

**Finding the words**
- **WORDS-1** Every word gets one `segment:word`, which covers exactly its characters. Punctuation gets none. Chinese and Japanese get none, because their words can't be found without a tool that splits them.
- **WORDS-2** Which spans there are, and what they say, follows only from what the model can see. A word with a hidden character has a bare span, and a hidden space looks like a hidden letter.

**What is declared** (Settled, Valentin, 27 December 2026: a meaning that is not certain is not declared)
- **WORDS-3** A word has a meaning only if it is certain. That takes three things: the language of its segment is told to the model, WordNet lists one concept for the word in that language, and the word is surely a base form.
- **WORDS-4** A word is surely a base form if it occurs in the treebank of its language, and there only as the base form of a noun, name, verb, adjective or adverb.
- **WORDS-5** Every declared relation can be traced to WordNet: a word means what is listed there, and a concept is_a everything that is broader there, however many steps away.
- **WORDS-6** Every other word has a bare span, without features.
- **WORDS-7** The control gives every word the meaning of another word in the same language, and no word keeps its own. What a concept is a kind of stays as it is.

**Reporting**
- **WORDS-8** It is counted how many words were found, how many have a certain meaning, and why the others have none: several meanings, not surely a base form, not listed, partly hidden, or an unknown language.

## Not included
- Words in other forms, such as "dogs". Finding the base form needs another resource, and is a next step.
- Names of several words, such as "ice cream". Each of its words is looked up by itself.
- Other languages than English and Dutch. They are one more entry, once their WordNet and treebank are in the library.
- Other relations, such as `part_of` or `antonym`.
- Choosing a meaning by the sentence. That is a task (`specs/data/meanings.md`), and not a feature.
- Hiding meanings from tasks that ask for them: FEATURES-21.

## Open questions
- **When is a meaning certain?** WORDS-3 and WORDS-4 are a proposal of Claude. "WordNet lists one meaning" is not enough by itself. WordNet has no function words, so it lists "it" as information technology, "are" as a unit of area, and in Dutch "de" and "is" have one meaning too. Counted on the sentences of XL-WSD, where people wrote down the meanings (28 December 2026). "Right" is the share among the words that were annotated and that BabelNet links to one concept.

  | Rule | English: words with a meaning | right | Dutch: words with a meaning | right |
  |---|---|---|---|---|
  | One meaning listed | 12.0% | 66% | 22.4% | over 99% |
  | And in the treebank never another form or a function word | 6.1% | 93% | 6.3% | over 99% |
  | And in the treebank, only as a base form (built) | 3.1% | 99% | 3.8% | over 99% |

  Function words are not annotated, so they don't count as wrong here. In English they are 21% of the words with a meaning under the first rule, and under 1% with the last one. In Dutch the data doesn't say, but the most common words with a meaning under the first rule are "de", "is", "dat" and "niet", and under the last one "auto", "vandaag", "hier" and "week".
- **What does a concept say about itself?** Now everything broader, with equal weights. For "dog" that is 13 concepts or more, from canine to entity, so each one counts little. With only the nearest one, "dog" and "animal" would have nothing in common at two levels. Alternatives are to leave out the broadest ones, as in LEXICON-2, or the 26 kinds of WordNet, such as "animal" and "food".
- **Does a bare span help?** Experiment A compares it with no spans at all.
