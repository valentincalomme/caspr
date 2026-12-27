---
id: INFLECTION
built: yes
code: src/caspr/data/inflection.py
thesis: none
needed for: B, D
---
# Forms of words

## Purpose
Reads UniMorph in English, Dutch, French and German: words with their other forms. The task is to write a form that is described by its properties, such as the plural.

## Promises
- **INFLECTION-1** A record is one word, and each of its forms is a text with properties, such as `number:plural` and `word_class:noun`. All forms of a word are in the same split.
- **INFLECTION-2** A task that expects properties gets the first form that has them all. For the German plural that is the nominative.
- **INFLECTION-3** What we have no name for, such as the French subjunctive, is left out of the properties. The form stays.

## Not included
- Dutch and French nouns: the files have none, so there is no plural to ask for in these languages.
- Which form a word is, as a question.

## Open questions
- **Plurals in Dutch.** Section 4.2.2 has `dag` and `dagen` as its example, and UniMorph can't provide it. Wiktionary or Universal Dependencies could (`docs/datasets.md`).
- **Several forms fit the same description**, such as two plurals of one word. Only the first counts as right.
- The English file has 399,575 words, many of them rare. A selection by how common they are would need a list of frequencies.
