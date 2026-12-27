---
id: INFLECTION
built: yes
code: src/caspr/data/inflection.py
thesis: none
needed for: B, D
---
# Forms of words

## Purpose
Reads UniMorph in English, Dutch, French and German: words with their other forms. Dutch and French plurals come from Universal Dependencies, because UniMorph has no nouns there. The task is to write a form that is described by its properties, such as the plural.

## Promises
- **INFLECTION-1** A record is one word, and each of its forms is a text with properties, such as `number:plural` and `word_class:noun`. All forms of a word are in the same split.
- **INFLECTION-2** A task that expects properties gets the first form that has them all. For the German plural that is the nominative.
- **INFLECTION-3** What we have no name for, such as the French subjunctive, is left out of the properties. The form stays.
- **INFLECTION-4** A noun from a treebank occurs there in the singular and in the plural. Its plural is the form that occurs most.
- **INFLECTION-5** Typing errors, abbreviations, diminutives such as `vriendjes`, and nouns that the treebank writes in parts (`oorlog_monument`) are left out.

## Not included
- Wiktionary. Valentin approved both sources (27 December 2026). It has more nouns, but the treebanks were already here, and give 1,208 Dutch and 2,668 French ones that people really use.
- Which form a word is, as a question.

## Open questions
- **Errors in the treebanks** that are not marked as such, for example `patiënt` with `patienten`, and `mètre` with `m`. We saw about a dozen by looking for plurals that begin differently.
- **Several forms fit the same description**, such as two plurals of one word. Only the first counts as right.
- The English file has 399,575 words, many of them rare. A selection by how common they are would need a list of frequencies.
