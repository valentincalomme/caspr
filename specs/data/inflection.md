---
id: INFLECTION
built: yes
code: src/caspr/data/inflection.py
thesis: none
needed for: B, D
---
# Forms of words

## Purpose
Reads UniMorph in English, Dutch, French and German: words with their other forms. Dutch and French plurals come from Universal Dependencies, because UniMorph has no nouns there. The gender of nouns does too, in Dutch, French, German, Spanish and Hindi (Valentin, 27 December 2026). The task is to write a form that is described by its properties, such as the plural.

## Promises
- **INFLECTION-1** A record is one word, and each of its forms is a text with properties, such as `number:plural` and `word_class:noun`. All forms of a word are in the same split.
- **INFLECTION-2** A task that expects properties gets the first form that has them all. For the German plural that is the nominative.
- **INFLECTION-3** What we have no name for, such as the French "en parlant", is left out of the properties. The form stays.
- **INFLECTION-4** A noun from a treebank occurs there in the singular and in the plural. Its plural is the form that occurs most.
- **INFLECTION-5** Typing errors, abbreviations, diminutives such as `vriendjes`, and nouns that the treebank writes in parts (`oorlog_monument`) are left out.
- **INFLECTION-6** A form of a verb has its mood, tense, person and number. Without a mood in the file, it is indicative.
- **INFLECTION-7** A form that holds for several persons or numbers is given for each of them: "walked" for all six, and the Dutch "maken" for the three of the plural.
- **INFLECTION-8** The two simple past tenses of French have names of their own, `tense:imperfect` and `tense:past_historic`.
- **INFLECTION-9** A noun has the gender that it has in at least 90% of its places in a treebank, and is left out if no gender reaches that. What INFLECTION-5 leaves out, is left out here too.

## Not included
- Wiktionary. Valentin approved both sources (27 December 2026). It has more nouns, but the treebanks were already here, and give 1,208 Dutch and 2,668 French ones that people really use.
- Which form a word is, as a question.

- Some verbs that everybody uses: "be", "zijn", "gaan", "komen", "lopen", "être", "faire" and "sein" are not in UniMorph.
- The English present for the other persons. UniMorph only has "walks", and names "walk" as the base form.
- Tenses of two words, such as "he has walked".

## Open questions
- **Nouns with two genders,** such as the German "See". They are left out if both are common. The 90% is a proposal: with 100%, one mistake in the treebank would remove "Jahr" and "man".
- **Errors in the treebanks** that are not marked as such, for example `patiënt` with `patienten`, and `mètre` with `m`. We saw about a dozen by looking for plurals that begin differently.
- **Several forms fit the same description**, such as two plurals of one word. Only the first counts as right.
- The English file has 399,575 words, many of them rare. A selection by how common they are would need a list of frequencies.
