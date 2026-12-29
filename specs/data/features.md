---
id: FEATURES
built: yes
code: src/caspr/data/features.py
thesis: 3.1.4 Where Features Come From
needed for: A, C, D
---
# Where features come from

## Purpose
Looks up what is known about a token, and declares it on every token of a request. The versions that experiment A compares only differ in the source that is passed in.

## Promises

**Sources**
- **FEATURES-1** Features are read from a TOML file, so a new token, role, key or value needs no change to the code.
- **FEATURES-2** A file with an unknown field, a role that is missing, or a token that points to itself is an error.
- **FEATURES-3** With None as the source, a request stays exactly as it was. That is the version without features.
- **FEATURES-4** Shuffled features give every token the features of another token with the same key, and no two tokens get those of the same one.
- **FEATURES-5** The same seed always gives the same shuffle, whatever the order in the file.
- **FEATURES-6** Shuffling is an error for a key with one token only, because there is nothing to swap with.

**What is known by default** (asked by Valentin, 25 December 2026)
- **FEATURES-12** If no source is passed, the features in `src/caspr/data/known/` are declared. Every TOML file in that folder is read, so adding a file is enough.
- **FEATURES-13** Another source takes the place of the defaults completely.
- **FEATURES-14** Two sources can be combined with `defaults | own`. A token that is in both gets the features of the second one only.
- **FEATURES-15** A token that is described in two files of one source is an error.
- **FEATURES-16** A character that never occurred in training can be used, and what is known about it is found if training met that, such as the letter without its accent.
- **FEATURES-17** The defaults for characters agree with the Unicode standard on case and accents.
- **FEATURES-19** In a file, a feature that is only a text has the role `has_property`: `"character:a" = ["sound:vowel"]`.
- **FEATURES-18** The defaults can be shuffled as they are.

**Declaring them on a request**
- **FEATURES-7** The input, the task and the candidates all get their features, next to those that were already there.
- **FEATURES-8** Features of features are declared up to the given number of levels, so tokens that point to each other are no problem.
- **FEATURES-9** No token of the input has a feature, at any level, with the same key as a candidate.
- **FEATURES-10** Roles that a task asks about can be hidden, in the input, the task and the candidates, at every level.
- **FEATURES-21** A task can name keys that give its answer away, such as `concept`. No token of the input has a feature with such a key, at any level.
- **FEATURES-20** One token can be looked up as well, up to the same number of levels. No answer is hidden, because there is no task.
- **FEATURES-11** The answer of an example stays the right one.
- **FEATURES-22** Characters that are written already get the features that they have as candidates. So the model sees the same in training, where they are the right ones, as when it writes, where it chose them itself.

## Not included
- Characters of other scripts than Latin, and similarities between languages. They are only more lines in a file, and Valentin's choice.
- Which features a run of an experiment gets: `specs/experiments/configuration.md`, CONFIG-10. Nothing is declared there unless a file is named.
- Features of words. A word is a span that has to be found in the text first: `specs/data/words.md`.
- Features computed from the training data.

## Open questions
- **The defaults may be used in training and test, because they are simply known** (Valentin, 25 December 2026). That holds as long as nothing in them was counted in a dataset. How often a character occurs in Dutch, for example, belongs to the training data and not in these files.
- "y" is neither declared as a vowel nor as a consonant, since it can be both. Leave it like that?
- FEATURES-9 hides the whole key and not only the right answer, because what is missing would give the answer away. Is that too strict anywhere? In a task that produces characters, no character could say that it is the capital of another one.
- Shuffling can give a token features that are equal to its own, if two tokens are described in the same way. How often that happens has to be counted before experiment A.
