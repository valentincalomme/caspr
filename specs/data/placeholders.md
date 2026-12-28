---
id: PLACEHOLDERS
built: yes
code: src/caspr/data/placeholders.py
thesis: 3.3.3 Placeholders
needed for: E, S8
---
# Placeholders and templates

## Purpose
A placeholder is a span without characters: "a [means concept:animal] runs" has one where a word would be. This part puts placeholders in the place of words, for training on redacted text, and reads templates and fills them in. Everything is done to records, before any task is asked, so tasks and the model don't change.

## Promises

**What a placeholder is**
- **PLACEHOLDERS-1** A placeholder is one token without characters, whatever its length: `segment:word`, the token of any word, with what is known about it as features. It covers at least one position (Settled, `docs/research.md`, 3.5).
- **PLACEHOLDERS-2** The rest of the text keeps its characters, and goes on where the placeholder ends. A task that is asked of every word is asked of a placeholder once.
- **PLACEHOLDERS-3** If its type is the answer to a task, or gives that answer away, the type is hidden. Its length is then drawn as if the type was not known, because a length says something about the type.

**Taking words out of a text**
- **PLACEHOLDERS-4** Stretches with a label, such as the slots of a request, are replaced in one of four ways: by a `typed` placeholder that says what the label is, by a `generic` one that says nothing, by nothing (`removed`), or by other words with the same label (`replaced`).
- **PLACEHOLDERS-5** Labels move along with the text. A label is dropped if its words are gone, or if it began or ended inside something that was replaced. Of two stretches that overlap, the first and longest is replaced.
- **PLACEHOLDERS-6** Within a record, the same words with the same label get the same replacement, with the same length. So the second "mary" is still the first one.
- **PLACEHOLDERS-7** Every word is replaced with a chance of `share`, everywhere in the record, and otherwise stays as it was. In every round of training, others are replaced.
- **PLACEHOLDERS-8** Only training texts are changed. Development and test are real text, and the same as without this step. So are the records that a task trains on, apart from those of which nothing is left once words were removed.

**Lengths** (Settled, `docs/research.md`, 3.5)
- **PLACEHOLDERS-9** The length of a placeholder is that of a random stretch with the same label in the training records, and every round draws a new one. For a generic placeholder, it can be a stretch with any label. Where one value is needed, it is the average.

**Templates**
- **PLACEHOLDERS-10** A template is written as in the thesis: what stands between brackets are the features of a placeholder, with their roles, and `[]` is a generic one. It is a text like any other, with its own labels, and a new length for its placeholders in every round.
- **PLACEHOLDERS-11** A template can be filled in with words, given by what the placeholder says. The same placeholder gets the same word everywhere in a record, so "a [means concept:animal] runs" and "a [means concept:animal] moves" are about one animal. Words that aren't given are an error.

## Not included
- **Any claim about privacy.** What is left of the text, or the type itself, can still say who it is about. This is about learning from redacted text, and not about how to redact it.
- Finding what has to be redacted. That takes labels.
- Which data experiment E and showcase S8 use: `docs/experiments.md`.
- Taking words out for tasks that write a text or rank segments. No experiment needs it.
- Changing characters, as self-supervised tasks do (`specs/data/prepare.md`), in a text with placeholders.

## Open questions
- **Two placeholders that say the same.** The model isn't told whether they are the same word. Characters would show that, and two placeholders of type animal don't. Nor can a template ask for two different animals. A number as one more feature would solve both, and is one more thing to learn.
- **E4 compares typed with generic placeholders for entity tagging,** and for that task the type is the answer. So by PLACEHOLDERS-3 the two are the same. Either the type may be known there, and then the model can copy it, or typed means something else than the label, such as `concept:human`.
- **Is a placeholder for several words still `segment:word`?** Built that way, because there is one token for all of them. "new york" has two words, and its placeholder is one.
- **How large is the share?** BERT hid 80% of the chosen words. For text that was redacted for good, it is everything. The settings say it, and there is no default.
