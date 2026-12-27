---
id: TOKEN
built: yes
code: src/caspr/core/tokens.py
thesis: 3.1.1 Keys, Values, and Features
needed for: all
---
# Tokens and features

## Purpose
The one building block. Letters, spans, tasks and labels are all tokens, and what is known about them are features.

## Promises
- **TOKEN-1** A token has a key and a value, and neither can be empty.
- **TOKEN-2** `Token("language:dutch")` is the same token as a text, as in the files. The first colon splits, so a value can hold colons without an escape: the character ":" is `character::`.
- **TOKEN-3** Tokens with the same key, value and features are equal, and can be used in sets and as dictionary keys.
- **TOKEN-4** The role of a feature is a token with the key `role`.
- **TOKEN-5** A polarity lies between -1 and 1, a weight is a finite number of 0 or more, and both are 1 unless declared.
- **TOKEN-6** In code a token can be written with its key as the name of the argument: `Token(language="dutch")`. It takes exactly one such pair (Valentin, 25 December 2026).
- **TOKEN-7** `Key("language")` is a token with only the key filled in, so `language("dutch")` gives the same token. Any text can be a key, except "features".
- **TOKEN-8** Features are a dictionary from roles to one token or several. Without a dictionary the role is `has_property`, as in the files. Only a feature with a polarity is wrapped in `Feature`. A weight stands beside the feature, `(feature, 0.8)`, because it says how much this token has of it and not what the feature is.
- **TOKEN-9** `has_property`, `is_a`, `part_of` and `similar_to` are methods that add one feature, and `feature` does so for any role. They return a new token. What a feature points to is a token, a text, or a key with its value. `polarity` and `weight` are always the numbers here.

## Not included
- A position. A token gets a start and an end when it is placed, see `specs/core/requests.md`.
- Which keys, values and roles exist. A schema comes when features are declared for real.
- Loops, such as Dutch and German that are similar to each other. A token holds its features, so a loop has to be cut off where features are declared, at one or two levels.

## Open questions
- A key with a colon in it can't be written as text, only with `Key`. Is an escape needed for that? No such key exists.
