---
id: TOKEN
status: proposed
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
- **TOKEN-2** `Token.of("language:dutch")` splits at the first colon, so the character ":" can be a value.
- **TOKEN-3** Tokens with the same key, value and features are equal, and can be used in sets and as dictionary keys.
- **TOKEN-4** The role of a feature is a token with the key `role`.
- **TOKEN-5** A polarity lies between -1 and 1, a weight is a finite number of 0 or more, and both are 1 unless declared.

## Not included
- A position. A token gets a start and an end when it is placed, see `specs/core/requests.md`.
- Which keys, values and roles exist. A schema comes when features are declared for real.
- Loops, such as Dutch and German that are similar to each other. A token holds its features, so a loop has to be cut off where features are declared, at one or two levels.

## Open questions
- None.
