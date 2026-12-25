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
- **TOKEN-2** `read_token("language:dutch")` reads a token as it is written in files. It splits at the first colon, so the character ":" can be a value.
- **TOKEN-3** Tokens with the same key, value and features are equal, and can be used in sets and as dictionary keys.
- **TOKEN-4** The role of a feature is a token with the key `role`.
- **TOKEN-5** A polarity lies between -1 and 1, a weight is a finite number of 0 or more, and both are 1 unless declared.
- **TOKEN-6** In code a token is written with its key as the name of the argument: `Token(language="dutch")`. It takes exactly one such pair (Valentin, 25 December 2026).
- **TOKEN-7** `Key("language")` is a token with only the key filled in, so `language("dutch")` gives the same token. Any text can be a key, except "features".
- **TOKEN-8** Features are a dictionary from roles to one token or several. Without a dictionary the role is `has_property`, as in the files. Only a feature with a polarity or a weight is wrapped in `Feature`.

## Not included
- A position. A token gets a start and an end when it is placed, see `specs/core/requests.md`.
- Which keys, values and roles exist. A schema comes when features are declared for real.
- Loops, such as Dutch and German that are similar to each other. A token holds its features, so a loop has to be cut off where features are declared, at one or two levels.

## Open questions
- None.
