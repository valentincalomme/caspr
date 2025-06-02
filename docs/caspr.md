# CASPr

## Architecture & Components

Input is composed of 3 core elements:

- a "context" representing what the input represents

The context can represent many things: the expected language of the input, what was said previously (i.e. in a conversational setting), the type of input (i.e. is this a subtitle from a movie, is this a sentence out of a book, etc.), input-wide features such as the length, whereas this is complete input, whereas it's code for instance

- a sequence of tokens with, optionally, features
- a "goal" representing what we'd like to get out of the input

In most situations, the goal is generic, and it's
