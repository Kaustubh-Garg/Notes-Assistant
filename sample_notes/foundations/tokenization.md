---
tags: [nlp, foundations]
---
# Tokenization

A language model does not read characters or words. It reads tokens, which are integer IDs for pieces of text.

## Byte-pair encoding

Byte-pair encoding (BPE) starts from single bytes or characters. It repeatedly merges the most frequent adjacent pair into a new token until the vocabulary reaches a chosen size. Common words end up as one token, while rare words are split into several.

## Why it matters

- Context limits and API prices are counted in tokens, not words.
- A rough rule for English is 4 characters per token. Code and many other languages use more tokens for the same length of text.
- Models struggle to count letters in a word because they never see the letters separately.

## Special tokens

Special tokens mark structure, such as the end of a text or the start of a user message. Using the wrong chat template puts these in the wrong place and quietly makes answers worse.
