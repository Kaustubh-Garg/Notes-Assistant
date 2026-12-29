---
tags: [rag, chunking]
---
# Chunking

Chunking splits documents into pieces small enough to search and to fit in a prompt.

## Choosing a size

Small chunks match precise questions but may lose the surrounding context. Large chunks keep context but mix topics, which makes their embedding vague. A range of 200 to 500 tokens is a common starting point, to be tuned with an evaluation set.

## Strategies

- **Fixed size:** cut every N tokens. Simple, but it can cut a sentence in half.
- **Structure-aware:** split on headings and paragraphs, so each chunk stays on one topic.
- **Semantic:** split where the embedding of neighbouring sentences changes sharply. It costs extra embedding calls.

## Overlap

Overlap repeats the end of one chunk at the start of the next, often 10 to 20 percent of its length. It protects ideas that cross a boundary, but it stores duplicate text and can fill the results with near-identical chunks.
