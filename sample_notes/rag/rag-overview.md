---
tags: [rag]
---
# Retrieval-Augmented Generation

RAG gives a language model relevant documents at question time, so it can answer from them instead of relying on memory.

## Pipeline

1. Split the documents into chunks.
2. Embed each chunk and store the vectors.
3. Embed the question and find the closest chunks.
4. Put those chunks in the prompt and ask the model to answer from them.

## When to use it

RAG suits knowledge that changes often, is private, or needs a source. Updating it only means re-indexing documents. To change a model's style or output format, [[fine-tuning]] is usually the better tool.

## Common failures

- **Retrieval failure:** the right chunk was never found, so the model had no chance.
- **Generation failure:** the right chunk was in the prompt, but the model ignored or misread it.

Check retrieval first. A better prompt cannot fix a chunk that is missing.
