---
tags: [embeddings, search]
---
# Embeddings

An embedding is a list of numbers that represents the meaning of a text. Texts with similar meaning get vectors that point in similar directions.

## Cosine similarity

Cosine similarity measures the angle between two vectors and ignores their length. It ranges from -1 to 1. If the vectors are normalized to length 1, cosine similarity equals the dot product.

## Task prefixes

Some embedding models expect a short prefix that says how the text will be used. The nomic-embed-text model uses `search_document: ` for stored text and `search_query: ` for questions. Leaving the prefixes out still runs without an error, but retrieval quality can drop.

## Limits

- Vectors from two different models cannot be compared. Changing the model means embedding everything again.
- Embeddings are weak at exact strings such as error codes, product IDs and rare names. See [[hybrid-search]].
- One vector for a very long text blurs its topics together. See [[chunking]].
