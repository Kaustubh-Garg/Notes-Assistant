---
tags: [rag, search]
---
# Hybrid Search

Hybrid search combines keyword search with vector search, because they fail in different ways.

## BM25

BM25 is a keyword ranking function. It scores a document higher when it contains the query words often, and gives rare words more weight. Two parameters shape it: `k1` controls how quickly repeated words stop adding to the score, and `b` controls how strongly long documents are penalized.

BM25 is good at exact terms such as error codes. It misses synonyms, so a search for "car" will not find "automobile".

## Reciprocal rank fusion

BM25 scores and cosine similarities are on different scales, so adding them directly makes little sense. Reciprocal rank fusion (RRF) uses only the rank in each list:

`score = sum of 1 / (k + rank)`

The constant k is usually 60. It stops the first result of a single list from dominating. A document that ranks well in both lists rises to the top.

## Reranking

A cross-encoder reads the question and one document together and scores the pair. It is more accurate than comparing two separate embeddings but much slower, so it is normally applied only to the top 20 to 100 results.
