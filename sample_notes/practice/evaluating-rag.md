---
tags: [rag, evaluation]
---
# Evaluating RAG

Measure retrieval and generation separately. Otherwise a bad answer does not tell you which part to fix.

## Retrieval metrics

- **Hit rate@k:** the share of questions with at least one correct source in the top k results.
- **Mean reciprocal rank (MRR):** the average of 1 / rank of the first correct result. A correct result in second place scores 0.5, and a question with no correct result scores 0.

Hit rate shows whether the source was found. MRR shows how near the top it was.

## Answer quality

Faithfulness asks whether every claim in the answer is supported by the retrieved text. An answer can be true but unfaithful if the model used its own memory.

A language model can act as judge, but it tends to prefer longer answers and is sensitive to answer order. Check a sample of its grades against human grades.

## Unanswerable questions

Include questions the documents do not cover. Without them, you cannot tell whether the system admits that it does not know or makes something up. Also count answerable questions that were wrongly refused.
