---
tags: [transformers, foundations]
---
# Attention

Attention lets each token gather information from other tokens. It is the core of the transformer. See [[tokenization]] for what a token is.

## Queries, keys and values

Each token is projected into a query, a key and a value. The query of one token is compared with the keys of the others using a dot product. A softmax turns the scores into weights, and the output is the weighted sum of the values.

```python
# scaled dot-product attention
weights = softmax(Q @ K.T / sqrt(d_k))
output = weights @ V
```

## Why divide by the square root of d_k

With large vectors, dot products grow large. The softmax then puts nearly all its weight on one token and its gradients become tiny. Dividing by the square root of the key dimension keeps the scores in a useful range.

## Multi-head attention

Several attention heads run in parallel, each with its own projections. Different heads can follow different relationships, such as grammar or nearby words.

## Cost

Every token is compared with every other token, so compute grows with the square of the sequence length. Doubling the input makes the attention step about four times as expensive.
