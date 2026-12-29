---
tags: [inference, local-models]
---
# Quantization

Quantization stores model weights with fewer bits, so models need less memory and often run faster.

## Memory estimate

Memory for the weights is roughly the number of parameters times the bytes per parameter. A 7-billion-parameter model needs about 14 GB at 16-bit and about 3.5 GB at 4-bit. The context cache needs extra memory on top.

## Quality trade-off

8-bit is usually close to the original quality. 4-bit loses a little and is a popular choice for laptops. Below 4 bits, quality tends to fall quickly, and small models suffer more than large ones.

## GGUF

GGUF is the file format used by llama.cpp and Ollama. One file holds the weights, the tokenizer and the metadata. In a name such as `Q4_K_M`, the 4 is the approximate number of bits per weight.
