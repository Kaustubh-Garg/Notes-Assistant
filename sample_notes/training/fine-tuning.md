---
tags: [training]
---
# Fine-tuning

Fine-tuning continues training a pretrained model on a smaller, task-specific dataset.

## LoRA

LoRA freezes the original weights and trains two small low-rank matrices whose product is added to them. Often fewer than 1 percent of the parameters are trained. The result is a small adapter file that can be swapped or merged into the base model.

## QLoRA

QLoRA applies LoRA on top of a base model stored in 4-bit precision. This cuts memory enough to fine-tune large models on a single GPU. See [[quantization]].

## Catastrophic forgetting

A model trained hard on a narrow dataset can lose abilities it had before. A lower learning rate, fewer epochs and mixing in general examples all help.

## Fine-tuning or RAG

Fine-tuning is good for teaching behaviour, such as tone or a fixed output format. It is a poor way to add facts, because the model may still make them up and cannot cite a source. For facts, use [[rag-overview]].
