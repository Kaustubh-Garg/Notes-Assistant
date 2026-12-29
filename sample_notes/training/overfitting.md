---
tags: [training, foundations]
---
# Overfitting

A model overfits when it memorizes its training data and performs worse on new data.

## How to spot it

Training loss keeps falling while validation loss stops improving and starts to rise. The gap between the two is the warning sign. If both losses stay high, the model is underfitting instead.

## Remedies

- **More data**, or data augmentation, is usually the most reliable fix.
- **Early stopping** ends training when validation loss has not improved for a set number of epochs, called the patience.
- **Dropout** randomly switches off a share of the neurons during training. It is turned off at inference.
- **Weight decay** penalizes large weights and favours simpler solutions.

## Data leakage

Leakage happens when information from the test set reaches training, for example by scaling the data before splitting it. Scores then look excellent but collapse in production. Split first, then fit every preprocessing step on the training set only.
