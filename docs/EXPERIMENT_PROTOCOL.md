# Experiment Protocol

This document defines the default GalaxySSL experiment protocol.

## Objective

Evaluate whether self-supervised SimCLR pretraining improves galaxy morphology classification when labeled data is limited.

The protocol also supports architecture ablations between convolutional encoders and compact transformer encoders.

## Hypotheses

1. SimCLR-pretrained models should outperform randomly initialized supervised baselines at low label fractions.
2. Linear probing should reveal whether the encoder has learned morphology-relevant representations before full fine-tuning.
3. Embedding neighborhoods should group visually similar galaxy morphologies more consistently after self-supervised pretraining.
4. Compact Vision Transformers may benefit more from self-supervised pretraining than from low-label supervised training from scratch.

## Dataset Split

The script creates one deterministic stratified split per seed:

- train: 70%
- validation: 15%
- test: 15%

Default seed:

```text
42
```

The split indices are saved under:

```text
outputs/splits/
```

## Experiments

Run the following experiment families for each label fraction:

- supervised baseline from random initialization
- SimCLR frozen linear probe
- SimCLR fine-tuning

Run these families for each selected encoder:

- `resnet18`
- `resnet34` when a deeper convolutional baseline is needed
- `compact_vit` for a local Vision Transformer ablation

Recommended label fractions:

```text
0.1, 0.25, 1.0
```

## Evaluation Metrics

Report:

- model family
- best validation accuracy
- test accuracy
- macro F1
- weighted F1

Macro F1 is important because Galaxy10 classes are not perfectly balanced.

## Representation Diagnostics

Use two qualitative diagnostics:

1. Embedding visualization with UMAP or t-SNE.
2. Nearest-neighbor retrieval from encoder embeddings.

The retrieval figure should be interpreted visually: query galaxies should retrieve morphologically similar neighbors.

## Reporting Rules

- Do not report guessed or expected metrics.
- Report the random seed and label fraction for every run.
- Report the encoder architecture for every run.
- Prefer comparing runs generated from the same split seed.
- Keep failed or interrupted runs out of final tables unless explicitly discussed.
