# GalaxySSL

GalaxySSL is a local research project for studying self-supervised representation learning on galaxy morphology images. It uses Galaxy10 DECaLS to compare supervised baselines against SimCLR-pretrained encoders under limited-label fine-tuning.

The central question is:

> Can self-supervised pretraining learn morphology-aware galaxy representations that improve downstream classification and retrieval when labeled examples are limited?

![Galaxy10 DECaLS morphology samples](docs/assets/galaxy10_samples.jpg)

## Research Scope

GalaxySSL is designed as a compact experimental pipeline, not a production classifier. The repository supports:

- supervised baseline training from scratch
- SimCLR self-supervised pretraining without labels
- ResNet and compact Vision Transformer encoder families
- fine-tuning with configurable label fractions
- frozen-encoder linear probing
- label-efficiency comparison
- embedding visualization with UMAP or t-SNE
- nearest-neighbor morphology retrieval
- image or folder inference from trained checkpoints

The project trains locally only. No cloud jobs are used, and model weights are initialized with `weights=None`.

## Repository Layout

```text
.
|-- data/
|   |-- Galaxy10_DECals.h5      # local dataset, ignored by git
|   `-- README.md
|-- docs/
|   |-- assets/
|   |   |-- galaxy10_samples.jpg
|   |   `-- research_pipeline.svg
|   |-- EXPERIMENT_PROTOCOL.md
|   `-- RESULTS_TEMPLATE.md
|-- train.py                    # training, evaluation, inference, analysis
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Dataset

Place the dataset at:

```text
data/Galaxy10_DECals.h5
```

Expected HDF5 keys:

- `images`: RGB images with shape `(17736, 256, 256, 3)`
- `ans`: integer morphology labels with 10 classes

The dataset file is intentionally excluded from git because it is large.

Generate a dataset and split summary:

```powershell
python train.py dataset-info --amp
```

This writes:

```text
outputs/metrics/dataset_info.json
```

## Installation

```powershell
python -m pip install -r requirements.txt
```

Verify CUDA and dataset loading:

```powershell
python train.py dry-run --batch-size 8 --image-size 64 --max-train-samples 16 --max-eval-samples 16 --preload-debug-splits --amp
```

## Experimental Design

![GalaxySSL research pipeline](docs/assets/research_pipeline.svg)

Recommended label fractions:

- `0.1`: limited-label setting
- `0.25`: moderate-label setting
- `1.0`: full-label setting

Recommended comparisons:

| Experiment | Encoder Initialization | Encoder During Training | Labels |
| --- | --- | --- | --- |
| Supervised baseline | Random | Trainable | 10%, 25%, 100% |
| SimCLR linear probe | SimCLR | Frozen | 10%, 25%, 100% |
| SimCLR fine-tune | SimCLR | Trainable | 10%, 25%, 100% |

Recommended encoder families:

| Model | Description | Notes |
| --- | --- | --- |
| `resnet18` | Convolutional baseline | Default and fastest baseline |
| `resnet34` | Deeper convolutional baseline | Useful capacity ablation |
| `compact_vit` | Local Vision Transformer | No pretrained weights, configurable patch size/depth/heads |

Primary metrics:

- test accuracy
- macro F1
- weighted F1
- label-efficiency gap between baseline and SimCLR runs

Qualitative analyses:

- UMAP or t-SNE embedding plots
- nearest-neighbor retrieval grids

See [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) for the full protocol.

## Training Defaults

The script is GPU-first:

- `--device cuda`
- `--image-size 128`
- `--batch-size 32`
- `--workers 0`
- pinned memory enabled for CUDA

Regularization defaults are selected to reduce overfitting:

- strong crop, flip, rotation, color, and random-erasing augmentation
- dropout `0.3`
- label smoothing `0.05`
- mixup `0.2`
- weight decay `1e-3`
- cosine learning-rate schedule with `--min-lr 1e-5`
- early stopping patience `8`

Transformer-specific controls:

- `--model compact_vit`
- `--patch-size 16`
- `--vit-dim 192`
- `--vit-depth 6`
- `--vit-heads 6`
- `--vit-mlp-ratio 4.0`
- `--vit-dropout 0.1`

## Reproducible Pipeline

Run commands one at a time.

### 1. Supervised Baselines

```powershell
python train.py supervised --epochs 60 --label-frac 0.1 --balanced --amp --tta
python train.py supervised --epochs 60 --label-frac 0.25 --balanced --amp --tta
python train.py supervised --epochs 80 --label-frac 1.0 --amp --tta
```

Transformer baseline:

```powershell
python train.py supervised --model compact_vit --epochs 80 --label-frac 1.0 --batch-size 32 --amp --tta
```

### 2. SimCLR Pretraining

```powershell
python train.py simclr --epochs 100 --batch-size 64 --amp
```

Transformer SimCLR pretraining:

```powershell
python train.py simclr --model compact_vit --epochs 150 --batch-size 64 --amp
```

### 3. Linear Probes

```powershell
python train.py finetune --epochs 40 --label-frac 0.1 --freeze-encoder --balanced --amp --tta
python train.py finetune --epochs 40 --label-frac 0.25 --freeze-encoder --balanced --amp --tta
python train.py finetune --epochs 60 --label-frac 1.0 --freeze-encoder --amp --tta
```

Transformer linear probe:

```powershell
python train.py finetune --model compact_vit --epochs 60 --label-frac 0.1 --freeze-encoder --balanced --amp --tta
```

### 4. SimCLR Fine-Tuning

```powershell
python train.py finetune --epochs 60 --label-frac 0.1 --balanced --amp --tta
python train.py finetune --epochs 60 --label-frac 0.25 --balanced --amp --tta
python train.py finetune --epochs 80 --label-frac 1.0 --amp --tta
```

Transformer fine-tuning:

```powershell
python train.py finetune --model compact_vit --epochs 80 --label-frac 0.1 --balanced --amp --tta
python train.py finetune --model compact_vit --epochs 100 --label-frac 1.0 --amp --tta
```

### 5. Compare Results

```powershell
python train.py compare
```

The comparison file includes validation accuracy, test accuracy, macro F1, and weighted F1:

```text
outputs/metrics/comparison.csv
```

## Representation Analysis

Create a 2D embedding visualization:

```powershell
python train.py embed --model-checkpoint outputs/checkpoints/finetune_frac_1.pt
```

Create a nearest-neighbor retrieval figure:

```powershell
python train.py neighbors --model-checkpoint outputs/checkpoints/finetune_frac_1.pt
```

## Inference

Single image:

```powershell
python train.py infer --model-checkpoint outputs/checkpoints/finetune_frac_1.pt --input path\to\galaxy.jpg --amp --tta
```

For transformer checkpoints, model configuration is read from the checkpoint metadata:

```powershell
python train.py infer --model-checkpoint outputs/checkpoints/finetune_compact_vit_frac_1.pt --input path\to\galaxy.jpg --amp --tta
```

Folder:

```powershell
python train.py infer --model-checkpoint outputs/checkpoints/finetune_frac_1.pt --input path\to\images --output outputs/inference/predictions.csv --amp --tta
```

The inference CSV includes the predicted class, confidence, and top-k class probabilities.

## Outputs

Generated artifacts are written under `outputs/`:

- `outputs/checkpoints/`: model checkpoints
- `outputs/metrics/`: JSON and CSV metrics
- `outputs/splits/`: train, validation, and test split indices
- `outputs/embeddings/`: saved embedding arrays
- `outputs/figures/`: embedding and retrieval figures
- `outputs/inference/`: inference CSV files

Each classification metrics JSON includes run arguments, class names, training history, and final test metrics.

## Reporting Results

Use [docs/RESULTS_TEMPLATE.md](docs/RESULTS_TEMPLATE.md) to summarize completed experiments. Do not invent numbers. Report only values produced by `outputs/metrics/*.json` and `outputs/metrics/comparison.csv`.

## Limitations

- Galaxy10 labels are hard class labels; real galaxy morphology is often ambiguous or multi-label.
- Results depend on local GPU hardware, random seed, and training budget.
- The dataset is small enough for rapid experimentation, but conclusions should be treated as exploratory.
- External image inference assumes images are visually similar to the Galaxy10 DECaLS image distribution.
