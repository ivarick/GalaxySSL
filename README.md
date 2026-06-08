# GalaxySSL

GalaxySSL is a local, GPU-first computer vision project for learning galaxy morphology from `Galaxy10_DECals.h5`.

The project compares a supervised ResNet-18 baseline against a self-supervised SimCLR encoder that is fine-tuned with limited labels. It also includes embedding visualization, nearest-neighbor retrieval, and inference on external galaxy images.

## Highlights

- Local training only; no cloud jobs and no pretrained weight downloads.
- CUDA/GPU is the default execution target.
- Supervised baseline and SimCLR self-supervised pretraining.
- Label-efficient fine-tuning at configurable label fractions.
- Regularized training defaults for better validation performance.
- Inference mode for single images or image folders.
- Metrics, checkpoints, embeddings, and plots saved under `outputs/`.

## Project Layout

```text
.
├── data/
│   ├── Galaxy10_DECals.h5      # local dataset, not committed
│   └── README.md
├── train.py                    # training, evaluation, inference, analysis
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

Place the dataset at:

```text
data/Galaxy10_DECals.h5
```

Expected H5 keys:

- `images`: RGB images with shape `(17736, 256, 256, 3)`
- `ans`: integer morphology labels with 10 classes

The dataset file is intentionally ignored by git because it is large and should stay local.

## Setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Check that CUDA is available and the dataset can be read:

```powershell
python train.py dry-run --batch-size 8 --image-size 64 --max-train-samples 16 --max-eval-samples 16 --preload-debug-splits --amp
```

## Training Defaults

The script is tuned for local GPU training:

- `--device cuda`
- `--image-size 128`
- `--batch-size 32`
- `--workers 0`
- pinned memory enabled for CUDA
- ResNet-18 initialized with `weights=None`

Regularization defaults:

- strong crop, flip, rotation, color, and random-erasing augmentation
- dropout `0.3`
- label smoothing `0.05`
- mixup `0.2`
- weight decay `1e-3`
- cosine LR scheduler with `--min-lr 1e-5`
- early stopping patience `8`

## Recommended Pipeline

Run commands one at a time.

### 1. Supervised Baselines

```powershell
python train.py supervised --epochs 60 --label-frac 0.1 --balanced --amp --tta
python train.py supervised --epochs 60 --label-frac 0.25 --balanced --amp --tta
python train.py supervised --epochs 80 --label-frac 1.0 --amp --tta
```

### 2. SimCLR Pretraining

```powershell
python train.py simclr --epochs 100 --batch-size 64 --amp
```

### 3. Fine-Tuning

```powershell
python train.py finetune --epochs 60 --label-frac 0.1 --balanced --amp --tta
python train.py finetune --epochs 60 --label-frac 0.25 --balanced --amp --tta
python train.py finetune --epochs 80 --label-frac 1.0 --amp --tta
```

### 4. Linear Probe

Use this to evaluate representation quality with the encoder frozen:

```powershell
python train.py finetune --epochs 40 --label-frac 0.1 --freeze-encoder --balanced --amp --tta
```

### 5. Compare Runs

```powershell
python train.py compare
```

## Analysis Outputs

Create a 2D embedding plot:

```powershell
python train.py embed --model-checkpoint outputs/checkpoints/finetune_frac_1.pt
```

Create a nearest-neighbor retrieval figure:

```powershell
python train.py neighbors --model-checkpoint outputs/checkpoints/finetune_frac_1.pt
```

## Inference

Run inference on a single image:

```powershell
python train.py infer --model-checkpoint outputs/checkpoints/finetune_frac_1.pt --input path\to\galaxy.jpg --amp --tta
```

Run inference on a folder:

```powershell
python train.py infer --model-checkpoint outputs/checkpoints/finetune_frac_1.pt --input path\to\images --output outputs/inference/predictions.csv --amp --tta
```

The inference CSV includes the predicted class, confidence, and top-k class probabilities.

## Useful Controls

- `--resume outputs/checkpoints/<run>_last.pt`: resume an interrupted run.
- `--eval-every 5`: validate less often.
- `--patience 3`: stop after 3 validation checks without improvement.
- `--balanced`: use balanced class sampling.
- `--aug light`: reduce augmentation strength.
- `--mixup-alpha 0`: disable mixup.
- `--label-smoothing 0`: disable label smoothing.
- `--scheduler none`: disable cosine scheduling.
- `--device cpu`: force CPU only for debugging.

## Outputs

Generated artifacts are written to `outputs/`:

- `outputs/checkpoints/`: model checkpoints
- `outputs/metrics/`: JSON and CSV metrics
- `outputs/splits/`: train, validation, and test splits
- `outputs/embeddings/`: saved embedding arrays
- `outputs/figures/`: UMAP or t-SNE and retrieval figures
- `outputs/inference/`: prediction CSV files

These files are ignored by git.

## Notes

Do not invent results. Use the generated metrics files to report accuracy, compare label fractions, and evaluate whether SimCLR improves label efficiency.
