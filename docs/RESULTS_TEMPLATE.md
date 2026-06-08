# Results Template

Use this template after experiments finish.

## Dataset

- Dataset: Galaxy10 DECaLS
- Seed:
- Train / validation / test split:
- Image size:
- Hardware:

## Main Results

| Run | Label Fraction | Best Val Accuracy | Test Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 supervised baseline | 0.10 | | | | |
| ResNet-18 SimCLR linear probe | 0.10 | | | | |
| ResNet-18 SimCLR fine-tune | 0.10 | | | | |
| Compact ViT supervised baseline | 0.10 | | | | |
| Compact ViT SimCLR linear probe | 0.10 | | | | |
| Compact ViT SimCLR fine-tune | 0.10 | | | | |
| ResNet-18 supervised baseline | 0.25 | | | | |
| ResNet-18 SimCLR fine-tune | 0.25 | | | | |
| Compact ViT SimCLR fine-tune | 0.25 | | | | |
| ResNet-18 supervised baseline | 1.00 | | | | |
| ResNet-18 SimCLR fine-tune | 1.00 | | | | |
| Compact ViT supervised baseline | 1.00 | | | | |
| Compact ViT SimCLR fine-tune | 1.00 | | | | |

## Observations

- Did SimCLR improve low-label performance?
- Did full fine-tuning improve over linear probing?
- Did the compact Vision Transformer benefit more from SimCLR than supervised-only training?
- Which classes were most difficult?
- Did nearest-neighbor retrieval show morphology consistency?

## Figures

- Embedding plot:
- Retrieval figure:

## Notes

Document any deviations from the default protocol, including changed hyperparameters, interrupted runs, or hardware limitations.
