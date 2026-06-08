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
| Supervised baseline | 0.10 | | | | |
| SimCLR linear probe | 0.10 | | | | |
| SimCLR fine-tune | 0.10 | | | | |
| Supervised baseline | 0.25 | | | | |
| SimCLR linear probe | 0.25 | | | | |
| SimCLR fine-tune | 0.25 | | | | |
| Supervised baseline | 1.00 | | | | |
| SimCLR linear probe | 1.00 | | | | |
| SimCLR fine-tune | 1.00 | | | | |

## Observations

- Did SimCLR improve low-label performance?
- Did full fine-tuning improve over linear probing?
- Which classes were most difficult?
- Did nearest-neighbor retrieval show morphology consistency?

## Figures

- Embedding plot:
- Retrieval figure:

## Notes

Document any deviations from the default protocol, including changed hyperparameters, interrupted runs, or hardware limitations.
