# SimCLR Self-Supervised Learning on STL-10

This repo explores contrastive self-supervised pretraining (SimCLR) on the STL-10 dataset, and compares the quality of the learned representations against a fully supervised baseline.

## Dataset

STL-10 is used for both the unlabeled pretraining phase and the labeled evaluation phase. The labeled training set is perfectly balanced across all 10 classes (500 images each):

![Class Distribution](assets/class_distribution.png)

## Data Augmentation

SimCLR relies on generating two differently augmented "views" of the same image and pulling their representations together in embedding space. The `TwoViewTransform` pipeline (random crop, flip, color jitter, blur, etc.) produces two distinct augmented views per image:

![Two-View Augmentation Demo](assets/two_view_transform_demo.png)

## Pretraining Progress

The SimCLR encoder is trained with the NT-Xent contrastive loss. Below are the training loss, alignment, uniformity, and learning rate schedule over the final epochs of pretraining:

![SimCLR Training Progress](assets/simclr_training_progress.png)

- **Loss** — the NT-Xent contrastive loss, trending downward as positive pairs are pulled closer together.
- **Alignment** — measures how close positive pairs (two views of the same image) are in embedding space; lower is better.
- **Uniformity** — measures how well embeddings are spread across the hypersphere; more negative indicates better spread.
- **Learning Rate** — the cosine-decayed learning rate schedule used during pretraining.

## Learned Representations (t-SNE)

Interactive t-SNE projections of the embedding space are included for both the SimCLR encoder and the supervised baseline:

- [`assets/simclr_tsne_interactive.html`](assets/simclr_tsne_interactive.html) — t-SNE of SimCLR-learned embeddings, colored by class
- [`assets/supervised_tsne_interactive.html`](assets/supervised_tsne_interactive.html) — t-SNE of supervised model embeddings, colored by class

Open these HTML files locally (or via GitHub Pages) to explore the embedding clusters interactively.

## SimCLR vs. Supervised Baseline

To evaluate representation quality, a linear probe is trained on top of the frozen SimCLR encoder and compared against a fully supervised ResNet-18, across varying amounts of labeled training data:

![SimCLR vs Supervised Comparison](assets/simclr_vs_supervised_comparison.png)

| Labeled Data | SimCLR + Linear Probe | Supervised ResNet-18 |
|---|---|---|
| 1%   | 15.49% | 20.27% |
| 10%  | 25.56% | 35.31% |
| 100% | 31.12% | 59.62% |

As expected, the supervised baseline outperforms the linear-probe SimCLR model at every label fraction in this run, though the gap narrows somewhat in the low-label regime — illustrating the core motivation for self-supervised pretraining: squeezing more value out of limited labeled data.

## Repo Structure

```
.
├── README.md
└── assets/
    ├── class_distribution.png
    ├── two_view_transform_demo.png
    ├── simclr_training_progress.png
    ├── simclr_vs_supervised_comparison.png
    ├── simclr_tsne_interactive.html
    └── supervised_tsne_interactive.html
```
