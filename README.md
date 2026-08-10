# SimCLR Self-Supervised Learning on STL-10

This repo explores contrastive self-supervised pretraining (SimCLR) on the STL-10 dataset, and compares the quality of the learned representations against a fully supervised baseline.

## Executive Summary

**SimCLR + Linear Probe vs. Supervised ResNet-18 (STL-10 test accuracy):**
*   **1% labeled data:** SimCLR (15.49%) trails Supervised (20.27%).
*   **10% labeled data:** SimCLR (25.56%) trails Supervised (35.31%).
*   **100% labeled data:** SimCLR (31.12%) trails Supervised (59.62%).

The supervised baseline outperforms the linear-probe SimCLR model at every label fraction in this run, though the gap narrows somewhat in the low-label regime — illustrating the core motivation for self-supervised pretraining: squeezing more value out of limited labeled data.

## Key Visualizations

These plots provide a concise overview of the dataset, the SimCLR augmentation pipeline, pretraining dynamics, and the final comparison against a supervised baseline.

### Class Distribution in STL-10 Labeled Training Set

![Class Distribution in STL-10 Labeled Training Set](assets/class_distribution.png)

*The labeled training set is perfectly balanced across all 10 classes, with 500 images per class.*

### Demonstration of Two-View Transform (Data Augmentation)

![Demonstration of Two-View Transform](assets/two_view_transform_demo.png)

*SimCLR generates two differently augmented "views" of each image (random crop, flip, color jitter, blur) and pulls their representations together during contrastive pretraining.*

### SimCLR Pretraining Progress

![SimCLR Pretraining Progress](assets/simclr_training_progress.png)

*Training loss, alignment, uniformity, and learning rate over the final epochs of SimCLR pretraining. Loss trends downward as positive pairs are pulled closer together; alignment measures closeness of positive pairs (lower is better), and uniformity measures spread across the embedding hypersphere (more negative is better).*

### SimCLR vs. Supervised Baseline on STL-10

![SimCLR vs. Supervised Baseline on STL-10](assets/simclr_vs_supervised_comparison.png)

*This bar chart compares linear-probe test accuracy on top of frozen SimCLR embeddings against a fully supervised ResNet-18, across 1%, 10%, and 100% of labeled training data.*

## Interactive t-SNE Visualizations

Interactive t-SNE projections of the embedding space are included for both the SimCLR encoder and the supervised baseline:

-   [`assets/simclr_tsne_interactive.html`](assets/simclr_tsne_interactive.html) — t-SNE of SimCLR-learned embeddings, colored by class
-   [`assets/supervised_tsne_interactive.html`](assets/supervised_tsne_interactive.html) — t-SNE of supervised model embeddings, colored by class

Open these HTML files locally (or via GitHub Pages) to explore the embedding clusters interactively.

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
