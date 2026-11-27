# Contrastive Learning with Hard-Negative Mining (SimCLR on STL-10)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-STL--10-6a4ce2)
![Method](https://img.shields.io/badge/Method-SimCLR%20%2B%20hard%20negatives-00b894)

A from-scratch PyTorch implementation of **SimCLR** self-supervised pretraining, with a custom **hard-negative-weighted NT-Xent loss**. The model learns image representations from **100,000 unlabeled STL-10 images**. Representation quality is then measured with a frozen-encoder linear probe against a supervised ResNet-18 trained from scratch, at 1%, 10% and 100% of the labels.

<p align="center">
  <img src="assets/label_efficiency.png" width="820" alt="Test accuracy vs fraction of labeled data for SimCLR and supervised baselines">
</p>

## Results at a glance

| Labeled training data | SimCLR + linear probe | Supervised ResNet-18 | Gap |
|---|---:|---:|---:|
| **1%** (50 images) | 15.49% | 20.27% | **−4.8 pts** |
| **10%** (500 images) | 25.56% | 35.31% | −9.8 pts |
| **100%** (5,000 images) | 31.12% | 59.62% | −28.5 pts |

- The supervised baseline wins at every label budget in this run. **The gap shrinks about 6× as labels become scarce** (28.5 → 4.8 points), which is the regime self-supervision is built for.
- The SimCLR encoder never saw a label, yet a single linear layer on its frozen features reaches **3× random chance** (31% vs 10%).
- Pretraining clearly learned structure. From epoch 0 to 110, positive-pair **alignment fell 0.74 → 0.33** and **uniformity improved −3.66 → −3.82**.

## How it works

```mermaid
flowchart LR
    X[Unlabeled image] --> A1[Augment view 1]
    X --> A2[Augment view 2]
    A1 --> E1[ResNet-18 encoder f]
    A2 --> E2[ResNet-18 encoder f]
    E1 -- "h (512-d)" --> P1[MLP projector g]
    E2 -- "h (512-d)" --> P2[MLP projector g]
    P1 -- "z (128-d, L2-norm)" --> L{{Hard-negative<br/>NT-Xent loss}}
    P2 -- "z (128-d, L2-norm)" --> L
    E1 -. "after pretraining: freeze f,<br/>train linear probe on h" .-> LP[Linear classifier<br/>10 classes]
```

### 1. Two-view augmentation

Each image is augmented twice, independently, to form a **positive pair**. Every other image in the batch acts as a negative. The pipeline is a random resized crop (64 px, scale 0.2–1.0), horizontal flip, color jitter (p = 0.8), grayscale (p = 0.2) and Gaussian blur (p = 0.2).

<p align="center"><img src="assets/two_view_transform_demo.png" width="680" alt="Original image and two augmented views"></p>

### 2. Hard-negative mining in the loss

Standard NT-Xent treats all 2N − 2 negatives equally. `HardNegativeNTXent` finds the **hard negatives** for each anchor: the non-positive samples whose similarity is above that anchor's average. Their logits are scaled by **2×**, so the softmax concentrates the gradient on look-alike images the model is still confusing:

```python
threshold      = sim.mean(dim=1, keepdim=True)          # per-anchor average similarity
hard_neg_mask  = (sim > threshold) & ~positive & ~self
weights[hard_neg_mask] = hard_neg_weight                 # 2.0
loss = cross_entropy(sim * weights / τ, positive_index)  # τ = 0.5
```

### 3. Training setup

| | |
|---|---|
| Encoder | ResNet-18, random init, final FC removed (512-d output) |
| Projector | Linear 512 → BatchNorm → ReLU → Linear 128, L2-normalized |
| Pretraining | 110 epochs · batch 128 · Adam lr 3e-4, wd 1e-4 · cosine schedule · mixed precision |
| Monitoring | Alignment and uniformity (Wang & Isola, 2020) on a held-out validation set every 10 epochs |
| Evaluation | Frozen encoder + linear layer, 100 epochs, at 1/10/100% of the labels |
| Baseline | ResNet-18 trained from scratch on the same label subsets, 100 epochs |

## Visualizations

### Embedding space (t-SNE of the 8,000 test images)

<p align="center"><img src="assets/tsne_comparison.png" width="900" alt="t-SNE comparison of SimCLR and supervised embeddings"></p>

The supervised model forms clear class islands, especially for vehicles (airplane, ship, car, truck). The SimCLR space has rough regions (airplanes and ships group together, and cars and trucks gather on the right) but mixes the animal classes. Measured as 10-nearest-neighbour accuracy inside the 2-D map, that is **23.6% vs 56.7%**, which tracks the linear-probe gap. Interactive versions you can hover: [`simclr_tsne_interactive.html`](assets/simclr_tsne_interactive.html) · [`supervised_tsne_interactive.html`](assets/supervised_tsne_interactive.html) (download and open locally).

### Pretraining dynamics and dataset

| Pretraining (epochs 90–110) | Class balance (labeled train set) |
|---|---|
| ![](assets/simclr_training_progress.png) | ![](assets/class_distribution.png) |

Loss and alignment are still falling at epoch 110, so the encoder had not converged. The labeled set is perfectly balanced at 500 images per class.

## Why SimCLR trails here, and what's next

Published SimCLR results on STL-10 use far more compute. Several choices in this run also limit the score, and each one is a clear next experiment:

- [ ] **Resolution mismatch.** Pretraining uses 64 px crops, but the probe feeds full 96 px images. Pretrain at 96 px, or probe at 64 px.
- [ ] **Small batch, short schedule.** SimCLR gains a lot from more negatives and longer training. Try batch 256–512 and 200+ epochs, since loss was still dropping.
- [ ] **Hard-negative ablation.** Run plain NT-Xent with the same seed and budget to isolate the effect of `hard_neg_weight`, and sweep it over {1.0, 1.5, 2.0, 3.0}.
- [ ] **Fine-tuning vs linear probe.** Fine-tune the pretrained encoder at 1% and 10% labels, where pretraining usually beats training from scratch.
- [ ] **Temperature.** τ = 0.5 is high for SimCLR; try 0.1–0.2.

## Repo structure

```
.
├── Contr_learning_proj.ipynb   # full pipeline: EDA → pretraining → linear probe → baseline → t-SNE
├── contr_learning_proj.py      # script export of the notebook
└── assets/                     # figures and interactive t-SNE plots
```

## Running it

Open `Contr_learning_proj.ipynb` in Colab with a GPU and run all cells. STL-10 (about 2.6 GB) downloads automatically through `torchvision`, and checkpoints are saved to `checkpoints/` every 10 epochs.

**Stack:** Python · PyTorch / torchvision · scikit-learn (t-SNE, metrics) · Matplotlib · Plotly
