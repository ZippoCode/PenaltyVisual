# PenaltyVisual

> Predicting soccer penalty kick direction from pre-kick player movements using Human Action Recognition embeddings and deep learning.

<!-- Replace with a real GIF once generated: output/running + output/kicking frames -->
![Demo](docs/assets/demo.gif)

---

## What it does

Given a video clip of a penalty kick, the system predicts whether the shot will go **left** or **right** — using only the kicker's body movements during the run-up, before the ball is ever touched.

---

## Results

Binary classification (left / right), 10-fold cross-validation on 640 clips:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| GK Baseline (human goalkeeper) | 54.2% | 53.3% | 53.2% | 53.3% |
| C2D R50 | 58.3% | 58.4% | 55.8% | 57.1% |
| Slow 4x16 | 61.1% | 66.7% | 57.3% | 61.6% |
| SlowFast NLN 8x8 | 61.6% | 60.3% | 58.8% | 59.5% |
| MViTv1 CONV | 61.8% | 58.4% | 58.1% | 58.2% |
| **MViTv2 S** | **63.9%** | **64.9%** | **60.2%** | **62.5%** |

The best model (MViTv2 S) outperforms real goalkeepers by ~10 percentage points on accuracy.

---

## Architecture

The pipeline has three stages:

```
Video clip (48 frames)
        │
        ▼
┌───────────────────────┐
│  1. Pre-processing    │  ByteTrack isolates the kicker.
│  Context Constraint   │  Static background + moving kicker only.
└───────────┬───────────┘
            │
     ┌──────┴──────┐
     ▼             ▼
 Running       Kicking
 (32 frames)   (16 frames)
     │             │
     ▼             ▼
┌─────────────────────────┐
│  2. HAR Embedding       │  MViTv2-S (pre-trained on Kinetics-400).
│  Extraction             │  Overlapping clips → pooling → 768-d vector.
└─────────────────────────┘
     │             │
     ▼             ▼
┌─────────────────────────────────────────┐
│  3. Two-Stream Classifier               │
│                                         │
│  Running branch:  Dense/256 → BN → ...  │
│  Kicking branch:  Dense/256 → BN → ...  │  + Metadata
│                         │               │  (kicking foot,
│                    Concatenate          │   pitch side)
│                         │               │
│                    Dense → Output       │
└─────────────────────────────────────────┘
        │
        ▼
   LEFT / RIGHT
```

**Metadata** used: kicking foot (left/right) and pitch side (left/right) — both available before the kick.

---

## Quick Start

### 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

Install PyTorch separately (choose based on your CUDA version):

```bash
# Check CUDA version first
nvidia-smi

# Then follow: https://pytorch.org/get-started/locally/
```

### 2. Configure

Copy and edit the config:

```bash
cp configs/config.example configs/config.yaml
```

Key fields to set:

```yaml
paths:
  videos_dir: "/path/to/your/penalty/clips"
  embeddings_dir: "/path/to/save/embeddings"

model:
  num_classes: 2   # 2 = binary (left/right), 3 = ternary (left/center/right)
```

### 3. Extract embeddings

Run the pre-processing and HAR embedding extraction pipeline on your video dataset:

```bash
python scripts/run_embedding.py \
  --config configs/config.yaml \
  --annotations data/annotations.csv \
  --output_dir data/embeddings
```

### 4. Train with K-Fold cross-validation

```bash
python scripts/run_train_kfold.py --config configs/config.yaml
```

Or train with a simple train/val/test split:

```bash
python scripts/run_train.py --config configs/config.yaml
```

---

## Project Structure

```
PenaltyVisual/
├── configs/
│   ├── config.yaml              # Main config (paths, model, training)
│   └── embeddings.yaml          # Embedding extraction config
├── data/
│   ├── annotations.csv          # Per-clip metadata and labels
│   └── embeddings_mean/         # Extracted .npz embedding files
├── scripts/
│   ├── run_embedding.py         # Stage 1+2: pre-process videos, extract embeddings
│   ├── run_train.py             # Stage 3: single train/val/test split
│   └── run_train_kfold.py       # Stage 3: 10-fold cross-validation
├── src/penalty_vision/
│   ├── processing/
│   │   ├── context_constraint.py        # ByteTrack isolation + background subtraction
│   │   ├── phase_frame_sampler.py       # Running (32f) / kicking (16f) segmentation
│   │   └── penalty_kick_pipeline.py     # End-to-end processing pipeline
│   ├── embeddings/
│   │   ├── har_embedding_extractor.py   # Base MViTv2-S extractor
│   │   ├── mean_har_embedding.py        # Average pooling over sliding clips
│   │   └── total_har_embeddings.py      # Multi-clip embedding extractor
│   ├── models/
│   │   ├── two_stream_classifier.py     # Two-stream MLP classifier
│   │   └── losses.py                    # Weighted cross-entropy (handles class imbalance)
│   ├── dataset/
│   │   ├── penalty_kick_dataset.py      # PyTorch Dataset for .npz files
│   │   ├── dataset_utils.py             # Stratified K-Fold splits
│   │   └── encoders.py                  # Metadata one-hot encoding
│   └── training/
│       ├── trainer.py                   # Train/val/test loop with mixed precision
│       ├── checkpoints.py               # Save/load best model
│       └── early_stopping.py            # Patience-based early stopping
├── checkpoints/                         # Saved model weights
└── requirements.txt
```

---

## Annotations format

The `annotations.csv` file should have one row per clip:

| Column | Values | Description |
|---|---|---|
| `video_file` | `penalty_001.mp4` | Filename relative to `videos_dir` |
| `side` | `left`, `right`, `center` | Shot direction (label) |
| `foot` | `left`, `right` | Kicking foot |

---

## Environment Setup

### Developer setup

```bash
pip install -r requirements-dev.txt
```

Includes linting, testing, and debugging tools.

### Checking your CUDA version

```bash
nvcc --version
# or
nvidia-smi
```

Then follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

