# PenaltyVisual

> Predicting soccer penalty kick direction from pre-kick player movements using Human Action Recognition embeddings and deep learning.

![A penalty redrawn from the measured poses: the run-up, the stop at the contact with the prediction "left 61%", then the shot to the left](docs/assets/penalty-left-correct.gif)

*One penalty, redrawn from what the pipeline measures in the broadcast: kicker, goalkeeper and pitch. It pauses at the foot-ball contact, where the model makes its prediction: what follows is only drawn, the model never sees it. The clips are TV broadcasts, so no video frames are published here; clothes and colours are invented.*

Project page: [PenaltyVisual: Penalty Direction Prediction from Kicker Motion](https://salvatoreprochilo.com/projects/penaltyvisual/)

---

## What it does

Given a video clip of a penalty kick, the system predicts whether the shot will go **left** or **right** (from the kicker's point of view), using only what is visible up to the foot-ball contact: the kicker's run-up and body, and the goalkeeper. Shots to the centre are annotated but left out of the current results.

---

## Results

**From the video of the kicker up to the contact, the model finds the side of the shot 68.6% of the time. A one-line rule, "right-footers shoot left, left-footers shoot right", stops at 56.2%.** This comes from cross-validation and still has to be confirmed on matches never used before. **Frontal views, with the camera behind the kicker, are not supported yet:** they count in these numbers, but the model does not work on them.

| Input | Accuracy (95% interval) | Difference from the foot rule | AUC |
|---|---|---|---|
| Most frequent side | 53.0% | | |
| Kicking foot only | 56.2% | | |
| Video of the kicker, up to one frame before the contact | 65.4% (61.9 to 69.0) | +9.2 (+4.0 to +14.6) | 0.699 |
| **Video of the kicker, up to the contact** | **68.6%** (64.6 to 72.8) | **+12.4** (+8.0 to +17.2) | **0.750** |

- **Model:** MViTv2-S pre-trained on Kinetics-400, with all its blocks fine-tuned on the last 16 frames; left-footers are mirrored.
- **Protocol:** 5-fold cross-validation on the same left/right clips for every row. Clips of the same match or kicker always stay in the same fold, and the intervals resample whole matches. A fold that is not learning its own training clips half-way through starts again with another seed; the held-out clips play no part in that choice.
- **Where the signal is:** in the last moments before the contact. In earlier runs with the same settings, stopping two frames before was no better than the foot rule.

Accuracy by camera angle:

| Camera angle | Foot rule | One frame before the contact | Up to the contact |
|---|---|---|---|
| Diagonal | 52.9% | 69.5% | 75.1% |
| Lateral | 61.0% | 65.1% (gain not significant) | 67.8% |
| Frontal (not supported yet) | 51.9% | 40.7% | 35.2% |

Without the frontal views the model reaches 71.5% (68.1 to 75.7) up to the contact and 67.5% (64.3 to 71.5) one frame before, against 56.6% for the foot rule. This was computed after seeing the errors, so the main result remains the one on all the clips.

**Limits**

- The choice of fine-tuning every block came from tests on these same clips, so the numbers may be a little optimistic until they are confirmed on new matches.
- Frontal views are not supported yet. The model cannot tell the side there even when shown the frames after the kick (AUC 0.46, against 0.81 on lateral and 0.88 on diagonal views). The likely reason, not proven, is that there are too few of them to learn from.
- Broadcast footage at 25 frames per second, with a kicker about 100 pixels tall. The moment of the contact is marked by hand.

### Earlier attempts

None of these reliably beats the foot rule. They were measured with the same protocol on a smaller version of the dataset, so compare them only with the foot rule in this table.

| Input | Accuracy (95% interval) | Difference from the foot rule | AUC |
|---|---|---|---|
| Kicking foot only | 56.0% | | |
| Video of the kicker, only the last two blocks fine-tuned | 57.0% (52.8 to 61.2) | +1.0 (-3.5 to +6.7) | 0.602 |
| Kicker's pose | 53.8% (49.6 to 58.4) | -2.2 (-6.8 to +2.2) | 0.543 |
| Foot + goalkeeper | 54.3% (50.6 to 58.3) | -1.7 (-5.3 to +1.0) | 0.553 |
| Foot + kicker, in metres on the pitch | 56.3% (52.0 to 59.8) | +0.3 (-1.9 to +2.4) | 0.575 |
| Foot + kicker + goalkeeper, in metres on the pitch | 56.8% (52.1 to 60.6) | +0.9 (-2.1 to +3.6) | 0.593 |

- **What was holding the video model back:** the frozen blocks. With only two trainable blocks it could barely tell the side even when shown the frames after the kick (AUC 0.60); with all of them it reached 0.83 on the same clips.
- **Correction (2026-12-27):** the rows in metres used to read 57.5%. Ankles were projected as if they touched the ground, and the support foot was often confused with the kicking foot; with both fixed, most of the small advantage is gone. The camera calibration does not work on frontal views yet.

### Examples

These drawings, like the one at the top, show the model in metres (foot, kicker and goalkeeper), not the video model: each prediction was made without that clip in training. They were chosen because they are easy to read, one of them wrong on purpose: over all the clips the model in metres is right 56.8% of the time.

| Correct | Wrong |
|---|---|
| ![Prediction right 67%, shot to the right](docs/assets/penalty-right-correct.gif) | ![Prediction left 56%, shot to the right](docs/assets/penalty-wrong.gif) |

The path of the ball is not measured: it goes straight to the side annotated by hand, always at the same height.

---

## Reference results (reported in Freire-Obregón et al., 2025)

The numbers below are **not produced by this repository**. They are reported in the paper this project builds on, obtained on the authors' own dataset (640 clips, 10-fold cross-validation).

Binary classification (left / right), excerpt of Table 2 in the paper:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| GK Baseline (human goalkeeper) | 54.2% | 53.3% | 53.2% | 53.3% |
| C2D R50 | 58.3% | 58.4% | 55.8% | 57.1% |
| Slow 4x16 | 61.1% | 66.7% | 57.3% | 61.6% |
| SlowFast NLN 8x8 | 61.6% | 60.3% | 58.8% | 59.5% |
| MViTv1 CONV | 61.8% | 58.4% | 58.1% | 58.2% |
| **MViTv2 S** | **63.9%** | **64.9%** | **60.2%** | **62.5%** |

Three classes (left / center / right), from Table 1 in the paper: MViTv2 S reaches 51.6% accuracy, with the most frequent class at 47.3% of the dataset.

> D. Freire-Obregón, O. J. Santana, J. Lorenzo-Navarro, D. Hernández-Sosa, M. Castrillón-Santana. *Predicting Soccer Penalty Kick Direction Using Human Action Recognition*. arXiv:2507.12617, 2025. https://arxiv.org/abs/2507.12617

---

## Architecture

The pipeline has three stages:

```
Penalty clip
        │
        ▼
┌───────────────────────────┐
│  1. Pre-processing        │  YOLO11n (fine-tuned: ball, player) + ByteTrack.
│                           │  Kick frame = minimum ball–kicker distance.
│  Context Constraint       │  Static background + moving kicker only.
│  Kicker crop              │  Square crop centred on the kicker → 224×224.
└─────────────┬─────────────┘
              │
       ┌──────┴──────┐
       ▼             ▼
   Running        Kicking
   (32 frames)    (16 frames, ending at foot–ball contact)
       │             │
       ▼             ▼
┌─────────────────────────┐
│  2. HAR Embedding       │  MViTv2-S (pre-trained on Kinetics-400).
│  Extraction             │  16-frame clips, stride 8 → average → 768-d vector.
└─────────────────────────┘
       │             │
       ▼             ▼
┌─────────────────────────────────────────┐
│  3. Two-Stream Classifier               │
│                                         │
│  Running branch:  Dense/256 → BN → ...  │
│  Kicking branch:  Dense/256 → BN → ...  │  + Metadata
│                         │               │  (kicking foot)
│                    Concatenate          │
│                         │               │
│                    Dense → Output       │
└─────────────────────────────────────────┘
        │
        ▼
   LEFT / CENTER / RIGHT
```

**Metadata** used: kicking foot (left/right), available before the kick.

---

## Quick Start

### 1. Setup

Python 3.11 or 3.12 is required.

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
pip install -e .               # makes the penalty_visual package importable by the scripts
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

Every path used by the scripts is in the `paths` section, relative to the project folder, and the
YOLO weights are in `yolo`. `configs/config.yaml` is yours and is ignored by git. Key fields to set:

```yaml
paths:
  videos_dir: data/penalty_clips
  annotations_file: data/annotations.csv

yolo:
  weights: checkpoints/your_ball_and_player_weights.pt

model:
  num_classes: 3   # 3 = left/center/right, 2 = binary (left/right)
```

### 3. Extract embeddings

Run the pre-processing and HAR embedding extraction pipeline on your video dataset:

```bash
python scripts/embeddings/run_embedding.py
```

### 4. Train

Train with a stratified train/val/test split (70 / 15 / 15):

```bash
python scripts/train/run_train.py
```

To fine-tune MViTv2-S on the kicker crops with 5-fold cross-validation, with the settings of the results above:

```bash
python scripts/embeddings/save_kicker_crops.py
python scripts/train/run_train_kfold.py --classes left right --trainable_blocks 16 --last_frames 17 --mirror_left_footed --restart_below 0.7
```

Add `--drop_last 1` to stop one frame before the contact. Without options only the last two blocks are trained, on three classes.

Clips of the same match or kicker, listed in `paths.clip_groups_file` (a CSV with `video_file` and `group`), always stay in the same fold; `--ignore_groups` mixes them. `--test_groups` trains once on all the other groups and scores on the given ones.

`--wandb` sends the metrics of every epoch to Weights & Biases (keys in `.env`); on Modal it is on whenever those keys are set.

To see the predictions on the videos, stopped at the contact and then compared with the real shot:

```bash
python scripts/diagnostics/render_predictions.py --run my_run
```

To see where the model is wrong (confusion matrix, accuracy and AUC by camera angle, foot and the other annotations, calibration, most confident errors), always next to the kicking-foot baseline on the same clips:

```bash
python scripts/diagnostics/error_analysis.py --run my_run
```

To extract the whole-body pose of the kicker (133 keypoints, heels and toes included) in the frames before the kick, after the crops exist (model and number of frames in the `wholebody` section of the config):

```bash
python scripts/pose/extract_wholebody.py                  # CPU
python scripts/pose/extract_wholebody.py --device cuda    # GPU, with onnxruntime-gpu instead of onnxruntime
```

To find the goal and the goalkeeper in the last second before the kick (the goal with an open-vocabulary detector, the goalkeeper as the person between the posts), and then the goalkeeper's pose; settings in the `keeper` section of the config. On the whole dataset it runs on Modal:

```bash
python scripts/pose/extract_keeper.py --clips penalty_012          # boxes, a few clips on this computer
python scripts/pose/extract_keeper.py --pose --clips penalty_012   # goalkeeper pose from those boxes
modal run scripts/pose/run_keeper_modal.py::upload                 # clips and kick frames, once
modal run --detach scripts/pose/run_keeper_modal.py::extract
modal run --detach scripts/pose/run_keeper_modal.py::pose
```

To put the penalty on the pitch in metres, the broadcast camera is calibrated with [No Bells Just Whistles](https://github.com/mguti97/No-Bells-Just-Whistles) (GPL v2, not included here: clone it into `external/nbjw` and its weights into `external/nbjw_weights`, as set in the `pitch` section of the config). Diagonal and lateral views only; on the whole dataset it runs on a Modal GPU:

```bash
python scripts/pose/extract_pitch.py --clips penalty_012      # a few clips, run from external/nbjw
modal run --detach scripts/pose/run_pitch_modal.py::extract
python scripts/diagnostics/probe_pitch.py --check_hand        # which way of the pitch is the kicker's left
python scripts/diagnostics/probe_pitch.py --name pitch_v1 --hand -1 --folds_from output/finetune/my_run/predictions.csv
```

Then, to measure the kicker's body (and the goalkeeper, when found) in the kicker's own frame (run-up direction, their left) and score a logistic regression next to the kicking foot, on the same clips and folds as a fine-tuning run:

```bash
python scripts/diagnostics/probe_wholebody.py --name pose_v1 --folds_from output/finetune/my_run/predictions.csv
python scripts/diagnostics/error_analysis.py --run pose_v1 --predictions diagnostics/wholebody_probe/pose_v1/foot_pose/predictions.csv
```

To redraw a penalty with its prediction as a GIF, without showing any footage (it needs the poses, the goalkeeper and the calibration of the clip):

```bash
python scripts/diagnostics/render_schematic.py --predictions diagnostics/wholebody_probe/pitch_v1/pitch_keeper/predictions.csv --list
python scripts/diagnostics/render_schematic.py --predictions diagnostics/wholebody_probe/pitch_v1/pitch_keeper/predictions.csv --clips penalty_012
```

The same training also runs on rented GPUs, one per fold at the same time, through [Modal](https://modal.com). It needs a Modal account and its client (`pip install -r requirements-dev.txt`); GPU, time limit and volume name are in the `modal` section of the config.

```bash
modal setup
modal run scripts/train/run_modal.py::upload
modal run --detach scripts/train/run_modal.py::train --name my_run --options "--classes left right"
```

---

## Project Structure

```
PenaltyVisual/
├── configs/
│   ├── config.example                   # Template for config.yaml (paths, pipeline, model, training)
│   ├── bytetrack.yaml                   # Tracker settings
│   └── training_yolo.yaml.example       # YOLO fine-tuning settings
├── data/                                # Not versioned: clips, annotations.csv, kick_frames.csv, crops
├── docs/assets/                         # Images used in this README
├── html/                                # Browser tool used to annotate the clips
├── scripts/
│   ├── data/                            # Helpers used to collect and label the clips
│   ├── embeddings/
│   │   ├── run_embedding.py             # Stage 1+2: pre-process videos, extract embeddings
│   │   └── save_kicker_crops.py         # Kicker crops up to the contact, for video fine-tuning
│   ├── pose/                            # Kicker's pose keypoints (MediaPipe, whole-body RTMW)
│   ├── train/
│   │   ├── run_train.py                 # Stage 3: train/val/test split
│   │   ├── run_train_kfold.py           # Fine-tune MViTv2-S on the crops, k-fold CV
│   │   ├── run_modal.py                 # The same training on rented GPUs (Modal)
│   │   └── train_yolo.py                # Fine-tune YOLO on ball / player
│   └── diagnostics/                     # Inspect model inputs, probe embeddings for signal
├── src/penalty_visual/
│   ├── detection/                       # YOLO detector, kick-frame detector, pose
│   ├── tracking/                        # Ball and player tracking
│   ├── processing/
│   │   ├── context_constraint.py        # Static background + moving kicker
│   │   ├── kicker_crop.py               # Square crop centred on the kicker
│   │   ├── phase_frame_sampler.py       # Running (32f) / kicking (16f) frames
│   │   └── penalty_kick_pipeline.py     # End-to-end processing pipeline
│   ├── embeddings/
│   │   ├── har_embedding_extractor.py   # Base MViTv2-S extractor
│   │   ├── mean_har_embedding.py        # Average over sliding clips
│   │   └── total_har_embeddings.py      # Multi-clip embedding extractor
│   ├── models/
│   │   ├── two_stream_classifier.py     # Two-stream MLP classifier
│   │   └── losses.py                    # Weighted cross-entropy (class imbalance)
│   ├── dataset/                         # PyTorch Dataset, stratified splits, metadata encoding
│   ├── training/                        # Train/val/test loop, checkpoints, early stopping
│   ├── config/                          # Typed config sections
│   └── utils/                           # Logging, drawing, saving model inputs for inspection
├── checkpoints/                         # Saved model weights (not versioned)
└── requirements.txt
```

---

## Annotations format

The `annotations.csv` file has one row per clip, filled in by hand with an annotation tool:

| Column | Values | Description |
|---|---|---|
| `video_file` | `penalty_001.mp4` | Filename relative to `videos_dir` |
| `side` | `left`, `right`, `center` | **Label.** Where the kicker sends the ball, from the kicker's point of view. The goalkeeper's dive plays no role. |
| `foot` | `left`, `right` | Kicking foot |
| `in_out` | `in`, `out` | Whether the ball ends up on target |
| `saved` | `goal`, `saved`, `out` | Outcome of the kick |
| `camera_angle` | `lateral`, `diagonal`, `side`, `frontal`, `behind` | Camera view of the kick: `lateral` has the goal on the right of the frame, `diagonal` on the left, `side` is filmed almost level with the goal line, `frontal` and `behind` from behind the kicker |
| `player_visibility` | `full`, `partial`, `obstructed` | How much of the kicker is visible |
| `run_speed` | `slow`, `medium`, `fast` | Speed of the run-up |
| `fake` | `no`, `yes` | Whether the kicker feints during the run-up |

Note: `side` does not depend on the camera. With TV footage the kicker runs towards the screen left in some
clips and towards the screen right in others, so features measured in screen coordinates must be aligned
(e.g. mirrored so that every run-up goes the same way) before they are compared with `side`.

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


## Data sync

`data/`, `diagnostics/` and `checkpoints/` are not tracked by git. They are backed up to a
private [Backblaze B2](https://www.backblaze.com/cloud-storage) bucket with
[rclone](https://rclone.org) through `scripts/data/sync_data.sh`.

### Setup

1. In Backblaze B2, create a private bucket and an application key restricted to it
   (read and write).
2. Copy `.env.example` to `.env`, set `SYNC_REMOTE=b2:<bucket>`, keep `SYNC_FOLDERS` and fill in
   `RCLONE_CONFIG_B2_ACCOUNT` (key ID) and `RCLONE_CONFIG_B2_KEY` (application key).
   Make it private with `chmod 600 .env`.
3. Check the connection: run `scripts/data/sync_data.sh pull` and answer `n` when it
   asks to apply the changes.

The key does not expire, so no further login is needed.

### Usage

```bash
scripts/data/sync_data.sh push    # make the bucket identical to this computer
scripts/data/sync_data.sh pull    # make this computer identical to the bucket
```

The bucket holds the reference copy: `pull` before working on another computer, `push` after
changing the data.

- New files are copied, changed files are replaced, and files that no longer exist on the
  source are **deleted** from the destination.
- The changes are listed first, and nothing happens until you confirm.
- On `pull`, replaced and deleted local files are moved to `sync_backup/<date>/`. On `push`,
  B2 keeps the previous versions if the bucket lifecycle keeps all versions (the default).
- Paths listed in `SYNC_EXCLUDE` (e.g. `data/videos`) are never copied nor deleted.
- The previous versions take up space in the bucket: `rclone cleanup <remote>/<path>` deletes
  them for good.
- A missing or empty source folder is skipped, so it never empties the destination.
