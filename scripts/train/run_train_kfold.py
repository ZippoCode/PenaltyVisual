"""Fine-tune MViTv2-S on the kicker crops with stratified k-fold cross-validation.

The clips are the ones written by ``scripts/embeddings/save_kicker_crops.py``; the
labels come from the annotations CSV. The Kinetics-400 backbone stays frozen except
for its last ``--trainable_blocks`` blocks and a new classification head.

Each fold trains for a fixed number of epochs and is scored on the model of the last
epoch, so the held-out clips never choose the epoch. Two baselines are computed on the
same folds: the majority class and a logistic regression on the kicking foot only.

Clips of the same match, or of the same kicker in a compilation, share pitch, camera or
person. ``paths.clip_groups_file`` (video_file, group) says which ones: a group is never
split between folds, so the model is never scored on footage it was trained on.
``--ignore_groups`` mixes them. ``--test_groups`` replaces the folds with a single run
that trains on all the other groups and is scored on these. ``--exclude_groups`` leaves
some groups out of the run altogether, e.g. a test set kept for later.

Augmentation is light (small crop, shift, brightness, contrast, frame jitter). Clips
are not mirrored at random: that would swap left and right, and the kicking foot.
``--mirror lateral`` mirrors every clip of the given camera angles instead, so that all
the shots are seen from the same side of the pitch. For those clips left and right are
swapped while training and scoring; ``predictions.csv`` gives them back in the original
direction, so it can be compared with any other run. The baselines use the original
labels and feet. ``--mirror_left_footed`` mirrors the left-footed kickers in the same way: every
kicker looks right-footed and "left" is the natural side of all of them.

The model sees 16 evenly spaced frames of the crop. ``--last_frames 17`` keeps only the end of the
run-up, so that they are the last 16 consecutive frames (the extra one is used by the frame jitter).
``--trainable_blocks 16`` trains the whole backbone except the patch and position embeddings.

With the whole backbone some folds never start learning: the training loss stays at chance. ``--restart_below 0.7``
starts a fold again, with another seed, when half-way through it gets less than 70% of its own training clips
right (at most ``MAX_RESTARTS`` times). The held-out clips are never looked at for this choice; the number of
restarts of each fold is in ``results.json``.

Writes to ``--output_dir``: ``predictions.csv`` (the probabilities of every clip when
it was held out), ``history.csv`` (one row per fold and epoch) and ``results.json``.
``--wandb`` also sends the metrics of every epoch to Weights & Biases, one run per fold.
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.utils import logger
from penalty_visual.utils.seed import set_seed
from penalty_visual.utils.wandb_logger import WandBLogger

NUM_FRAMES = 16
MAX_RESTARTS = 2


class FramePool(nn.Module):
    """The spatial MaxPool3d of MViTv2 computed frame by frame: same result, and it also runs on MPS."""

    def __init__(self, pool: nn.MaxPool3d):
        super().__init__()
        if pool.kernel_size[0] != 1 or pool.stride[0] != 1 or pool.padding[0] != 0:
            raise ValueError(f"The pooling also covers the time axis: {pool}")
        self.pool = nn.MaxPool2d(pool.kernel_size[1:], pool.stride[1:], pool.padding[1:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = x.shape
        x = self.pool(x.transpose(1, 2).reshape(batch * frames, channels, height, width))
        return x.reshape(batch, frames, channels, *x.shape[-2:]).transpose(1, 2)


MEAN, STD = 0.45, 0.225  # preprocessing of the Kinetics-400 weights


MIRRORED = {'left': 'right', 'right': 'left'}  # a side seen in a mirror; 'center' stays


def mirror_clips(clips: torch.Tensor, labels: pd.Series, mirrored: np.ndarray) -> tuple:
    """Flip the frames of the ``mirrored`` clips left to right and swap their side labels.

    ``clips`` is (N, T, H, W, 3) and is changed in place, one clip at a time to save memory.
    """
    for index in np.flatnonzero(mirrored):
        clips[index] = clips[index].flip(dims=[2])
    labels = labels.copy()
    labels[mirrored] = labels[mirrored].map(lambda side: MIRRORED.get(side, side))
    return clips, labels


def clips_to_mirror(annotations: pd.DataFrame, cameras: Optional[List[str]], left_footed: bool) -> np.ndarray:
    """Which clips are mirrored: those of the given camera angles, or those of left-footed kickers."""
    if left_footed:
        return (annotations['foot'] == 'left').to_numpy()
    return annotations['camera_angle'].isin(cameras or []).to_numpy()


def select_frames(clips: torch.Tensor, drop_last: int, last_frames: Optional[int]) -> torch.Tensor:
    """Leave out the last ``drop_last`` frames, then keep the last ``last_frames`` of the others."""
    end = clips.shape[1] - drop_last
    start = 0 if last_frames is None else end - last_frames
    if start < 0 or end - start <= NUM_FRAMES:
        raise ValueError(f"Not enough frames: {clips.shape[1]} in the crops, {drop_last} dropped, {last_frames} kept, "
                         f"more than {NUM_FRAMES} needed")
    return clips[:, start:end]


def load_clips(crops_dir: Path, names: List[str]) -> torch.Tensor:
    """All the crops in memory: (N, T, H, W, 3) RGB uint8."""
    clips = []
    for name in names:
        with np.load(crops_dir / f"{name}.npz", allow_pickle=True) as data:
            clips.append(torch.from_numpy(data['frames']))
    return torch.stack(clips)


def build_model(num_classes: int, trainable_blocks: int, dropout: float) -> nn.Module:
    model = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1)
    for block in model.blocks:
        if block.pool_skip is not None:
            block.pool_skip.pool = FramePool(block.pool_skip.pool)
    model.requires_grad_(False)
    model.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.head[1].in_features, num_classes))
    for module in trainable_modules(model, trainable_blocks):
        module.requires_grad_(True)
    return model


def trainable_modules(model: nn.Module, trainable_blocks: int) -> List[nn.Module]:
    blocks = list(model.blocks)[len(model.blocks) - trainable_blocks:]
    return [*blocks, model.norm, model.head]


def set_train_mode(model: nn.Module, trainable_blocks: int) -> None:
    """Dropout and stochastic depth only in the part that is trained."""
    model.eval()
    for module in trainable_modules(model, trainable_blocks):
        module.train()


def prepare_batch(clips: torch.Tensor, device: torch.device, augment: bool) -> torch.Tensor:
    """(B, T, H, W, 3) uint8 to the model input (B, 3, 16, H, W): 16 evenly spaced frames, the last one included."""
    batch, total = clips.shape[:2]
    index = torch.linspace(1, total - 1, NUM_FRAMES).round().long().expand(batch, -1)
    if augment:
        index = index - torch.randint(0, 2, index.shape)
    clips = clips[torch.arange(batch)[:, None], index].to(device, non_blocking=True)
    x = clips.permute(0, 4, 1, 2, 3).float() / 255
    if augment:
        x = augment_batch(x)
    return (x - MEAN) / STD


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Random zoom, shift, brightness and contrast, the same for all the frames of a clip."""
    batch, channels, frames, height, width = x.shape

    def uniform(low: float, high: float) -> torch.Tensor:
        return torch.empty(batch, device=x.device).uniform_(low, high)

    zoom = uniform(0.8, 1.0)
    theta = torch.zeros(batch, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = zoom
    theta[:, 0, 2], theta[:, 1, 2] = uniform(-0.1, 0.1), uniform(-0.1, 0.1)
    grid = F.affine_grid(theta, (batch, channels, height, width), align_corners=False)
    grid = grid.repeat_interleave(frames, dim=0)
    flat = x.transpose(1, 2).reshape(batch * frames, channels, height, width)
    # Same as padding_mode='border', which MPS does not support: outside the frame the edge pixels are repeated.
    edge = 1 - 1 / torch.tensor([width, height], device=x.device)
    flat = F.grid_sample(flat, grid.clamp(-edge, edge), align_corners=False)
    x = flat.reshape(batch, frames, channels, height, width).transpose(1, 2)
    mean = x.mean(dim=(1, 2, 3, 4), keepdim=True)
    contrast, brightness = (uniform(0.7, 1.3).view(-1, 1, 1, 1, 1) for _ in range(2))
    return (((x - mean) * contrast + mean) * brightness).clamp(0, 1)


def autocast(device: torch.device) -> torch.autocast:
    """Half precision on CUDA only: on MPS bfloat16 gives infinite gradients from time to time."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


@torch.no_grad()
def predict(model: nn.Module, clips: torch.Tensor, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    probabilities = []
    for chunk in clips.split(batch_size):
        with autocast(device):
            logits = model(prepare_batch(chunk, device, augment=False))
        probabilities.append(logits.float().softmax(dim=1).cpu())
    return torch.cat(probabilities).numpy()


def train_fold(clips: torch.Tensor, labels: np.ndarray, train: np.ndarray, test: np.ndarray, num_classes: int,
               args: argparse.Namespace, device: torch.device, wandb_logger: Optional[WandBLogger] = None,
               can_restart: bool = False) -> tuple:
    """Train on one fold; returns the probabilities of the held-out clips and the history.

    With ``can_restart`` the probabilities are None if the training clips are not being learned half-way through.
    """
    model = build_model(num_classes, args.trainable_blocks, args.dropout).to(device)
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('head')]
    optimizer = torch.optim.AdamW([{'params': backbone, 'lr': args.learning_rate},
                                   {'params': model.head.parameters(), 'lr': args.learning_rate * 10}],
                                  weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps, warmup = args.epochs * steps_per_epoch, steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / total_steps)))
    targets = torch.from_numpy(labels)
    history, probabilities = [], None

    for epoch in range(1, args.epochs + 1):
        set_train_mode(model, args.trainable_blocks)
        start, loss_sum, correct = time.time(), 0.0, 0
        for chunk in torch.from_numpy(np.random.permutation(train)).split(args.batch_size):
            y = targets[chunk].to(device)
            with autocast(device):
                logits = model(prepare_batch(clips[chunk], device, augment=True))
            loss = F.cross_entropy(logits.float(), y, label_smoothing=args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise RuntimeError(f"The loss is {loss.item()} at epoch {epoch}: training stopped")
            loss.backward()
            nn.utils.clip_grad_norm_(backbone + list(model.head.parameters()), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(chunk)
            correct += int((logits.argmax(1) == y).sum())
        if can_restart and epoch == (args.epochs + 1) // 2 and correct / len(train) < args.restart_below:
            logger.info(f"epoch {epoch}/{args.epochs}: only {correct / len(train):.3f} of the training clips right")
            return None, history
        probabilities = predict(model, clips[test], device, args.batch_size)
        row = {'epoch': epoch, 'train_loss': loss_sum / len(train), 'train_accuracy': correct / len(train),
               'test_loss': float(-np.log(probabilities[np.arange(len(test)), labels[test]] + 1e-9).mean()),
               'test_accuracy': float((probabilities.argmax(1) == labels[test]).mean())}
        history.append(row)
        if wandb_logger:
            wandb_logger.log({name.replace('_', '/', 1): value for name, value in row.items()}, step=epoch)
        logger.info(f"epoch {epoch}/{args.epochs}: train loss {row['train_loss']:.3f} acc {row['train_accuracy']:.3f}"
                    f" | test loss {row['test_loss']:.3f} acc {row['test_accuracy']:.3f} ({time.time() - start:.0f}s)")
    return probabilities, history


def make_folds(groups: np.ndarray, labels: np.ndarray, args: argparse.Namespace) -> List[tuple]:
    if args.test_groups:
        held_out = np.isin(groups, args.test_groups)
        return [(np.flatnonzero(~held_out), np.flatnonzero(held_out))]
    if not args.ignore_groups:
        # Not shuffled: the largest groups are placed first, which keeps the folds of similar size.
        splitter = StratifiedGroupKFold(args.folds)
        return list(splitter.split(labels, labels, groups))
    return list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(labels, labels))


def baseline_accuracy(foot: np.ndarray, labels: np.ndarray, train: np.ndarray, test: np.ndarray) -> Dict:
    models = {'majority': DummyClassifier(strategy='most_frequent'), 'foot_only': LogisticRegression()}
    return {name: float(model.fit(foot[train], labels[train]).score(foot[test], labels[test]))
            for name, model in models.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--crops_dir', type=Path, help='Default: paths.kicker_crops_dir in the config')
    parser.add_argument('--annotations', type=Path, help='Default: paths.annotations_file in the config')
    parser.add_argument('--output_dir', type=Path, help='Default: paths.finetune_dir in the config')
    parser.add_argument('--label', default='side', help='Annotation column to predict')
    parser.add_argument('--classes', nargs='+', default=None, help='Use only these classes, e.g. left right')
    parser.add_argument('--drop_last', type=int, default=0,
                        help='Leave out the last N frames before the contact')
    parser.add_argument('--last_frames', type=int, default=None,
                        help='Keep only the last N frames of the crops, after --drop_last. 17 gives 16 consecutive frames')
    parser.add_argument('--mirror_left_footed', action='store_true',
                        help='Mirror the clips of left-footed kickers (only with --label side, not with --mirror)')
    parser.add_argument('--mirror', nargs='+', default=None, metavar='CAMERA_ANGLE',
                        help='Mirror the clips of these camera angles, e.g. lateral (only with --label side)')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--ignore_groups', action='store_true', help='Let the clips of a group end up in different folds')
    parser.add_argument('--test_groups', nargs='+', default=None,
                        help='Single run: train on the other groups, score on these')
    parser.add_argument('--exclude_groups', nargs='+', default=None,
                        help='Leave the clips of these groups out of training and testing')
    parser.add_argument('--only_folds', type=int, nargs='+', default=None, help='Run only these folds (from 0)')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--trainable_blocks', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Backbone; the head uses 10 times more')
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--restart_below', type=float, default=None,
                        help='Restart a fold with another seed if its training accuracy is below this half-way through')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--wandb', action='store_true', help='Follow the training on Weights & Biases (keys in .env)')
    parser.add_argument('--run_name', help='Group of the folds on Weights & Biases. Default: name of the output folder')
    args = parser.parse_args()
    paths = Config.from_yaml(args.config).paths
    if args.test_groups:
        args.folds = 1
    if (args.mirror or args.mirror_left_footed) and args.label != 'side':
        parser.error('--mirror and --mirror_left_footed only work with --label side')
    if args.mirror and args.mirror_left_footed:
        parser.error('Use either --mirror or --mirror_left_footed')
    args.crops_dir = args.crops_dir or paths.kicker_crops_dir
    args.annotations = args.annotations or paths.annotations_file
    args.output_dir = args.output_dir or paths.finetune_dir

    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    annotations = pd.read_csv(args.annotations)
    annotations['clip'] = annotations['video_file'].map(lambda name: Path(name).stem)
    annotations = annotations.merge(pd.read_csv(paths.clip_groups_file), on='video_file', how='left', validate='1:1')
    if annotations['group'].isna().any():
        parser.error(f"Clips without a group in {paths.clip_groups_file}: "
                     f"{', '.join(annotations.loc[annotations['group'].isna(), 'video_file'])}")
    unknown = (set(args.test_groups or []) | set(args.exclude_groups or [])) - set(annotations['group'])
    if unknown:
        parser.error(f"Unknown groups: {', '.join(sorted(unknown))}")
    annotations = annotations[~annotations['group'].isin(args.exclude_groups or [])]
    annotations = annotations[[(args.crops_dir / f"{clip}.npz").exists() for clip in annotations['clip']]]
    if args.classes:
        annotations = annotations[annotations[args.label].isin(args.classes)]
    annotations = annotations.reset_index(drop=True)
    classes = sorted(annotations[args.label].unique())
    labels = annotations[args.label].map(classes.index).to_numpy()
    foot = pd.get_dummies(annotations['foot']).to_numpy(dtype=float)
    clips = load_clips(args.crops_dir, annotations['clip'].tolist())
    clips = select_frames(clips, args.drop_last, args.last_frames)
    # The baselines keep the original labels; the model trains and is scored on the mirrored ones.
    mirrored = clips_to_mirror(annotations, args.mirror, args.mirror_left_footed)
    if mirrored.any():
        clips, model_side = mirror_clips(clips, annotations[args.label], mirrored)
        logger.info(f"Mirrored {mirrored.sum()} clips ({'left-footed' if args.mirror_left_footed else ', '.join(args.mirror)})")
    else:
        model_side = annotations[args.label]
    model_labels = model_side.map(classes.index).to_numpy()
    logger.info(f"{len(clips)} clips, classes {dict(annotations[args.label].value_counts())}, device {device}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds = make_folds(annotations['group'].to_numpy(), labels, args)
    results, histories, predictions = [], [], []
    for fold in args.only_folds if args.only_folds is not None else range(args.folds):
        train, test = folds[fold]
        logger.info(f"Fold {fold + 1}/{args.folds}: {len(train)} training clips, {len(test)} held out")
        baselines = baseline_accuracy(foot, labels, train, test)
        for restarts in range(MAX_RESTARTS + 1):
            set_seed(args.seed + fold + 1000 * restarts)
            wandb_logger = None
            if args.wandb:
                run_name = args.run_name or args.output_dir.name
                suffix = f"_restart{restarts}" if restarts else ''
                wandb_logger = WandBLogger(f"{run_name}_fold{fold}{suffix}", group=run_name, config={
                    'fold': fold, 'train_clips': len(train), 'test_clips': len(test), 'device': device.type,
                    **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
            probabilities, history = train_fold(clips, model_labels, train, test, len(classes), args, device, wandb_logger,
                                                can_restart=args.restart_below is not None and restarts < MAX_RESTARTS)
            if probabilities is not None:
                break
            logger.info(f"Fold {fold + 1}: restart {restarts + 1} with another seed")
            if wandb_logger:
                wandb_logger.finish()
        swap = [classes.index(MIRRORED.get(name, name)) for name in classes]
        probabilities[mirrored[test]] = probabilities[mirrored[test]][:, swap]  # back to the original direction
        if wandb_logger:
            wandb_logger.log_summary({f"baseline/{name}": value for name, value in baselines.items()})
            wandb_logger.finish()
        results.append({'fold': fold, 'model': history[-1]['test_accuracy'], **baselines, 'restarts': restarts})
        histories += [{'fold': fold, **row} for row in history]
        held_out = annotations.loc[test, ['clip', args.label]].rename(columns={args.label: 'label'})
        predictions.append(held_out.assign(fold=fold, **{f"p_{c}": probabilities[:, i]
                                                         for i, c in enumerate(classes)}))
        logger.info(f"Fold {fold + 1}: " + ", ".join(f"{k} {v:.3f}" for k, v in results[-1].items() if k != 'fold'))
        # Saved after every fold, so an interrupted run keeps the finished ones.
        pd.DataFrame(histories).to_csv(args.output_dir / 'history.csv', index=False)
        pd.concat(predictions).to_csv(args.output_dir / 'predictions.csv', index=False)
        summary = {name: {'mean': round(float(np.mean([r[name] for r in results])), 4),
                          'std': round(float(np.std([r[name] for r in results])), 4)}
                   for name in ('model', 'foot_only', 'majority')}
        (args.output_dir / 'results.json').write_text(json.dumps(
            {'clips': len(clips), 'classes': classes, 'summary': summary, 'folds': results,
             'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, indent=2))
    logger.info("Summary: " + ", ".join(f"{k} {v['mean']:.3f} ± {v['std']:.3f}" for k, v in summary.items()))


if __name__ == '__main__':
    main()
