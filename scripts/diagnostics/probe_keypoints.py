"""Clean the kicker pose keypoints before probing them for a direction signal.

A frame is kept ("valid") when it is usable (leg landmarks visible, see
``usable_frames``) and the skeleton sits where the kicker's body should be in
the tracked kicker box: hip midpoint in the central part of the box, ankles in
its lower part and below the hips. This drops poses of another player that
entered the crop and upside-down or collapsed skeletons.

Writes ``cleaning.json`` (per-clip counts) and ``cleaning.png`` (usable vs
valid frames per clip) to ``--output_dir``; with ``--show_rejected N`` also a
sheet with N rejected frames drawn on the video.

It also writes ``features.csv``: per clip, the median over valid frames of
the run-up and kick windows of body landmark positions (relative to the hip
midpoint, in torso lengths) and joint angles, plus the run-up direction from
the kicker box. With ``--probe``, it runs a 10-fold probe of the kick
direction on those features against baselines (majority class, foot only,
MViTv2 embeddings) on the same clips, and writes ``probe_results.json`` and
``probe_results.png``.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mediapipe as mp  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from penalty_visual.config.config import Config, add_config_option  # noqa: E402
from penalty_visual.processing.kicker_pose import LANDMARK_NAMES, usable_frames  # noqa: E402
from penalty_visual.processing.video_processor import VideoProcessor  # noqa: E402

HIPS = [LANDMARK_NAMES.index('left_hip'), LANDMARK_NAMES.index('right_hip')]
ANKLES = [LANDMARK_NAMES.index('left_ankle'), LANDMARK_NAMES.index('right_ankle')]

# Allowed positions, as fractions of the kicker box (0 = left/top, 1 = right/bottom).
HIP_X = (0.2, 0.8)
HIP_Y = (0.25, 0.75)
ANKLE_Y = (0.6, 1.15)


def box_coordinates(keypoints: np.ndarray, boxes: np.ndarray) -> tuple:
    """Keypoint x, y as fractions of each frame's kicker box."""
    x1, y1, x2, y2 = boxes.T
    nx = (keypoints[..., 0] - x1[:, None]) / (x2 - x1)[:, None]
    ny = (keypoints[..., 1] - y1[:, None]) / (y2 - y1)[:, None]
    return nx, ny


def in_box_frames(keypoints: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Frames whose hips and ankles sit where the kicker's body is in the box."""
    nx, ny = box_coordinates(keypoints, boxes)
    hip_x, hip_y, ankle_y = nx[:, HIPS].mean(1), ny[:, HIPS].mean(1), ny[:, ANKLES].mean(1)
    with np.errstate(invalid='ignore'):
        return ((hip_x >= HIP_X[0]) & (hip_x <= HIP_X[1]) & (hip_y >= HIP_Y[0]) & (hip_y <= HIP_Y[1])
                & (ankle_y >= ANKLE_Y[0]) & (ankle_y <= ANKLE_Y[1]) & (ankle_y > hip_y))


def valid_frames(keypoints: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    return usable_frames(keypoints) & in_box_frames(keypoints, boxes)


BODY = ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip', 'left_knee', 'right_knee',
        'left_ankle', 'right_ankle', 'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index']
BODY_IDX = [LANDMARK_NAMES.index(name) for name in BODY]
SHOULDERS = [LANDMARK_NAMES.index('left_shoulder'), LANDMARK_NAMES.index('right_shoulder')]
KNEES = [LANDMARK_NAMES.index('left_knee'), LANDMARK_NAMES.index('right_knee')]


def _line_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees of the segment a->b against the image horizontal."""
    return np.degrees(np.arctan2(b[..., 1] - a[..., 1], b[..., 0] - a[..., 0]))


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Inner angle in degrees at b between b->a and b->c."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def frame_features(keypoints: np.ndarray) -> tuple:
    """Per-frame pose features (T, F) and their names.

    Positions are relative to the hip midpoint, in torso lengths (shoulder
    midpoint to hip midpoint), so they do not depend on how large the kicker is
    in the frame. Angles are in degrees.
    """
    xy = keypoints[..., :2]
    hip_mid = xy[:, HIPS].mean(1)
    shoulder_mid = xy[:, SHOULDERS].mean(1)
    torso = np.linalg.norm(shoulder_mid - hip_mid, axis=-1)[:, None, None]
    rel = (xy[:, BODY_IDX] - hip_mid[:, None]) / torso
    names = [f"{name}_{axis}" for name in BODY for axis in 'xy']
    columns = [rel.reshape(len(xy), -1)]

    shoulder_angle = _line_angle(xy[:, SHOULDERS[0]], xy[:, SHOULDERS[1]])
    hip_angle = _line_angle(xy[:, HIPS[0]], xy[:, HIPS[1]])
    angles = {
        # 0 = upright; positive = upper body leaning to the image right.
        'torso_lean': np.degrees(np.arctan2(shoulder_mid[:, 0] - hip_mid[:, 0], hip_mid[:, 1] - shoulder_mid[:, 1])),
        'shoulder_line': shoulder_angle,
        'hip_line': hip_angle,
        'hip_shoulder_twist': (hip_angle - shoulder_angle + 180) % 360 - 180,
        'left_knee': _joint_angle(xy[:, HIPS[0]], xy[:, KNEES[0]], xy[:, ANKLES[0]]),
        'right_knee': _joint_angle(xy[:, HIPS[1]], xy[:, KNEES[1]], xy[:, ANKLES[1]]),
        'ankle_gap_x': (xy[:, ANKLES[1], 0] - xy[:, ANKLES[0], 0]) / torso[:, 0, 0],
    }
    names += list(angles)
    columns.append(np.stack(list(angles.values()), axis=1))
    return np.concatenate(columns, axis=1), names


def clip_features(data, valid: np.ndarray, runup_frames: int, mirror: bool = True) -> dict:
    """Median pose features over the valid frames of the run-up and kick windows, plus run-up direction.

    TV cameras film the kick from either side, so the kicker runs towards the
    screen left in some clips and towards the screen right in others. With
    ``mirror``, x is flipped in clips where the run-up goes towards the screen
    left, so that every run-up goes towards +x and features like "leaning
    right" mean the same thing in every clip. Landmark names and labels are
    unchanged: this changes the viewpoint, not the kick.
    """
    keypoints, boxes = data['keypoints'].copy(), data['kicker_boxes'].copy()
    height = np.median(boxes[:runup_frames, 3] - boxes[:runup_frames, 1])
    centre_x = (boxes[:runup_frames, 0] + boxes[:runup_frames, 2]) / 2
    mirrored = mirror and centre_x[-1] < centre_x[0]
    if mirrored:
        keypoints[..., 0] *= -1
        boxes[:, [0, 2]] = -boxes[:, [2, 0]]

    per_frame, names = frame_features(keypoints)
    windows = {'runup': np.arange(len(valid)) < runup_frames, 'kick': np.arange(len(valid)) >= runup_frames}
    features = {'mirrored': int(mirrored)}
    for window, mask in windows.items():
        frames = valid & mask
        features[f"n_valid_{window}"] = int(frames.sum())
        medians = np.nanmedian(per_frame[frames], axis=0) if frames.any() else np.full(len(names), np.nan)
        features.update({f"{window}_{name}": float(value) for name, value in zip(names, medians)})
    # Run-up direction from the kicker box, which is tracked in every frame (no pose needed).
    runup = boxes[:runup_frames]
    features['runup_dx'] = float(((runup[-1, 0] + runup[-1, 2]) - (runup[0, 0] + runup[0, 2])) / 2 / height)
    features['runup_dy'] = float((runup[-1, 3] - runup[0, 3]) / height)
    return features


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each feature to its training-fold 1st-99th percentile range."""

    def fit(self, X, y=None):
        self.low_, self.high_ = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)


def linear_probe(seed: int):
    """Imputation, outlier clipping, scaling and a logistic regression whose C is chosen by inner CV."""
    return make_pipeline(SimpleImputer(strategy='median'), Winsorizer(), StandardScaler(),
                         LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1.0], max_iter=5000, random_state=seed))


def forest_probe(seed: int):
    return make_pipeline(SimpleImputer(strategy='median'),
                         RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=seed))


def cv_accuracy(model, X: np.ndarray, y: np.ndarray, folds: StratifiedKFold) -> dict:
    scores = cross_val_score(model, X, y, cv=folds, scoring='accuracy')
    return {'mean': round(float(scores.mean()), 4), 'std': round(float(scores.std()), 4)}


def load_embeddings(directory: Path, clips: list) -> np.ndarray:
    rows = []
    for clip in clips:
        data = np.load(directory / f"{clip}.npz", allow_pickle=True)
        rows.append(np.concatenate([data['running_embeddings'].ravel(), data['kicking_embeddings'].ravel()]))
    return np.stack(rows)


def run_probe(features: pd.DataFrame, annotations: pd.DataFrame, embeddings_dir: Path, min_frames: int,
              folds_n: int, permutations: int, seed: int) -> dict:
    """10-fold accuracy of pose features against baselines, on the clips with enough valid frames."""
    annotations = annotations.assign(clip=annotations['video_file'].str.replace('.mp4', '', regex=False))
    data = features[features['n_valid'] >= min_frames].merge(annotations, on='clip')
    data = data[[(embeddings_dir / f"{clip}.npz").exists() for clip in data['clip']]].reset_index(drop=True)
    pose_columns = [c for c in features.columns if c not in ('clip', 'n_valid', 'n_valid_runup', 'n_valid_kick', 'mirrored')]
    pose = data[pose_columns].to_numpy(dtype=float)
    foot = OneHotEncoder(sparse_output=False).fit_transform(data[['foot']])
    embeddings = load_embeddings(embeddings_dir, data['clip'].tolist())

    results = {'clips': len(data), 'class_counts': data['side'].value_counts().to_dict(), 'tasks': {}}
    for task, mask in [('3 classes', np.ones(len(data), bool)), ('left vs right', data['side'].ne('center').to_numpy())]:
        y = data.loc[mask, 'side'].to_numpy()
        folds = StratifiedKFold(n_splits=folds_n, shuffle=True, random_state=seed)
        embedding_probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed))
        scores = {
            'majority': cv_accuracy(DummyClassifier(strategy='most_frequent'), foot[mask], y, folds),
            'foot only': cv_accuracy(LogisticRegression(), foot[mask], y, folds),
            'MViTv2 embeddings': cv_accuracy(embedding_probe, embeddings[mask], y, folds),
            'pose (linear)': cv_accuracy(linear_probe(seed), pose[mask], y, folds),
            'pose + foot (linear)': cv_accuracy(linear_probe(seed), np.hstack([pose[mask], foot[mask]]), y, folds),
            'pose (random forest)': cv_accuracy(forest_probe(seed), pose[mask], y, folds),
        }
        # Permutation test: how often shuffled labels score as well as the real ones.
        _, _, p_value = permutation_test_score(linear_probe(seed), pose[mask], y, cv=folds, n_permutations=permutations,
                                               scoring='accuracy', random_state=seed, n_jobs=-1)
        results['tasks'][task] = {'n': int(mask.sum()), 'scores': scores,
                                  'pose_linear_permutation_p': round(float(p_value), 4)}
        print(task, json.dumps(results['tasks'][task], indent=1))
    return results


def plot_probe(results: dict, path: Path) -> None:
    tasks = list(results['tasks'])
    fig, axes = plt.subplots(1, len(tasks), figsize=(11, 4.2), sharey=True)
    for ax, task in zip(axes, tasks):
        scores = results['tasks'][task]['scores']
        names = list(scores)
        means = [100 * scores[n]['mean'] for n in names]
        stds = [100 * scores[n]['std'] for n in names]
        colors = ['#9aa5b1'] * 3 + ['#2a6fdb'] * 3
        ax.barh(names, means, xerr=stds, color=colors, error_kw={'ecolor': '#555', 'lw': 1})
        ax.axvline(means[0], color='#555', ls='--', lw=1)
        for i, m in enumerate(means):
            ax.text(m + stds[i] + 1, i, f"{m:.1f}%", va='center', fontsize=9)
        ax.set_title(f"{task} (n={results['tasks'][task]['n']})")
        ax.set_xlabel('10-fold accuracy (%)')
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f"Kick direction probe on {results['clips']} clips (grey: baselines, blue: pose; dashed: majority)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)


def draw_rejected(rejected: list, videos_dir: Path, keypoints_dir: Path, tile: int = 320) -> np.ndarray:
    """Draw skeleton and kicker box on rejected frames, cropped around the box."""
    tiles = []
    for clip, t in rejected:
        data = np.load(keypoints_dir / f"{clip}.npz", allow_pickle=True)
        with VideoProcessor(str(videos_dir / f"{clip}.mp4")) as vp:
            frame = vp.extract_all_frames_as_array()[int(data['frame_indices'][t])].copy()
        x1, y1, x2, y2 = data['kicker_boxes'][t].astype(int)
        kp = data['keypoints'][t]
        for a, b in mp.solutions.pose.POSE_CONNECTIONS:
            if kp[a, 3] > 0.3 and kp[b, 3] > 0.3:
                cv2.line(frame, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), (255, 128, 0), 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        h, w = y2 - y1, x2 - x1
        cx1, cy1 = max(0, x1 - w), max(0, y1 - h // 2)
        patch = frame[cy1:min(frame.shape[0], y2 + h // 2), cx1:min(frame.shape[1], x2 + w)]
        scale = tile / max(patch.shape[:2])
        patch = cv2.resize(patch, (int(patch.shape[1] * scale), int(patch.shape[0] * scale)))
        canvas = np.zeros((tile, tile, 3), np.uint8)
        canvas[:patch.shape[0], :patch.shape[1]] = patch
        cv2.putText(canvas, f"{clip[-3:]} t={t}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(canvas)
    rows = [np.hstack(tiles[i:i + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[i:i + 4])))
            for i in range(0, len(tiles), 4)]
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--keypoints_dir', help='Default: paths.keypoints_dir in the config')
    parser.add_argument('--output_dir', help='Default: paths.keypoints_probe_dir in the config')
    parser.add_argument('--min_frames', type=int, default=24, help='Valid frames a clip needs to be kept')
    parser.add_argument('--show_rejected', type=int, default=0, help='Draw this many rejected frames')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--probe', action='store_true', help='Also run the direction probe on the features')
    parser.add_argument('--annotations', help='Default: paths.annotations_file in the config')
    parser.add_argument('--embeddings_dir', help='MViTv2 embeddings for the comparison. '
                                                 'Default: paths.embeddings_dir in the config')
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--permutations', type=int, default=200)
    parser.add_argument('--no_mirror', action='store_true',
                        help='Keep screen coordinates instead of aligning every run-up towards +x')
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    keypoints_dir = Path(args.keypoints_dir or config.paths.keypoints_dir)
    output_dir = Path(args.output_dir or config.paths.keypoints_probe_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runup_frames = config.embedding.runup_frames
    per_clip, rejected, feature_rows = {}, [], []
    for path in sorted(keypoints_dir.glob('*.npz')):
        data = np.load(path, allow_pickle=True)
        usable = usable_frames(data['keypoints'])
        valid = usable & in_box_frames(data['keypoints'], data['kicker_boxes'])
        per_clip[path.stem] = {'usable': int(usable.sum()), 'valid': int(valid.sum())}
        rejected += [(path.stem, int(t)) for t in np.where(usable & ~valid)[0]]
        feature_rows.append({'clip': path.stem, 'n_valid': int(valid.sum()),
                             **clip_features(data, valid, runup_frames, mirror=not args.no_mirror)})
    pd.DataFrame(feature_rows).to_csv(output_dir / 'features.csv', index=False)

    usable = np.array([c['usable'] for c in per_clip.values()])
    valid = np.array([c['valid'] for c in per_clip.values()])
    summary = {
        'clips': len(per_clip),
        'usable_frames': int(usable.sum()), 'valid_frames': int(valid.sum()),
        'rejected_frames': int(usable.sum() - valid.sum()),
        'clips_with_min_usable': int((usable >= args.min_frames).sum()),
        'clips_with_min_valid': int((valid >= args.min_frames).sum()),
        'clips_touched': int((valid < usable).sum()),
        'min_frames': args.min_frames,
    }
    (output_dir / 'cleaning.json').write_text(json.dumps({'summary': summary, 'clips': per_clip}, indent=1))
    print(json.dumps(summary, indent=1))

    bins = [0, 1, 12, 24, 40, 48, 49]
    labels = ['0', '1–11', '12–23', '24–39', '40–47', '48']
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for offset, values, color, name in [(-0.2, usable, '#9aa5b1', 'Usable (legs visible)'),
                                        (0.2, valid, '#2a6fdb', 'Valid (usable + skeleton in kicker box)')]:
        counts = np.histogram(values, bins)[0]
        ax.bar(x + offset, counts, 0.38, color=color, label=name)
        for i, c in enumerate(counts):
            ax.text(x[i] + offset, c + 3, c, ha='center', fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_xlabel('Frames per clip (out of 48)')
    ax.set_ylabel('Clips')
    ax.set_title(f"Frame cleaning on {len(per_clip)} clips")
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(output_dir / 'cleaning.png', dpi=120)

    if args.probe:
        results = run_probe(pd.DataFrame(feature_rows), 
                            pd.read_csv(args.annotations or config.paths.annotations_file),
                            Path(args.embeddings_dir or config.paths.embeddings_dir),
                            args.min_frames, args.folds, args.permutations, args.seed)
        (output_dir / 'probe_results.json').write_text(json.dumps(results, indent=1))
        plot_probe(results, output_dir / 'probe_results.png')

    if args.show_rejected and rejected:
        rng = np.random.default_rng(args.seed)
        picks = [rejected[i] for i in sorted(rng.choice(len(rejected), min(args.show_rejected, len(rejected)),
                                                         replace=False))]
        sheet = draw_rejected(picks, Path(config.paths.videos_dir), keypoints_dir)
        cv2.imwrite(str(output_dir / 'rejected_examples.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == '__main__':
    main()
