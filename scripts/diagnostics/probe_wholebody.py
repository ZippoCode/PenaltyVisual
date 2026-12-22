"""Does the kicker's body before the contact tell the side of the shot? A probe on the whole-body pose.

It reads the poses of ``scripts/pose/extract_wholebody.py``, turns each clip into a few body measures
and scores a logistic regression with the same cross-validation as ``run_train_kfold.py`` (same clips,
same groups, same folds), next to the kicking foot alone.

The measures are taken in the kicker's own frame, so that every camera angle speaks the same language:
``u`` is the direction of the run-up (hip motion in the last frames) and ``v`` points to the kicker's
left. In the image the kicker's left is the side towards the camera for ``diagonal`` clips, away from it
for ``lateral`` clips and to the left of the screen for ``frontal`` clips (camera behind the kicker);
``side`` clips are left out. For left-footed kickers every left-right measure is mirrored, so the
model always answers the same question: natural side (left for a right-footer) or the other one.
Lengths are divided by the height of the kicker box at the contact. Mostly vertical vectors (trunk, support
leg) use only their horizontal part in the image, so that a straight body does not look leaning in oblique views.

Measures (at the contact, the last frame before the kick, unless said otherwise):
hips and shoulders lines (``hip_u``, ``hip_v``, ``shoulder_u``, ``shoulder_v``), trunk lean
(``trunk_u``, ``trunk_v``), support ankle from the hips (``support_u``, ``support_v``), kicking ankle
from the support ankle (``kick_u``, ``kick_v``), support foot direction heel to big toe
(``support_foot_u``, ``support_foot_v``), their change over the last ``--recent`` frames
(``d_*``), hip speed along and across the run-up (``speed_u``, ``speed_v``) and the bend of the
run-up between the earlier and the last part (``run_bend``).

When ``paths.keeper_boxes_dir`` and ``paths.keeper_keypoints_dir`` have the goalkeeper of a clip
(``scripts/pose/extract_keeper.py``), goalkeeper measures are added, with the prefix ``gk_``: position from the
goal centre (``gk_offset_v``), shift and speed across the goal in the last second and frames (``gk_shift_v``,
``gk_speed_v``), crouch (``gk_crouch``: box height at the contact over the earlier one), trunk lean and weight
over the feet across the goal (``gk_trunk_v``, ``gk_weight_v``, and their changes), stance and arm width.
Two more models use them: ``keeper`` (foot and goalkeeper) and ``pose_keeper`` (foot, kicker and goalkeeper).

Writes to ``paths.wholebody_probe_dir/<name>``: ``features.csv``, ``univariate.csv`` (AUC of each
measure alone, exploratory) and one folder per model (``foot``, ``pose``, ``foot_pose``) with
``predictions.csv`` in the format of ``run_train_kfold.py``, for ``error_analysis.py --predictions``.

    python scripts/diagnostics/probe_wholebody.py --name wholebody_v1 --exclude_groups g706 g707
    python scripts/diagnostics/probe_wholebody.py --name wholebody_v1 --folds_from path/to/predictions.csv
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.utils import logger

# COCO-WholeBody indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 5, 6, 11, 12, 15, 16
L_BIG_TOE, L_HEEL, R_BIG_TOE, R_HEEL = 17, 19, 20, 22
LEFT_SIGN = {'diagonal': 1.0, 'lateral': -1.0}  # +1: the kicker's left is towards the camera
CLASSES = ['left', 'right']


def unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else np.full(2, np.nan)


def run_axes(hips: np.ndarray, camera: str, recent: int) -> Optional[tuple]:
    """``u`` along the run-up and ``v`` to the kicker's left, in image coordinates (y down)."""
    valid = np.flatnonzero(np.isfinite(hips[:, 0]))
    if len(valid) < 2:
        return None
    last = valid[-1]
    first = valid[valid >= last - recent][0] if (valid >= last - recent).sum() > 1 else valid[0]
    u = unit(hips[last] - hips[first])
    if not np.isfinite(u).all():
        return None
    normal = np.array([-u[1], u[0]])
    if camera == 'frontal':
        v = normal if normal[0] < 0 else -normal  # screen left
    else:
        towards_camera = normal if normal[1] > 0 else -normal  # down the screen
        v = towards_camera * LEFT_SIGN[camera]
    return u, v


def clip_measures(keypoints: np.ndarray, boxes: np.ndarray, camera: str, foot: str, recent: int) -> Dict:
    """The body measures of one clip; NaN where the needed points are missing."""
    middle = lambda a, b: (keypoints[:, a] + keypoints[:, b]) / 2
    hips, shoulders = middle(L_HIP, R_HIP), middle(L_SHOULDER, R_SHOULDER)
    axes = run_axes(hips, camera, recent)
    if axes is None:
        return {}
    u, v = axes
    mirror = 1.0 if foot == 'right' else -1.0  # left-footers: their natural side is their right
    support, kicking = (L_ANKLE, R_ANKLE) if foot == 'right' else (R_ANKLE, L_ANKLE)
    toe, heel = (L_BIG_TOE, L_HEEL) if foot == 'right' else (R_BIG_TOE, R_HEEL)
    height = boxes[-1, 3] - boxes[-1, 1]

    def project(vectors: np.ndarray, scale: float = height) -> tuple:
        return vectors @ u / scale, mirror * (vectors @ v) / scale

    def project_upright(vectors: np.ndarray) -> tuple:
        """For vectors that are mostly vertical (trunk, leg): only their horizontal part in the image.

        Projected on ``u`` and ``v``, a vertical vector would look like a lean wherever the axes point down the
        screen, as in oblique views; its horizontal part is a lean in every view.
        """
        horizontal = vectors[:, 0]
        return horizontal * np.sign(u[0]) / height, mirror * horizontal * np.sign(v[0]) / height

    per_frame = {}
    per_frame['hip_u'], per_frame['hip_v'] = project(keypoints[:, L_HIP] - keypoints[:, R_HIP])
    per_frame['shoulder_u'], per_frame['shoulder_v'] = project(keypoints[:, L_SHOULDER] - keypoints[:, R_SHOULDER])
    per_frame['trunk_u'], per_frame['trunk_v'] = project_upright(shoulders - hips)
    per_frame['support_u'], per_frame['support_v'] = project_upright(keypoints[:, support] - hips)
    per_frame['kick_u'], per_frame['kick_v'] = project(keypoints[:, kicking] - keypoints[:, support])
    foot_vector = keypoints[:, toe] - keypoints[:, heel]
    length = np.linalg.norm(foot_vector, axis=1)
    per_frame['support_foot_u'], per_frame['support_foot_v'] = project(foot_vector / length[:, None], 1.0)

    last = len(keypoints) - 1
    start = max(0, last - recent)
    measures = {name: values[last] for name, values in per_frame.items()}
    for name, values in per_frame.items():
        measures[f'd_{name}'] = values[last] - values[start]
    speed_u, speed_v = project(hips[last] - hips[start])
    measures['speed_u'], measures['speed_v'] = speed_u / max(1, last - start), speed_v / max(1, last - start)
    early = hips[: max(0, start - recent)]
    early = early[np.isfinite(early[:, 0])]
    if len(early) >= 2:
        before = unit(early[-1] - early[0])  # direction of the earlier run-up, positive towards the kicker's left
        measures['run_bend'] = mirror * float(np.arctan2(before @ v, before @ u))
    else:
        measures['run_bend'] = np.nan
    return measures


L_WRIST, R_WRIST = 9, 10


def last_valid(values: np.ndarray) -> Optional[int]:
    valid = np.flatnonzero(np.isfinite(values.reshape(len(values), -1)).all(axis=1))
    return int(valid[-1]) if len(valid) else None


def keeper_measures(kicker_keypoints: np.ndarray, camera: str, foot: str, recent: int, boxes_file: Path,
                    pose_file: Path) -> Dict:
    """Goalkeeper measures, in the kicker's frame (``v`` towards the kicker's left, mirrored for left-footers).

    Positions are divided by the goal width, body measures by the goalkeeper box height.
    """
    hips = (kicker_keypoints[:, L_HIP] + kicker_keypoints[:, R_HIP]) / 2
    axes = run_axes(hips, camera, recent)
    if axes is None or not boxes_file.exists():
        return {}
    _, v = axes
    mirror = 1.0 if foot == 'right' else -1.0
    with np.load(boxes_file) as found:
        goals, keepers = found['goal_boxes'], found['keeper_boxes']
    centre = lambda boxes: np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    keeper_centre, goal_centre = centre(keepers), centre(goals)
    last = last_valid(keepers)
    if last is None:
        return {}
    goal_width = goals[last, 2] - goals[last, 0]
    first = int(np.flatnonzero(np.isfinite(keepers[:, 0]))[0])
    start = max(first, last - recent)
    side = lambda vector: mirror * float(vector @ v) / goal_width
    heights = keepers[:, 3] - keepers[:, 1]
    measures = {'gk_offset_v': side(keeper_centre[last] - goal_centre[last]),
                'gk_shift_v': side(keeper_centre[last] - keeper_centre[first]),
                'gk_speed_v': side(keeper_centre[last] - keeper_centre[start]) / max(1, last - start),
                'gk_crouch': float(heights[last] / np.nanmedian(heights[: max(1, len(heights) // 2)]))}
    if pose_file.exists():
        with np.load(pose_file) as pose:
            points = pose['keypoints']
        frame = last_valid(points)
        if frame is not None:
            height = heights[frame]
            middle = lambda a, b: (points[:, a] + points[:, b]) / 2
            hips_k, shoulders_k, ankles_k = middle(L_HIP, R_HIP), middle(L_SHOULDER, R_SHOULDER), middle(L_ANKLE, R_ANKLE)
            # Horizontal part only: these vectors are mostly vertical (see clip_measures).
            trunk = mirror * (shoulders_k - hips_k)[:, 0] * np.sign(v[0]) / height
            weight = mirror * (hips_k - ankles_k)[:, 0] * np.sign(v[0]) / height
            before = max(0, frame - recent)
            measures.update({
                'gk_trunk_v': trunk[frame], 'gk_weight_v': weight[frame],
                'gk_d_trunk_v': trunk[frame] - trunk[before], 'gk_d_weight_v': weight[frame] - weight[before],
                'gk_stance': float(np.linalg.norm(points[frame, L_ANKLE] - points[frame, R_ANKLE]) / height),
                'gk_arms': float(np.linalg.norm(points[frame, L_WRIST] - points[frame, R_WRIST]) / height)})
    return measures


def load_clips(paths, args) -> pd.DataFrame:
    """The clips of ``run_train_kfold.py --classes left right``, in its order, with group and fold."""
    annotations = pd.read_csv(paths.annotations_file)
    annotations['clip'] = annotations['video_file'].map(lambda name: Path(name).stem)
    annotations = annotations.merge(pd.read_csv(paths.clip_groups_file), on='video_file', how='left', validate='1:1')
    annotations = annotations[~annotations['group'].isin(args.exclude_groups or [])]
    annotations = annotations[[(paths.kicker_crops_dir / f'{clip}.npz').exists() for clip in annotations['clip']]]
    annotations = annotations[annotations['side'].isin(CLASSES)].reset_index(drop=True)
    labels = annotations['side'].map(CLASSES.index).to_numpy()
    if args.folds_from:
        # Same clips and folds as an earlier run, for a paired comparison.
        earlier = pd.read_csv(args.folds_from)[['clip', 'fold']]
        missing = set(earlier['clip']) - set(annotations['clip'])
        if missing:
            raise SystemExit(f"Clips of {args.folds_from} missing here: {', '.join(sorted(missing))}")
        return annotations.merge(earlier, on='clip', how='inner')
    annotations['fold'] = -1
    for fold, (_, test) in enumerate(StratifiedGroupKFold(args.folds).split(labels, labels, annotations['group'])):
        annotations.loc[test, 'fold'] = fold
    return annotations


def natural_target(table: pd.DataFrame) -> np.ndarray:
    """1 when the shot goes to the kicker's natural side: left for a right-footer, right for a left-footer."""
    return ((table['foot'] == 'right') == (table['side'] == 'left')).astype(int).to_numpy()


def cross_validate(table: pd.DataFrame, columns: List[str], C: float) -> np.ndarray:
    """Out-of-fold probability of the natural side."""
    target, probability = natural_target(table), np.full(len(table), np.nan)
    for fold in sorted(table['fold'].unique()):
        train, test = table['fold'] != fold, table['fold'] == fold
        model = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(),
                              LogisticRegression(C=C, max_iter=1000))
        model.fit(table.loc[train, columns].to_numpy(dtype=float), target[train])
        probability[test] = model.predict_proba(table.loc[test, columns].to_numpy(dtype=float))[:, 1]
    return probability


def to_sides(table: pd.DataFrame, natural: np.ndarray) -> pd.DataFrame:
    """Predictions in the format of ``run_train_kfold.py``."""
    p_left = np.where(table['foot'] == 'right', natural, 1 - natural)
    return pd.DataFrame({'clip': table['clip'], 'label': table['side'], 'fold': table['fold'],
                         'p_left': p_left, 'p_right': 1 - p_left})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--name', required=True, help='Output folder inside paths.wholebody_probe_dir')
    parser.add_argument('--exclude_groups', nargs='+', default=None, help='As in run_train_kfold.py')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--folds_from', type=Path,
                        help='predictions.csv of an earlier run: use exactly its clips and folds')
    parser.add_argument('--recent', type=int, default=5, help='Frames before the contact used for the changes')
    parser.add_argument('--C', type=float, default=0.1, help='Inverse strength of the L2 penalty')
    args = parser.parse_args()
    paths = Config.from_yaml(args.config).paths

    clips = load_clips(paths, args)
    rows = []
    for row in clips.itertuples():
        pose_file = paths.wholebody_keypoints_dir / f'{row.clip}.npz'
        measures = {}
        if pose_file.exists() and row.camera_angle in ('diagonal', 'lateral', 'frontal'):
            with np.load(pose_file) as pose:
                measures = clip_measures(pose['keypoints'], pose['boxes'], row.camera_angle, row.foot, args.recent)
                measures.update(keeper_measures(pose['keypoints'], row.camera_angle, row.foot, args.recent,
                                                paths.keeper_boxes_dir / f'{row.clip}.npz',
                                                paths.keeper_keypoints_dir / f'{row.clip}.npz'))
        rows.append({'clip': row.clip, **measures})
    features = clips.merge(pd.DataFrame(rows), on='clip', how='left')
    pose_columns = [column for column in features.columns if column not in clips.columns]
    has_pose = features[pose_columns].notna().any(axis=1) if pose_columns else pd.Series(False, index=features.index)
    logger.info(f"{len(features)} clips, {int(has_pose.sum())} with pose measures")
    if not pose_columns or has_pose.sum() < 2 * args.folds:
        raise SystemExit("Too few clips with a pose: run scripts/pose/extract_wholebody.py first")

    output_dir = paths.wholebody_probe_dir / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_dir / 'features.csv', index=False)
    target = natural_target(features)
    univariate = [{'measure': column, 'clips': int(features[column].notna().sum()),
                   'auc_natural_side': roc_auc_score(target[features[column].notna()], features[column].dropna())}
                  for column in pose_columns if features[column].notna().sum() > 20]
    pd.DataFrame(univariate).sort_values('auc_natural_side').to_csv(output_dir / 'univariate.csv', index=False)

    features['left_footed'] = (features['foot'] == 'left').astype(float)
    keeper_columns = [column for column in pose_columns if column.startswith('gk_')]
    kicker_columns = [column for column in pose_columns if not column.startswith('gk_')]
    models = {'foot': ['left_footed'], 'pose': kicker_columns, 'foot_pose': ['left_footed', *kicker_columns]}
    if keeper_columns:
        models.update({'keeper': ['left_footed', *keeper_columns],
                       'pose_keeper': ['left_footed', *kicker_columns, *keeper_columns]})
    summary = {}
    for name, columns in models.items():
        predictions = to_sides(features, cross_validate(features, columns, args.C))
        (output_dir / name).mkdir(exist_ok=True)
        predictions.to_csv(output_dir / name / 'predictions.csv', index=False)
        correct = (predictions['p_left'] > 0.5) == (predictions['label'] == 'left')
        summary[name] = {'accuracy': round(float(correct.mean()), 4),
                         'auc': round(float(roc_auc_score(predictions['label'] == 'left', predictions['p_left'])), 4)}
        logger.info(f"{name}: accuracy {summary[name]['accuracy']:.3f}, AUC {summary[name]['auc']:.3f}")
    (output_dir / 'results.json').write_text(json.dumps(
        {'clips': len(features), 'with_pose': int(has_pose.sum()), 'summary': summary,
         'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, indent=2))


if __name__ == '__main__':
    main()
