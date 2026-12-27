"""Does the geometry of the penalty, in metres on the pitch, tell the side of the shot?

It reads the camera calibrations of ``scripts/pose/extract_pitch.py`` and puts on the pitch, in metres:
the ball on the spot (from the ball boxes of ``save_kicker_crops.py``), the kicker's ankles (from
``extract_wholebody.py``) and the goalkeeper's feet (from ``extract_keeper.py``). Each point uses the calibration
of the nearest calibrated frame, at most ``--max_gap`` frames away.

Coordinates are turned so that the kicker shoots towards +x and +y is the kicker's left, then mirrored for
left-footed kickers so that +y is their natural side (left for a right-footer). Which way of the pitch is the
kicker's left is not assumed: it is measured on the data (``--check_hand``) from the camera side, which is the
kicker's left in diagonal clips and their right in lateral clips.

Ankles are not on the ground: seen from a broadcast camera about 11 degrees above the horizon, a point 10 cm high
lands half a metre too far from the camera. The camera position is recovered from the homographies (principal
point at the image centre) and ankles are projected at a fixed height instead: ``RUN_HEIGHT`` in the run-up,
``CONTACT_HEIGHT`` for the support foot.

The pose model often swaps left and right ankle when the kicking leg is on the camera side, so the support foot is
not taken from the labels: it is the ankle that moves less, on the pitch, in the last frames before the contact.

Clips where the ball, on the pitch, is more than ``--max_spot_error`` metres from the penalty spot are dropped:
the calibration of those is wrong.

Measures: run-up length, start position across, approach angle and speed in the last second, slowing down;
support ankle from the ball at the contact (along and across); goalkeeper position across the goal and off the
line at the contact, and their change in the last second.

It scores the same logistic regression as ``probe_wholebody.py`` (same clips and folds with ``--folds_from``):
``foot``, ``pitch`` (foot and kicker), ``pitch_keeper`` (foot, kicker and goalkeeper), and writes predictions for
``error_analysis.py --predictions`` in ``paths.wholebody_probe_dir/<name>``.

    python scripts/diagnostics/probe_pitch.py --check_hand
    python scripts/diagnostics/probe_pitch.py --name pitch_v1 --folds_from output/finetune/my_run/predictions.csv
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pose'))
from probe_wholebody import cross_validate, load_clips, natural_target, to_sides  # noqa: E402
from extract_pitch import PENALTY_SPOT_X, to_pitch  # noqa: E402

from penalty_visual.config.config import Config, add_config_option  # noqa: E402
from penalty_visual.utils import logger  # noqa: E402

L_ANKLE, R_ANKLE = 15, 16
FPS = 25.0
RUN_HEIGHT = 0.20  # metres: mean height of the two ankles while running
CONTACT_HEIGHT = 0.10  # metres: ankle of a foot on the ground
SUPPORT_FRAMES = 4  # last frames in which the support foot is still


def camera_position(homography: np.ndarray, frame_size: tuple) -> np.ndarray:
    """Camera (x, y, height) in pitch metres, assuming square pixels and the principal point at the centre."""
    height, width = frame_size
    centre = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]])
    to_image = centre @ np.linalg.inv(homography)
    a, b = to_image[:, 0], to_image[:, 1]
    # The first two columns of the rotation are orthogonal and equally long: least squares on 1 / focal².
    known = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
    target = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    inverse_square = (known @ target) / (known @ known)
    if not inverse_square > 0:
        return np.full(3, np.nan)
    scaled = np.diag([np.sqrt(inverse_square), np.sqrt(inverse_square), 1.0]) @ to_image
    scaled /= np.sqrt(np.linalg.norm(scaled[:, 0]) * np.linalg.norm(scaled[:, 1]))
    left, _, right = np.linalg.svd(np.c_[scaled[:, 0], scaled[:, 1], np.cross(scaled[:, 0], scaled[:, 1])])
    position = -(left @ right).T @ scaled[:, 2]
    return np.array([position[0], position[1], abs(position[2])])


def video_size(path: Path) -> tuple:
    """(height, width) of the frames."""
    capture = cv2.VideoCapture(str(path))
    size = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    capture.release()
    if not all(size):
        raise ValueError(f"Cannot read the frame size of {path}")
    return size


class Calibration:
    """Homographies of a clip, looked up by frame. ``frame_size`` is needed only for points above the ground."""

    def __init__(self, path: Path, max_gap: int, frame_size: Optional[tuple] = None):
        with np.load(path) as found:
            valid = np.isfinite(found['homographies'][:, 0, 0])
            self.frames, self.homographies = found['frame_indices'][valid], found['homographies'][valid]
            self.kick_frame = int(found['kick_frame'])
        self.max_gap = max_gap
        self.camera = np.full(3, np.nan)
        if frame_size is not None and len(self.homographies):
            # The camera turns and zooms but does not move: the median over the frames is more stable.
            cameras = np.array([camera_position(h, frame_size) for h in self.homographies])
            cameras = cameras[np.isfinite(cameras).all(axis=1)]
            if len(cameras):
                self.camera = np.median(cameras, axis=0)

    def project(self, frame: int, point, height: float = 0.0) -> np.ndarray:
        """A point of ``frame``, ``height`` metres above the pitch, seen from above, or NaN."""
        if not len(self.frames) or not np.isfinite(point).all():
            return np.full(2, np.nan)
        nearest = int(np.argmin(np.abs(self.frames - frame)))
        if abs(int(self.frames[nearest]) - frame) > self.max_gap:
            return np.full(2, np.nan)
        ground = to_pitch(self.homographies[nearest], point)[0]
        if not height:
            return ground
        # On the line from the ground point to the camera, at the given height.
        return ground + (self.camera[:2] - ground) * height / self.camera[2]

    def image_bottom(self, frame_size: tuple) -> np.ndarray:
        """Bottom centre of the image at the contact, on the pitch: the camera side of the scene."""
        height, width = frame_size
        return self.project(self.kick_frame - 1, np.array([width / 2, height - 1]))


def ball_on_pitch(calibration: Calibration, crop_file: Path) -> np.ndarray:
    """Median position of the resting ball in the last 12 frames before the kick."""
    with np.load(crop_file, allow_pickle=True) as crop:
        balls = crop['ball_boxes']
    kick = calibration.kick_frame
    points = [calibration.project(i, np.array([(balls[i, 0] + balls[i, 2]) / 2, balls[i, 3]]))
              for i in range(max(0, kick - 12), kick) if np.isfinite(balls[i]).all()]
    points = np.array([p for p in points if np.isfinite(p).all()])
    return np.median(points, axis=0) if len(points) else np.full(2, np.nan)


def frame_turn(ball: np.ndarray) -> float:
    """+1 if the kicker shoots towards +x (the ball is past the centre on +x), -1 otherwise."""
    return 1.0 if ball[0] > 0 else -1.0


def clip_measures(calibration: Calibration, ball: np.ndarray, hand: float, foot: str, kicker_file: Path,
                  keeper_file: Path) -> Dict:
    turn = frame_turn(ball)
    mirror = 1.0 if foot == 'right' else -1.0

    def local(point: np.ndarray) -> np.ndarray:
        """Pitch point to (along the shot, towards the natural side), from the ball."""
        d = (point - ball) * turn
        return np.array([d[0], d[1] * hand * mirror])

    measures = {'spot_error': float(np.linalg.norm(ball * turn - np.array([PENALTY_SPOT_X, 0.0])))}
    with np.load(kicker_file) as pose:
        keypoints, indices = pose['keypoints'], pose['frame_indices']
    ankles = np.array([local(calibration.project(int(i), (keypoints[t, L_ANKLE] + keypoints[t, R_ANKLE]) / 2,
                                                 RUN_HEIGHT))
                       for t, i in enumerate(indices)])
    valid = np.flatnonzero(np.isfinite(ankles[:, 0]))
    if len(valid) >= 2:
        first, last = valid[0], valid[-1]
        measures['run_length'] = float(np.linalg.norm(ankles[first]))
        measures['run_start_across'] = float(ankles[first, 1])
        recent = valid[valid >= last - 25]
        if len(recent) >= 2:
            a, b = recent[0], recent[-1]
            step = ankles[b] - ankles[a]
            measures['approach_angle'] = float(np.degrees(np.arctan2(step[1], step[0])))
            measures['approach_speed'] = float(np.linalg.norm(step) / max(1, b - a) * FPS)
        end = valid[valid >= last - 5]
        mid = valid[(valid >= last - 15) & (valid < last - 5)]
        if len(end) >= 2 and len(mid) >= 2:
            speed = lambda idx: np.linalg.norm(ankles[idx[-1]] - ankles[idx[0]]) / max(1, idx[-1] - idx[0]) * FPS
            measures['slowing'] = float(speed(mid) - speed(end))
    tail = range(max(0, len(indices) - SUPPORT_FRAMES), len(indices))
    tracks = {joint: np.array([local(calibration.project(int(indices[t]), keypoints[t, joint], CONTACT_HEIGHT))
                               for t in tail]) for joint in (L_ANKLE, R_ANKLE)}
    if len(tail) >= 2 and all(np.isfinite(track).all() for track in tracks.values()):
        path = {joint: np.linalg.norm(np.diff(track, axis=0), axis=1).sum() for joint, track in tracks.items()}
        support = min(path, key=path.get)
        kicking = R_ANKLE if support == L_ANKLE else L_ANKLE
        measures['labels_swapped'] = float(support != (L_ANKLE if foot == 'right' else R_ANKLE))
        along, across = np.median(tracks[support][-3:], axis=0)
        measures['support_along'], measures['support_across'] = float(along), float(across)
        measures['kick_across'] = float(tracks[kicking][-1, 1] - tracks[support][-1, 1])
    if keeper_file.exists():
        with np.load(keeper_file) as found:
            boxes, keeper_frames = found['keeper_boxes'], found['frame_indices']
        feet = np.array([local(calibration.project(int(i), np.array([(b[0] + b[2]) / 2, b[3]])))
                         for i, b in zip(keeper_frames, boxes)])
        valid = np.flatnonzero(np.isfinite(feet[:, 0]))
        if len(valid):
            last = valid[-1]
            goal_line = 52.5 - PENALTY_SPOT_X  # metres from the ball to the goal line
            measures['gk_across'] = float(feet[last, 1])
            measures['gk_off_line'] = float(goal_line - feet[last, 0])
            measures['gk_shift_across'] = float(feet[last, 1] - feet[valid[0], 1])
            recent = valid[valid >= last - 5]
            if len(recent) >= 2:
                measures['gk_speed_across'] = float((feet[recent[-1], 1] - feet[recent[0], 1]) /
                                                    max(1, recent[-1] - recent[0]) * FPS)
    return measures


def check_hand(clips: pd.DataFrame, paths, max_gap: int) -> Optional[float]:
    """Which sign of the pitch ``y`` is the kicker's left, from the camera side of each clip."""
    votes = []
    for row in clips.itertuples():
        file = paths.pitch_calibration_dir / f'{row.clip}.npz'
        if not file.exists() or row.camera_angle not in ('diagonal', 'lateral'):
            continue
        calibration = Calibration(file, max_gap)
        ball = ball_on_pitch(calibration, paths.kicker_crops_dir / f'{row.clip}.npz')
        bottom = calibration.image_bottom(video_size(paths.videos_dir / f'{row.clip}.mp4'))
        if not np.isfinite(ball).all() or not np.isfinite(bottom).all():
            continue
        camera_side = np.sign((bottom[1] - ball[1]) * frame_turn(ball))
        # The camera side is the kicker's left in diagonal clips, their right in lateral clips.
        votes.append(camera_side * (1 if row.camera_angle == 'diagonal' else -1))
    if not votes:
        return None
    votes = np.array(votes)
    logger.info(f"kicker's left is +y in {np.mean(votes > 0):.1%} of {len(votes)} clips")
    return float(np.sign(votes.sum()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--name', help='Output folder inside paths.wholebody_probe_dir')
    parser.add_argument('--check_hand', action='store_true', help='Only measure which way is the kicker\'s left')
    parser.add_argument('--hand', type=float, default=None, help='+1 or -1, from --check_hand')
    parser.add_argument('--folds_from', type=Path, help='predictions.csv of an earlier run: same clips and folds')
    parser.add_argument('--exclude_groups', nargs='+', default=None)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--max_gap', type=int, default=3, help='Frames to the nearest calibrated frame')
    parser.add_argument('--max_spot_error', type=float, default=1.5, help='Metres from the penalty spot')
    parser.add_argument('--C', type=float, default=0.1)
    args = parser.parse_args()
    paths = Config.from_yaml(args.config).paths
    clips = load_clips(paths, args)

    if args.check_hand:
        check_hand(clips, paths, args.max_gap)
        return
    if args.hand not in (1.0, -1.0) or not args.name:
        raise SystemExit("Give --name and --hand (+1 or -1, measured with --check_hand)")

    rows = []
    for row in clips.itertuples():
        file = paths.pitch_calibration_dir / f'{row.clip}.npz'
        kicker = paths.wholebody_keypoints_dir / f'{row.clip}.npz'
        measures = {}
        if file.exists() and kicker.exists():
            calibration = Calibration(file, args.max_gap, video_size(paths.videos_dir / f'{row.clip}.mp4'))
            ball = ball_on_pitch(calibration, paths.kicker_crops_dir / f'{row.clip}.npz')
            if np.isfinite(ball).all():
                measures = clip_measures(calibration, ball, args.hand, row.foot, kicker,
                                         paths.keeper_boxes_dir / f'{row.clip}.npz')
        rows.append({'clip': row.clip, **measures})
    features = clips.merge(pd.DataFrame(rows), on='clip', how='left')
    calibrated = features['spot_error'].notna()
    good = features['spot_error'] <= args.max_spot_error
    logger.info(f"{len(features)} clips: calibrated {int(calibrated.sum())}, ball on the spot (≤ {args.max_spot_error} m) "
                f"{int(good.sum())}; the others keep only the foot")
    measure_columns = [c for c in features.columns if c not in clips.columns and c not in ('spot_error', 'labels_swapped')]
    features.loc[~good, measure_columns] = np.nan

    output_dir = paths.wholebody_probe_dir / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_dir / 'features.csv', index=False)
    target = natural_target(features)
    univariate = [{'measure': c, 'clips': int(features[c].notna().sum()),
                   'auc_natural_side': roc_auc_score(target[features[c].notna()], features[c].dropna())}
                  for c in measure_columns if features[c].notna().sum() > 20]
    pd.DataFrame(univariate).sort_values('auc_natural_side').to_csv(output_dir / 'univariate.csv', index=False)

    features['left_footed'] = (features['foot'] == 'left').astype(float)
    keeper = [c for c in measure_columns if c.startswith('gk_')]
    kicker = [c for c in measure_columns if not c.startswith('gk_')]
    models = {'foot': ['left_footed'], 'pitch': ['left_footed', *kicker], 'pitch_keeper': ['left_footed', *kicker, *keeper]}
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
        {'clips': len(features), 'on_spot': int(good.sum()), 'summary': summary,
         'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, indent=2))


if __name__ == '__main__':
    main()
