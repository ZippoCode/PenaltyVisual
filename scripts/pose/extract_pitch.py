"""Calibrate the broadcast camera in the frames before the kick: from image pixels to metres on the pitch.

The calibration is done by No Bells Just Whistles (Gutiérrez-Pérez and Agudo, CVPRW 2024), which detects
pitch keypoints and lines and estimates the camera. Its code is GPL v2, so it is not part of this repository:
clone it into ``paths.calibration_repo_dir`` and put its weights in ``paths.calibration_weights_dir``
(repository, commit and weight names in the ``pitch`` section of the config).

For each clip it calibrates every ``pitch.every`` frames of the last ``pitch.frames`` before the kick, the
contact included, and keeps the homography of the pitch plane: image pixels to metres, with the origin at the
centre spot, ``x`` along the length (the goal lines at x = ±52.5) and ``y`` across. ``side`` clips are left out,
and ``frontal`` ones too: on a test of 20 clips the calibration matched the pitch in 15 of 16 diagonal and
lateral clips, in none of 4 frontal ones.

One ``<clip>.npz`` per clip goes to ``paths.pitch_calibration_dir`` with ``frame_indices`` (K,),
``homographies`` (K, 3, 3, NaN where the calibration failed) and ``kick_frame``.

    python scripts/pose/extract_pitch.py --clips penalty_012 penalty_013

The whole dataset runs on a GPU on Modal: ``scripts/pose/run_pitch_modal.py``.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import yaml

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.processing.video_processor import VideoProcessor
from penalty_visual.utils import logger

CAMERAS = ('diagonal', 'lateral')
PENALTY_SPOT_X = 52.5 - 11.0  # metres from the centre spot


class PitchCalibrator:
    """A thin wrapper around the No Bells Just Whistles inference code."""

    def __init__(self, repo_dir: Path, weights_dir: Path, settings: dict, device: str):
        sys.path.insert(0, str(repo_dir))
        import torchvision.transforms as transforms
        import inference as nbjw
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l
        from utils.utils_calib import FramebyFrameCalib
        nbjw.device, nbjw.transform2 = device, transforms.Resize((540, 960))
        self.nbjw, self.calibration_class, self.settings = nbjw, FramebyFrameCalib, settings
        self.keypoints = self._load(get_cls_net, repo_dir / 'config' / 'hrnetv2_w48.yaml',
                                    weights_dir / settings['weights_keypoints'], device)
        self.lines = self._load(get_cls_net_l, repo_dir / 'config' / 'hrnetv2_w48_l.yaml',
                                weights_dir / settings['weights_lines'], device)

    @staticmethod
    def _load(builder, config_file: Path, weights: Path, device: str):
        with open(config_file, encoding='utf-8') as f:
            model = builder(yaml.safe_load(f))
        model.load_state_dict(torch.load(weights, map_location=device))
        return model.to(device).eval()

    def homography(self, frame: np.ndarray) -> np.ndarray:
        """Image pixels to pitch metres (origin at the centre spot), or NaN if the calibration fails."""
        calibration = self.calibration_class(iwidth=frame.shape[1], iheight=frame.shape[0], denormalize=True)
        params = self.nbjw.inference(calibration, frame, self.keypoints, self.lines,
                                     self.settings['keypoint_threshold'], self.settings['line_threshold'])
        if params is None:
            return np.full((3, 3), np.nan)
        # World (x, y, z, 1) to image, with the origin at the centre spot (NBJW subtracts 52.5 and 34 from its
        # corner-based field model before projecting). On the pitch plane z = 0 it reduces to a homography.
        projection = self.nbjw.projection_from_cam_params(params)
        to_image = projection[:, [0, 1, 3]]
        try:
            to_pitch = np.linalg.inv(to_image)
        except np.linalg.LinAlgError:
            return np.full((3, 3), np.nan)
        return to_pitch / to_pitch[2, 2]


def to_pitch(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, 2) image points to (N, 2) pitch metres."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    projected = np.c_[points, np.ones(len(points))] @ homography.T
    return projected[:, :2] / projected[:, 2:3]


def clip_pitch(video: Path, kick_frame: int, calibrator: PitchCalibrator, frames: int, every: int) -> dict:
    with VideoProcessor(str(video)) as processor:
        images = processor.extract_all_frames_as_array()
    start = max(0, kick_frame - frames)
    indices = sorted({*range(kick_frame - 1, start - 1, -every)})
    homographies = np.stack([calibrator.homography(images[i]) for i in indices])
    return {'frame_indices': np.array(indices), 'homographies': homographies, 'kick_frame': kick_frame}


def clips_to_do(paths) -> List[str]:
    """Diagonal and lateral clips with a crop and a checked kick frame."""
    kicks = pd.read_csv(paths.kick_frames_file)
    kicks = kicks[kicks['status'] != 'no_kicker']
    cameras = pd.read_csv(paths.annotations_file).set_index('video_file')['camera_angle']
    return [Path(name).stem for name in kicks['video_file']
            if cameras.get(name) in CAMERAS and (paths.kicker_crops_dir / f'{Path(name).stem}.npz').exists()]


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--clips', nargs='+', default=None, help='Only these clips, e.g. penalty_012')
    parser.add_argument('--device', default='cpu', help='cpu, mps or cuda')
    parser.add_argument('--force', action='store_true', help='Redo clips that already have an output file')
    args = parser.parse_args(argv)
    paths = Config.from_yaml(args.config).paths
    with open(args.config, encoding='utf-8') as f:
        settings = yaml.safe_load(f)['pitch']

    kicks = pd.read_csv(paths.kick_frames_file).set_index('video_file')['kick_frame']
    clips = clips_to_do(paths)
    if args.clips:
        clips = [clip for clip in clips if clip in set(args.clips)]
    output_dir = paths.pitch_calibration_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    calibrator = PitchCalibrator(paths.calibration_repo_dir, paths.calibration_weights_dir, settings, args.device)
    start, done, failed = time.time(), 0, []
    for i, clip in enumerate(clips, 1):
        output = output_dir / f'{clip}.npz'
        if output.exists() and not args.force:
            continue
        try:
            result = clip_pitch(paths.videos_dir / f'{clip}.mp4', int(kicks[f'{clip}.mp4']), calibrator,
                                settings['frames'], settings['every'])
        except Exception as error:  # one bad clip must not stop the others
            logger.error(f"FAILED [{i}/{len(clips)}] {clip}: {error}")
            failed.append(clip)
            continue
        np.savez(output, **result)
        done += 1
        calibrated = int(np.isfinite(result['homographies'][:, 0, 0]).sum())
        logger.info(f"[{i}/{len(clips)}] {clip}: calibrated {calibrated} of {len(result['frame_indices'])} frames")
    logger.info(f"Done in {time.time() - start:.0f}s: {done} clips, {len(failed)} failed {failed or ''}")


if __name__ == '__main__':
    main()
