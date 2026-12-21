"""Whole-body pose of the kicker in the frames before the kick, for every clip with a kicker crop.

For each clip it takes up to ``wholebody.max_frames`` frames that end right before the kick frame
(the contact is the last one). The kicker box of every frame comes from the detections saved by
``save_kicker_crops.py`` (``kicker_boxes`` in the crop file), with the gaps filled by the same
``KickerGapFiller`` used for the crops. The pose model (RTMW, COCO-WholeBody: 133 keypoints with
heels and toes) runs on that box, enlarged by ``wholebody.box_margin``.

One ``<clip>.npz`` per clip is written to ``paths.wholebody_keypoints_dir`` with:
``keypoints`` (T, 133, 2) in pixels of the original frame, ``scores`` (T, 133), ``boxes`` (T, 4),
``frame_indices`` (T,), ``kick_frame`` and ``model``. Frames where the kicker is not found have NaN
keypoints and boxes. Only frames before the kick are used.

    python scripts/pose/extract_wholebody.py                  # every clip, on the CPU
    python scripts/pose/extract_wholebody.py --device cuda    # with onnxruntime-gpu installed

Clips that already have an output file are skipped unless ``--force`` is given.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rtmlib import RTMPose

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.processing.video_processor import VideoProcessor
from penalty_visual.tracking.kicker_gap_filler import KickerGapFiller, drop_outliers
from penalty_visual.utils import logger


def enlarge(box: np.ndarray, margin: float) -> list:
    """The box grown by ``margin`` of its width and height on every side."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return [x1 - dx, y1 - dy, x2 + dx, y2 + dy]


def clip_pose(video: Path, crop_file: Path, filler: KickerGapFiller, pose: RTMPose, max_frames: int,
              margin: float) -> dict:
    with np.load(crop_file, allow_pickle=True) as crop:
        kick_frame, detections = int(crop['kick_frame']), crop['kicker_boxes']
    with VideoProcessor(str(video)) as processor:
        frames = processor.extract_all_frames_as_array()
    start = max(0, kick_frame - max_frames)
    boxes = filler.fill(frames, drop_outliers(detections), start, kick_frame)[start:kick_frame]
    keypoints = np.full((len(boxes), 133, 2), np.nan, dtype=np.float32)
    scores = np.full((len(boxes), 133), np.nan, dtype=np.float32)
    for t, box in enumerate(boxes):
        if np.isfinite(box).all():
            points, confidence = pose(frames[start + t], bboxes=[enlarge(box, margin)])
            keypoints[t], scores[t] = points[0], confidence[0]
    return {'keypoints': keypoints, 'scores': scores, 'boxes': boxes.astype(np.float32),
            'frame_indices': np.arange(start, kick_frame), 'kick_frame': kick_frame}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--device', default='cpu', help='cpu, or cuda with onnxruntime-gpu installed')
    parser.add_argument('--clips', nargs='+', default=None, help='Only these clips, e.g. penalty_012')
    parser.add_argument('--force', action='store_true', help='Redo clips that already have an output file')
    args = parser.parse_args()
    config = Config.from_yaml(args.config)
    paths = config.paths
    with open(args.config, encoding='utf-8') as f:
        settings = yaml.safe_load(f)['wholebody']

    kicks = pd.read_csv(paths.kick_frames_file)
    clips = [Path(name).stem for name in kicks.loc[kicks['status'] != 'no_kicker', 'video_file']]
    clips = [clip for clip in clips if (paths.kicker_crops_dir / f'{clip}.npz').exists()]
    if args.clips:
        clips = [clip for clip in clips if clip in set(args.clips)]
    output_dir = paths.wholebody_keypoints_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    filler = KickerGapFiller(config.yolo.gap_filler_weights)
    pose = RTMPose(settings['model'], model_input_size=tuple(settings['input_size']), backend='onnxruntime',
                   device=args.device)
    start, done, failed = time.time(), 0, []
    for i, clip in enumerate(clips, 1):
        output = output_dir / f'{clip}.npz'
        if output.exists() and not args.force:
            continue
        try:
            result = clip_pose(paths.videos_dir / f'{clip}.mp4', paths.kicker_crops_dir / f'{clip}.npz', filler, pose,
                               settings['max_frames'], settings['box_margin'])
        except Exception as error:  # one bad clip must not stop the others
            logger.error(f"FAILED [{i}/{len(clips)}] {clip}: {error}")
            failed.append(clip)
            continue
        np.savez(output, model=settings['model'], **result)
        done += 1
        found = int(np.isfinite(result['boxes'][:, 0]).sum())
        logger.info(f"[{i}/{len(clips)}] {clip}: {len(result['boxes'])} frames, kicker in {found}")
    logger.info(f"Done in {time.time() - start:.0f}s: {done} clips, {len(failed)} failed {failed or ''}")


if __name__ == '__main__':
    main()
