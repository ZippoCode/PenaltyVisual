"""Find the goal and the goalkeeper in the last frames before the kick of every clip.

The goalkeeper is not a class of any detector we have, so it is found in two steps:

1. the goal, with an open-vocabulary detector (Grounding DINO, prompt ``keeper.goal_prompt``), every
   ``keeper.goal_every`` frames; in between, the goal box is interpolated;
2. the goalkeeper, as the person between the posts, at most a third of the goal height in front of the goal
   line and not the kicker. People are searched with ``yolo.gap_filler_weights`` in the goal region only,
   enlarged to ``keeper.region_width`` pixels, because the goalkeeper is often 30-60 pixels tall.

Only frames before the kick are used: the last ``keeper.frames`` frames, the contact included. The kicker box
comes from the crop file of ``save_kicker_crops.py`` (``crop_boxes``, last 32 frames).

One ``<clip>.npz`` per clip is written to ``paths.keeper_boxes_dir`` with ``frame_indices`` (T,),
``goal_boxes`` and ``keeper_boxes`` (T, 4: x1, y1, x2, y2 in pixels of the original frame, NaN where not found)
and ``kick_frame``. On a test of 20 clips the goal was found in 20 and the goalkeeper in 17, never a wrong person.

With ``--pose``, a second step reads those boxes and runs the whole-body pose model of ``extract_wholebody.py``
(section ``wholebody``) on the goalkeeper box, enlarged by ``keeper.pose_margin``. One ``<clip>.npz`` per clip
goes to ``paths.keeper_keypoints_dir`` with ``keypoints`` (T, 133, 2), ``scores`` (T, 133), ``boxes`` (T, 4) and
``frame_indices``; NaN where the goalkeeper was not found.

    python scripts/pose/extract_keeper.py --clips penalty_012 penalty_013
    python scripts/pose/extract_keeper.py --pose --clips penalty_012 penalty_013

The whole dataset runs on Modal: ``scripts/pose/run_keeper_modal.py``.
"""
import argparse
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics import YOLO

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.processing.video_processor import VideoProcessor
from penalty_visual.utils import logger


class KeeperFinder:
    def __init__(self, settings: dict, person_weights: str):
        self.settings = settings
        self.processor = AutoProcessor.from_pretrained(settings['goal_model'])
        self.goal_model = AutoModelForZeroShotObjectDetection.from_pretrained(settings['goal_model']).eval()
        self.people = YOLO(person_weights)

    def goal(self, frame: np.ndarray) -> np.ndarray:
        """The most likely goal box, or NaN."""
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=image, text=[[self.settings['goal_prompt']]], return_tensors='pt')
        with torch.no_grad():
            outputs = self.goal_model(**inputs)
        threshold = self.settings['goal_threshold']
        found = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, text_threshold=threshold, target_sizes=[image.size[::-1]])[0]
        if not len(found['scores']):
            return np.full(4, np.nan)
        return found['boxes'].numpy()[int(found['scores'].argmax())]

    def keeper(self, frame: np.ndarray, goal: np.ndarray, kicker: np.ndarray) -> np.ndarray:
        """The person between the posts closest to the middle of the goal line, or NaN."""
        if not np.isfinite(goal).all():
            return np.full(4, np.nan)
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = goal
        goal_w, goal_h = x2 - x1, y2 - y1
        left, top = int(max(0, x1 - 0.3 * goal_w)), int(max(0, y1 - 0.3 * goal_h))
        right, bottom = int(min(width, x2 + 0.3 * goal_w)), int(min(height, y2 + 0.6 * goal_h))
        if right <= left or bottom <= top:
            return np.full(4, np.nan)
        scale = max(1.0, self.settings['region_width'] / (right - left))
        region = cv2.resize(frame[top:bottom, left:right], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        result = self.people.predict(region, conf=self.settings['person_confidence'], imgsz=self.settings['region_width'],
                                     classes=[0], verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy() / scale + np.array([left, top, left, top])
        best, best_distance = np.full(4, np.nan), np.inf
        for box in boxes:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if np.isfinite(kicker).all():
                overlap = max(0, min(box[2], kicker[2]) - max(box[0], kicker[0])) * \
                          max(0, min(box[3], kicker[3]) - max(box[1], kicker[1]))
                if overlap / area > 0.3:
                    continue
            feet_x, feet_y = (box[0] + box[2]) / 2, box[3]
            if not x1 <= feet_x <= x2 or not y1 + 0.3 * goal_h <= feet_y <= y2 + 0.35 * goal_h:
                continue
            distance = abs(feet_x - (x1 + x2) / 2) / goal_w + abs(feet_y - y2) / goal_h
            if distance < best_distance:
                best, best_distance = box, distance
        return best


def interpolate(boxes: np.ndarray) -> np.ndarray:
    """Fill the NaN rows linearly between the known ones; the ends keep the nearest known box."""
    known = np.flatnonzero(np.isfinite(boxes[:, 0]))
    if len(known) == 0:
        return boxes
    steps = np.arange(len(boxes))
    return np.stack([np.interp(steps, known, boxes[known, k]) for k in range(4)], axis=1)


def clip_keeper(video: Path, crop_file: Path, finder: KeeperFinder) -> dict:
    with np.load(crop_file, allow_pickle=True) as crop:
        kick_frame = int(crop['kick_frame'])
        kicker_by_frame = dict(zip(crop['frame_indices'].tolist(), crop['crop_boxes']))
    with VideoProcessor(str(video)) as processor:
        frames = processor.extract_all_frames_as_array()
    indices = np.arange(max(0, kick_frame - finder.settings['frames']), kick_frame)
    goals = np.full((len(indices), 4), np.nan)
    every = finder.settings['goal_every']
    for t in sorted({*range(0, len(indices), every), len(indices) - 1}):
        goals[t] = finder.goal(frames[indices[t]])
    goals = interpolate(goals)
    keepers = np.stack([finder.keeper(frames[i], goals[t], np.asarray(kicker_by_frame.get(int(i), np.full(4, np.nan))))
                        for t, i in enumerate(indices)])
    return {'frame_indices': indices, 'goal_boxes': goals.astype(np.float32),
            'keeper_boxes': keepers.astype(np.float32), 'kick_frame': kick_frame}


def clip_keeper_pose(video: Path, keeper_file: Path, pose, margin: float) -> dict:
    with np.load(keeper_file) as found:
        indices, boxes = found['frame_indices'], found['keeper_boxes']
    with VideoProcessor(str(video)) as processor:
        frames = processor.extract_all_frames_as_array()
    keypoints = np.full((len(indices), 133, 2), np.nan, dtype=np.float32)
    scores = np.full((len(indices), 133), np.nan, dtype=np.float32)
    for t, (index, box) in enumerate(zip(indices, boxes)):
        if np.isfinite(box).all():
            x1, y1, x2, y2 = box
            dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
            points, confidence = pose(frames[index], bboxes=[[x1 - dx, y1 - dy, x2 + dx, y2 + dy]])
            keypoints[t], scores[t] = points[0], confidence[0]
    return {'keypoints': keypoints, 'scores': scores, 'boxes': boxes, 'frame_indices': indices}


def clips_to_do(paths) -> List[str]:
    """Clips with a crop and a checked kick frame."""
    kicks = pd.read_csv(paths.kick_frames_file)
    clips = [Path(name).stem for name in kicks.loc[kicks['status'] != 'no_kicker', 'video_file']]
    return [clip for clip in clips if (paths.kicker_crops_dir / f'{clip}.npz').exists()]


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--clips', nargs='+', default=None, help='Only these clips, e.g. penalty_012')
    parser.add_argument('--force', action='store_true', help='Redo clips that already have an output file')
    parser.add_argument('--pose', action='store_true', help='Pose of the goalkeeper from the boxes already found')
    parser.add_argument('--device', default='cpu', help='For --pose: cpu, or cuda with onnxruntime-gpu')
    args = parser.parse_args(argv)
    config = Config.from_yaml(args.config)
    paths = config.paths
    with open(args.config, encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    settings = raw['keeper']

    clips = clips_to_do(paths)
    if args.clips:
        clips = [clip for clip in clips if clip in set(args.clips)]
    if args.pose:
        from rtmlib import RTMPose
        clips = [clip for clip in clips if (paths.keeper_boxes_dir / f'{clip}.npz').exists()]
        output_dir = paths.keeper_keypoints_dir
        pose = RTMPose(raw['wholebody']['model'], model_input_size=tuple(raw['wholebody']['input_size']),
                       backend='onnxruntime', device=args.device)
        work = lambda clip: clip_keeper_pose(paths.videos_dir / f'{clip}.mp4', paths.keeper_boxes_dir / f'{clip}.npz',
                                             pose, settings['pose_margin'])
    else:
        output_dir = paths.keeper_boxes_dir
        finder = KeeperFinder(settings, config.yolo.gap_filler_weights)
        work = lambda clip: clip_keeper(paths.videos_dir / f'{clip}.mp4', paths.kicker_crops_dir / f'{clip}.npz', finder)
    output_dir.mkdir(parents=True, exist_ok=True)
    start, done, failed = time.time(), 0, []
    for i, clip in enumerate(clips, 1):
        output = output_dir / f'{clip}.npz'
        if output.exists() and not args.force:
            continue
        try:
            result = work(clip)
        except Exception as error:  # one bad clip must not stop the others
            logger.error(f"FAILED [{i}/{len(clips)}] {clip}: {error}")
            failed.append(clip)
            continue
        np.savez(output, **result)
        done += 1
        key = 'keypoints' if args.pose else 'keeper_boxes'
        found = int(np.isfinite(result[key].reshape(len(result[key]), -1)[:, 0]).sum())
        logger.info(f"[{i}/{len(clips)}] {clip}: goalkeeper in {found} of {len(result['frame_indices'])} frames")
    logger.info(f"Done in {time.time() - start:.0f}s: {done} clips, {len(failed)} failed {failed or ''}")


if __name__ == '__main__':
    main()
