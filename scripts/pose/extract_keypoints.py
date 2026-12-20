"""Extract the kicker's MediaPipe pose for every clip in the annotations CSV.

One ``<clip>.npz`` per clip is written to ``--output_dir`` with:
``keypoints`` (T, 33, 4: x, y in frame pixels, z, visibility; NaN where no pose
was found), ``world_keypoints`` (T, 33, 4: x, y, z in metres centred on the hips,
visibility), ``detected`` (T,), ``usable`` (T,: leg landmarks visible enough),
``frame_indices`` (T,), ``kicker_boxes`` (T, 4),
``kick_frame``, ``frame_size`` (height, width), ``crop_origins``,
``crop_scales``, ``landmark_names`` and ``metadata`` (the CSV row).
Clips that already have an output file are skipped unless ``--force`` is given.
With ``--redo_below N``, existing clips with fewer than N usable frames are
recomputed (e.g. with a lower ``--min_confidence``); the new file replaces the
old one only if it has more usable frames.

With ``--crops_dir``, the frames, the kick frame and the kicker boxes come from the
files written by ``scripts/embeddings/save_kicker_crops.py``: the pose covers the
frames up to the contact (T varies, padding frames are left out) and nothing is
detected again, except the kicker in the frames where they were lost.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.processing.kicker_pose import LANDMARK_NAMES, KickerPoseExtractor, draw_pose_sheet, usable_frames
from penalty_visual.processing.video_processor import VideoProcessor
from penalty_visual.tracking.kicker_gap_filler import KickerGapFiller, drop_outliers
from penalty_visual.utils import logger


def extract_from_crops(extractor: KickerPoseExtractor, filler: KickerGapFiller, video_path: Path,
                       crops_path: Path) -> dict:
    """Pose on the frames of a saved crop, with the same kicker boxes."""
    with np.load(crops_path, allow_pickle=True) as saved:
        frame_indices, kick_frame = np.unique(saved['frame_indices']), int(saved['kick_frame'])
        boxes = drop_outliers(saved['kicker_boxes'])
    with VideoProcessor(str(video_path)) as vp:
        frames = vp.extract_all_frames_as_array()
    if len(frames) != len(boxes):
        raise ValueError("The video has changed since the crops were saved")
    boxes = filler.fill(frames, boxes, int(frame_indices[0]), kick_frame)
    known = np.where(np.isfinite(boxes[:kick_frame, 0]))[0]
    nearest = [known[np.abs(known - t).argmin()] for t in range(len(frames))]
    return extractor.estimate_pose(frames, frame_indices, boxes[nearest], kick_frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--annotations', help='Default: paths.annotations_file in the config')
    parser.add_argument('--output_dir', help='Default: paths.keypoints_dir in the config')
    parser.add_argument('--preview_dir', default=None, help='Optional folder for skeleton preview sheets (one JPEG per clip)')
    parser.add_argument('--force', action='store_true', help='Recompute clips that already have an output file')
    parser.add_argument('--min_confidence', type=float, default=0.5,
                        help='MediaPipe min detection/tracking confidence')
    parser.add_argument('--redo_below', type=int, default=None,
                        help='Recompute existing clips with fewer usable frames than this; keep the result only if better')
    parser.add_argument('--crops_dir', type=Path, default=None,
                        help='Use the frames and kicker boxes saved here by save_kicker_crops.py')
    parser.add_argument('--person_weights', help='With --crops_dir: person detector for the frames where the kicker '
                                                 'was lost. Default: yolo.gap_filler_weights in the config')
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    output_dir = Path(args.output_dir or config.paths.keypoints_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    annotations = pd.read_csv(args.annotations or config.paths.annotations_file)
    extractor = KickerPoseExtractor(args.config, min_confidence=args.min_confidence)
    filler = KickerGapFiller(args.person_weights or config.yolo.gap_filler_weights) if args.crops_dir else None
    done, skipped, failed = 0, 0, []
    start = time.time()

    for i, row in enumerate(annotations.itertuples(index=False), 1):
        clip = Path(row.video_file).stem
        output_path = output_dir / f"{clip}.npz"
        if args.crops_dir and not (args.crops_dir / f"{clip}.npz").exists():
            skipped += 1
            continue
        previous_usable = None
        if output_path.exists() and not args.force:
            if args.redo_below is None:
                skipped += 1
                continue
            previous_usable = int(usable_frames(np.load(output_path)['keypoints']).sum())
            if previous_usable >= args.redo_below:
                skipped += 1
                continue
        try:
            video_path = Path(config.paths.videos_dir) / row.video_file
            if args.crops_dir:
                result = extract_from_crops(extractor, filler, video_path, args.crops_dir / f"{clip}.npz")
            else:
                result = extractor.extract(str(video_path))
            if previous_usable is not None and int(result['usable'].sum()) <= previous_usable:
                skipped += 1
                logger.info(f"KEPT [{i}/{len(annotations)}] {clip}: no gain "
                            f"({int(result['usable'].sum())} <= {previous_usable} usable frames)")
                continue
            metadata = {k: v for k, v in row._asdict().items() if k != 'video_file'}
            np.savez(output_path,
                     keypoints=result['keypoints'], world_keypoints=result['world_keypoints'],
                     detected=result['detected'], usable=result['usable'],
                     frame_indices=result['frame_indices'], kicker_boxes=result['kicker_boxes'],
                     kick_frame=result['kick_frame'], frame_size=result['frame_size'],
                     crop_origins=result['crop_origins'], crop_scales=result['crop_scales'],
                     landmark_names=np.array(LANDMARK_NAMES), metadata=np.array(metadata, dtype=object))
            if preview_dir:
                cv2.imwrite(str(preview_dir / f"{clip}.jpg"), draw_pose_sheet(result), [cv2.IMWRITE_JPEG_QUALITY, 85])
            done += 1
            logger.info(f"SUCCESS [{i}/{len(annotations)}] {clip}: pose in "
                        f"{int(result['detected'].sum())}/{len(result['detected'])} frames, "
                        f"{int(result['usable'].sum())} usable"
                        + (f" (was {previous_usable})" if previous_usable is not None else ""))
        except Exception as e:
            failed.append(clip)
            logger.error(f"FAILED [{i}/{len(annotations)}] {clip} - {e}")

    logger.info(f"Done in {time.time() - start:.0f}s: {done} extracted, {skipped} skipped, {len(failed)} failed")
    if failed:
        logger.info(f"Failed: {', '.join(failed)}")


if __name__ == '__main__':
    main()
