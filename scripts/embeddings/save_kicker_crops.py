"""Save kicker-centred crops of the run-up of every clip, ready for video fine-tuning.

One ``<clip>.npz`` per clip is written to ``--output_dir``, and a preview with 8 of its frames
to ``<output_dir>/previews/<clip>.jpg``. The ``.npz`` holds:
``frames`` (T, 224, 224, 3: RGB uint8), the T frames right before the kick frame
(T = ``runup_frames`` in the config): the last one is the contact. Then
``frame_indices`` (T,), ``n_padded`` (how many leading frames repeat the first one,
when the clip has fewer than T frames before the kick), ``kick_frame``,
``kick_source`` (``checked`` or ``uncertain`` from ``--kick_frames``, otherwise the
``KickDetector`` method), ``crop_boxes`` (T, 4), ``n_tracked`` (frames of the window
with a kicker box), ``kicker_boxes`` and ``ball_boxes`` (N, 4: raw detections in all
the N frames of the clip, NaN where missing) and ``metadata`` (the CSV row).

The crops come from the original frames, and both the crop size and position use
only boxes before the kick. ``kicker_boxes`` and ``ball_boxes`` also cover the frames
after the kick: they are kept to rebuild the crops without repeating the detection
and must not be used as model inputs.

The kick frame is read from ``--kick_frames``; clips marked ``no_kicker`` there are
skipped, clips that are not listed use ``KickDetector``. Clips that already have an
output file are skipped unless ``--force`` is given; ``--force`` reuses the saved
detections, ``--redetect`` repeats them.

``--after N`` is a control test, never a prediction: the crops end N frames after the kick, so the model can see
where the ball goes. They are written to ``paths.control_crops_dir``, away from the real ones, reusing their
detections. ``--frames`` sets how many frames each crop file holds, ``--scale`` how wide the crop is.

    python scripts/embeddings/save_kicker_crops.py --after 8 --frames 17
    python scripts/embeddings/save_kicker_crops.py --after 8 --frames 17 --scale 3 --output_dir output/control_crops_wide
"""
import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.detection.kick_detector import KickDetector
from penalty_visual.detection.object_detector import ObjectDetector
from penalty_visual.processing.kicker_crop import KickerCropper
from penalty_visual.processing.video_processor import VideoProcessor
from penalty_visual.tracking.ball_tracker import BallTracker
from penalty_visual.tracking.kicker_gap_filler import KickerGapFiller, drop_outliers
from penalty_visual.tracking.player_tracker import PlayerTracker
from penalty_visual.utils import logger


def first_boxes(detections: list, num_frames: int) -> np.ndarray:
    """First box detected in every frame (the one KickDetector uses), NaN where there is none."""
    boxes = np.full((num_frames, 4), np.nan)
    for frame_data in detections:
        if frame_data['detections']:
            boxes[frame_data['frame']] = frame_data['detections'][0]['bbox']
    return boxes


def as_detections(boxes: np.ndarray) -> list:
    """Inverse of ``first_boxes``."""
    return [{'frame': t, 'detections': [{'bbox': tuple(box)}] if np.isfinite(box).all() else []}
            for t, box in enumerate(boxes)]


def load_boxes(path: Path, num_frames: int) -> Optional[tuple]:
    """Detections saved by a previous run, or None if they are missing or the video has changed."""
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as saved:
        if len(saved['kicker_boxes']) != num_frames:
            return None
        return saved['kicker_boxes'], saved['ball_boxes']


def extract_crops(video_path: Path, detector: ObjectDetector, filler: KickerGapFiller, cropper: KickerCropper,
                  num_frames: int, kick: Optional[tuple], saved_path: Optional[Path], after: int = 0) -> dict:
    with VideoProcessor(str(video_path)) as vp:
        frames = vp.extract_all_frames_as_array()
    saved = load_boxes(saved_path, len(frames)) if saved_path else None
    if saved is None:
        kicker_boxes = first_boxes(PlayerTracker(detector).track_frames(frames), len(frames))
        ball_boxes = first_boxes(BallTracker(detector).track_frames(frames), len(frames))
    else:
        kicker_boxes, ball_boxes = saved

    if kick is None:
        kick_detector = KickDetector(frames, as_detections(kicker_boxes), as_detections(ball_boxes))
        kick = int(kick_detector.detect_kick_frame()), kick_detector.kick_method
    kick_frame, kick_source = kick
    if not 1 <= kick_frame <= len(frames):
        raise ValueError(f"No frames before the kick (kick frame {kick_frame})")

    end = kick_frame + after  # the kick frame, unless this is a control test
    if end > len(frames):
        raise ValueError(f"Only {len(frames) - kick_frame} frames after the kick, {after} needed")
    window_start = max(0, end - num_frames)
    boxes = filler.fill(frames, drop_outliers(kicker_boxes), window_start, end)
    n_tracked = int(np.isfinite(boxes[window_start:end, 0]).sum())
    if n_tracked == 0:
        raise ValueError("Kicker never found in the frames of the crop")
    # Boxes outside the window are left out: without ``after``, everything from the kick frame on.
    crop_boxes = cropper.compute_crop_boxes(end - window_start, as_detections(boxes[window_start:end]))
    raw_indices = np.arange(end - num_frames, end)
    indices = np.maximum(raw_indices, 0)
    selected_boxes = [crop_boxes[i - window_start] for i in indices]
    crops = cropper.crop(frames[indices], selected_boxes)
    return {
        'frames': np.ascontiguousarray(crops[..., ::-1]),
        'frame_indices': indices,
        'n_padded': int((raw_indices < 0).sum()),
        'kick_frame': kick_frame,
        'kick_source': kick_source,
        'crop_boxes': np.array(selected_boxes),
        'n_tracked': n_tracked,
        'kicker_boxes': kicker_boxes,
        'ball_boxes': ball_boxes,
    }


def preview_sheet(frames: np.ndarray, count: int = 8) -> np.ndarray:
    """One row of evenly spaced frames, first and last included, as BGR."""
    picks = np.linspace(0, len(frames) - 1, count, dtype=int)
    tiles = []
    for t in picks:
        tile = np.ascontiguousarray(frames[t][..., ::-1])
        cv2.putText(tile, f"t={t}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(tile)
    return np.hstack(tiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--annotations', help='Default: paths.annotations_file in the config')
    parser.add_argument('--output_dir', help='Default: paths.kicker_crops_dir in the config')
    parser.add_argument('--kick_frames', help='CSV with the checked kick frames (video_file, kick_frame, status). '
                                              'Default: paths.kick_frames_file in the config')
    parser.add_argument('--person_weights', help='Ultralytics person detector, used where the kicker detector loses '
                                                 'the kicker. Default: yolo.gap_filler_weights in the config')
    parser.add_argument('--clips', nargs='+', default=None, help='Only these clips, e.g. penalty_001 penalty_031')
    parser.add_argument('--force', action='store_true', help='Rebuild clips that already have an output file')
    parser.add_argument('--redetect', action='store_true', help='With --force, repeat the detections as well')
    parser.add_argument('--frames', type=int, help='Frames in each crop file. Default: embedding.runup_frames in the config')
    parser.add_argument('--after', type=int, default=0,
                        help='Control test only: end the crops N frames after the kick. Default folder: paths.control_crops_dir')
    parser.add_argument('--scale', type=float, help='Crop side, in kicker heights. Default: embedding.crop_scale in the config')
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    crops_dir = Path(config.paths.kicker_crops_dir)
    if args.after < 0 or (args.frames is not None and args.frames < 1):
        parser.error('--after cannot be negative and --frames must be positive')
    output_dir = Path(args.output_dir or (config.paths.control_crops_dir if args.after else crops_dir))
    if (args.after or args.frames or args.scale) and output_dir.resolve() == crops_dir.resolve():
        parser.error('--after, --frames and --scale cannot write in paths.kicker_crops_dir: use --output_dir')
    kick_frames_file = Path(args.kick_frames or config.paths.kick_frames_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Always written with the crops, so that they never show an older version.
    preview_dir = output_dir / 'previews'
    preview_dir.mkdir(exist_ok=True)

    annotations = pd.read_csv(args.annotations or config.paths.annotations_file)
    if args.clips:
        names = annotations['video_file'].map(lambda name: Path(name).stem)
        unknown = set(args.clips) - set(names)
        if unknown:
            parser.error(f"Clips not in the annotations: {', '.join(sorted(unknown))}")
        annotations = annotations[names.isin(args.clips)]

    kicks = {row.video_file: row for row in pd.read_csv(kick_frames_file).itertuples(index=False)} \
        if kick_frames_file.exists() else {}
    detector = ObjectDetector(config_path=args.config)
    filler = KickerGapFiller(args.person_weights or config.yolo.gap_filler_weights)
    cropper = KickerCropper(output_size=config.embedding.crop_size, scale=args.scale or config.embedding.crop_scale)
    done, skipped, no_kicker, failed = 0, 0, 0, []
    start = time.time()

    for i, row in enumerate(annotations.itertuples(index=False), 1):
        clip = Path(row.video_file).stem
        output_path = output_dir / f"{clip}.npz"
        if output_path.exists() and not args.force:
            skipped += 1
            continue
        kick = kicks.get(row.video_file)
        if kick is not None and kick.status == 'no_kicker':
            no_kicker += 1
            continue
        try:
            result = extract_crops(Path(config.paths.videos_dir) / row.video_file, detector, filler, cropper,
                                   args.frames or config.embedding.runup_frames,
                                   None if kick is None else (int(kick.kick_frame), kick.status),
                                   None if args.redetect else output_path if output_path.exists()
                                   else crops_dir / output_path.name, args.after)
            metadata = {k: v for k, v in row._asdict().items() if k != 'video_file'}
            # Write to a temporary name first: an interrupted run never leaves a truncated clip behind.
            partial_path = output_dir / f"{clip}.partial"
            with open(partial_path, 'wb') as file:
                np.savez(file, **result, metadata=np.array(metadata, dtype=object))
            partial_path.replace(output_path)
            cv2.imwrite(str(preview_dir / f"{clip}.jpg"), preview_sheet(result['frames']),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            done += 1
            logger.info(f"SUCCESS [{i}/{len(annotations)}] {clip}: kick frame {result['kick_frame']}, "
                        f"({result['kick_source']}), {result['n_padded']} padded, "
                        f"kicker in {result['n_tracked']} frames")
        except Exception as e:
            failed.append(clip)
            logger.error(f"FAILED [{i}/{len(annotations)}] {clip} - {e}")

    logger.info(f"Done in {time.time() - start:.0f}s: {done} extracted, {skipped} skipped, "
                f"{no_kicker} without kicker, {len(failed)} failed")
    if failed:
        logger.info(f"Failed: {', '.join(failed)}")


if __name__ == '__main__':
    main()
