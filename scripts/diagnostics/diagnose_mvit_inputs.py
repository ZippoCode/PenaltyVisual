"""Diagnostic: how large is the kicker in the frames MViTv2 receives?

For each clip this script runs the existing detection/tracking and temporal
segmentation (no embedding is computed, nothing is trained), then builds the
MViTv2 input frames in two ways:

* ``standard``: the backbone's own preprocessing on the full frame
  (resize short side to 256, centre crop 224x224). This is how the embeddings
  currently in ``data/embeddings*`` were produced.
* ``crop``: the kicker-centred square crop (``KickerCropper``) resized to
  224x224, then the same backbone preprocessing (current code, embeddings not
  regenerated yet).

The kicker box of each sampled frame is mapped into the 224x224 input and its
visible height in pixels is measured. Frames are saved exactly as the backbone
sees them (de-normalised), plus annotated copies with the box drawn.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.detection.kick_detector import KickDetector
from penalty_visual.detection.object_detector import ObjectDetector
from penalty_visual.embeddings.mean_har_embedding import MeanHAREmbeddingExtractor
from penalty_visual.processing.kicker_crop import KickerCropper
from penalty_visual.processing.phase_frame_sampler import PhaseFrameSampler
from penalty_visual.processing.video_processor import VideoProcessor
from penalty_visual.tracking.ball_tracker import BallTracker
from penalty_visual.tracking.player_tracker import PlayerTracker

Box = Tuple[float, float, float, float]
INPUT_SIZE = 224


def best_kicker_box(frame_detections: Dict) -> Optional[Box]:
    detections = frame_detections.get('detections', [])
    if not detections:
        return None
    return tuple(max(detections, key=lambda d: d.get('confidence', 0.0))['bbox'])


def standard_geometry(height: int, width: int, resize_size: int, crop_size: int) -> Tuple[float, float, float]:
    """Scale and crop offsets of torchvision's resize(short side) + centre crop."""
    scale = resize_size / min(height, width)
    new_h, new_w = (resize_size, int(width * scale)) if height <= width else (int(height * scale), resize_size)
    left = int(round((new_w - crop_size) / 2.0))
    top = int(round((new_h - crop_size) / 2.0))
    return scale, left, top


def map_box(box: Box, scale: float, offset_x: float, offset_y: float) -> Box:
    x1, y1, x2, y2 = box
    return (x1 * scale - offset_x, y1 * scale - offset_y, x2 * scale - offset_x, y2 * scale - offset_y)


def measure(mapped: Box, raw_height: float, size: int = INPUT_SIZE) -> Dict:
    x1, y1, x2, y2 = mapped
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(size, x2), min(size, y2)
    visible_w = max(0.0, cx2 - cx1)
    visible_h = max(0.0, cy2 - cy1) if visible_w > 0 else 0.0
    full_area = max(1e-6, (x2 - x1) * (y2 - y1))
    return {
        'raw_height_px': round(raw_height, 1),
        'full_height_px': round(y2 - y1, 1),
        'visible_height_px': round(visible_h, 1),
        'visible_area_fraction': round(visible_w * visible_h / full_area, 3),
        'box_area_fraction_of_input': round(visible_w * visible_h / (size * size), 4),
    }


def draw(frames: np.ndarray, boxes: List[Optional[Box]]) -> np.ndarray:
    out = frames.copy()
    for frame, box in zip(out, boxes):
        if box is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
    return out


def save_frames(directory: Path, frames: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        cv2.imwrite(str(directory / f"frame_{i:02d}.png"), frame)


def process_clip(video_path: Path, config: Config, detector: ObjectDetector,
                 extractor: MeanHAREmbeddingExtractor, out_dir: Path) -> Dict:
    emb = config.embedding
    with VideoProcessor(str(video_path)) as vp:
        frames = vp.extract_all_frames_as_array()
    player_detections = PlayerTracker(detector).track_frames(frames)
    ball_detections = BallTracker(detector).track_frames(frames)

    kick_detector = KickDetector(frames, player_detections, ball_detections)
    segmentation = kick_detector.segment_penalty_phases(
        frames_before_kick=emb.kick_frames_before,
        frames_after_kick=emb.kick_frames_after,
        total_frames_before_kick=emb.runup_frames,
    )
    constrained = kick_detector.constrained_frames

    # Run the sampler on frame indices to know which source frame each input frame comes from.
    idx_sampler = PhaseFrameSampler(np.arange(len(constrained)), segmentation)
    idx = idx_sampler.extract_training_frames(n_running=emb.runup_frames,
                                              n_kicking=emb.kick_frames_before + emb.kick_frames_after)

    cropper = KickerCropper(output_size=emb.crop_size, scale=emb.crop_scale)
    crop_boxes = cropper.compute_crop_boxes(len(constrained), player_detections)
    cropped = cropper.crop(constrained, crop_boxes)

    height, width = constrained.shape[1:3]
    resize_size = extractor.transform.resize_size[0]
    crop_size = extractor.transform.crop_size[0]
    scale, left, top = standard_geometry(height, width, resize_size, crop_size)
    # Cropped frames are already square at crop_size, so resize + centre crop is the identity on geometry
    # only if crop_size == resize_size; compute it the same way to stay exact.
    c_scale, c_left, c_top = standard_geometry(emb.crop_size, emb.crop_size, resize_size, crop_size)

    records = []
    for phase in ('running', 'kicking'):
        source_idx = idx[f'{phase}_frames']
        views = {
            'standard': extractor.model_view(constrained[source_idx]),
            'crop': extractor.model_view(cropped[source_idx]),
        }
        mapped = {'standard': [], 'crop': []}
        for t, src in enumerate(source_idx):
            box = best_kicker_box(player_detections[src])
            if box is None:
                mapped['standard'].append(None)
                mapped['crop'].append(None)
                records.append({'phase': phase, 't': t, 'source_frame': int(src), 'detected': False})
                continue
            raw_h = box[3] - box[1]
            std_box = map_box(box, scale, left, top)
            bx1, by1, bx2, by2 = crop_boxes[src]
            crop_scale_px = emb.crop_size / (bx2 - bx1)
            in_crop = map_box(box, crop_scale_px, bx1 * crop_scale_px, by1 * crop_scale_px)
            crop_box = map_box(in_crop, c_scale, c_left, c_top)
            mapped['standard'].append(std_box)
            mapped['crop'].append(crop_box)
            records.append({
                'phase': phase, 't': t, 'source_frame': int(src), 'detected': True,
                'standard': measure(std_box, raw_h),
                'crop': measure(crop_box, raw_h),
            })
        for view_name, view in views.items():
            save_frames(out_dir / view_name / phase, view)
            save_frames(out_dir / f"{view_name}_annotated" / phase, draw(view, mapped[view_name]))

    detected = [r for r in records if r['detected']]
    summary = {
        'video': video_path.name,
        'source_resolution': [int(width), int(height)],
        'kick_frame': int(segmentation['kick_frame']),
        'input_frames': len(records),
        'frames_with_detection': len(detected),
    }
    for view_name in ('standard', 'crop'):
        vis = np.array([r[view_name]['visible_height_px'] for r in detected])
        frac = np.array([r[view_name]['visible_area_fraction'] for r in detected])
        full = np.array([r[view_name]['full_height_px'] for r in detected])
        summary[view_name] = {
            'mean_full_height_px': round(float(full.mean()), 1),
            'mean_visible_height_px': round(float(vis.mean()), 1),
            'median_visible_height_px': round(float(np.median(vis)), 1),
            'min_visible_height_px': round(float(vis.min()), 1),
            'max_visible_height_px': round(float(vis.max()), 1),
            'frames_kicker_fully_inside': int((frac >= 0.99).sum()),
            'frames_kicker_cut_out': int((frac <= 0.01).sum()),
        }
    summary['raw_mean_height_px'] = round(float(np.mean([r['standard']['raw_height_px'] for r in detected])), 1)

    with open(out_dir / 'measurements.json', 'w') as f:
        json.dump({'summary': summary, 'frames': records}, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--videos', nargs='+', required=True, help='Clip file names inside paths.videos_dir')
    parser.add_argument('--output_dir', help='Default: paths.mvit_inputs_dir in the config')
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    output_dir = Path(args.output_dir or config.paths.mvit_inputs_dir)
    detector = ObjectDetector(config_path=args.config)
    extractor = MeanHAREmbeddingExtractor(device='cpu')  # only the transform is used, no forward pass

    summaries = []
    for name in args.videos:
        video_path = Path(config.paths.videos_dir) / name
        summary = process_clip(video_path, config, detector, extractor, output_dir / video_path.stem)
        print(json.dumps(summary, indent=2))
        summaries.append(summary)

    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summaries, f, indent=2)


if __name__ == '__main__':
    main()
