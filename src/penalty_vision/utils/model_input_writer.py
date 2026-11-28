from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]

PREVIEW_FPS = 10
SHEET_TILES_PER_ROW = 8


def _write_video(path: Path, frames: np.ndarray, fps: int = PREVIEW_FPS) -> None:
    height, width = frames.shape[1:3]
    # H.264 ("avc1") so the preview plays in QuickTime, VS Code and browsers; "mp4v" does not.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def _label(image: np.ndarray, text: str) -> np.ndarray:
    image = image.copy()
    cv2.rectangle(image, (0, 0), (min(image.shape[1], 12 + 11 * len(text)), 26), (0, 0, 0), -1)
    cv2.putText(image, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return image


def _tile_row(frames: np.ndarray, n_tiles: int, labels: List[str]) -> np.ndarray:
    idx = np.linspace(0, len(frames) - 1, n_tiles).round().astype(int)
    return np.hstack([_label(frames[i], labels[i]) for i in idx])


def save_model_inputs(
        output_dir: Path,
        video_name: str,
        running_view: np.ndarray,
        kicking_view: np.ndarray,
        original_frames: np.ndarray,
        temporal_segmentation: Dict,
        crop_boxes: Optional[List[Box]] = None
) -> Path:
    """Save what the HAR backbone receives for one clip, for visual inspection.

    Writes ``running.mp4`` and ``kicking.mp4`` (frames exactly as fed to the
    backbone, played at a slow fixed rate) and ``sheet.jpg``: a first row of
    original frames with the crop window drawn in green, then sampled frames of
    the running and kicking inputs. ``original_frames`` and the views are BGR.
    """
    clip_dir = Path(output_dir) / video_name
    clip_dir.mkdir(parents=True, exist_ok=True)

    _write_video(clip_dir / "running.mp4", running_view)
    _write_video(clip_dir / "kicking.mp4", kicking_view)

    tile = running_view.shape[2]
    row_width = tile * SHEET_TILES_PER_ROW
    n_context = SHEET_TILES_PER_ROW // 2
    context_w = row_width // n_context
    context_h = int(round(context_w * original_frames.shape[1] / original_frames.shape[2]))

    kick_frame = temporal_segmentation["kick_frame"]
    runup_start, _ = temporal_segmentation["phases"]["runup"]
    context_idx = np.linspace(runup_start, min(kick_frame, len(original_frames) - 1), n_context).round().astype(int)
    context_tiles = []
    for i in context_idx:
        frame = original_frames[i].copy()
        if crop_boxes is not None:
            x1, y1, x2, y2 = crop_boxes[i]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
        label = f"frame {i}" + (" (kick)" if i == kick_frame else "")
        context_tiles.append(_label(cv2.resize(frame, (context_w, context_h)), label))
    context_row = np.hstack(context_tiles)

    n_run, n_kick = len(running_view), len(kicking_view)
    running_row = _tile_row(running_view, SHEET_TILES_PER_ROW, [f"run {i + 1}/{n_run}" for i in range(n_run)])
    kicking_row = _tile_row(kicking_view, SHEET_TILES_PER_ROW, [f"kick {i + 1}/{n_kick}" for i in range(n_kick)])

    sheet = np.vstack([context_row, running_row, kicking_row])
    cv2.imwrite(str(clip_dir / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return clip_dir
