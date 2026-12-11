from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from penalty_visual.utils import logger

Box = Tuple[int, int, int, int]


class KickerCropper:
    """Crop a fixed-size square window that follows the kicker.

    Broadcast frames are wide (16:9) and the kicker is small and often far from
    the image centre, so the HAR backbone's resize + centre crop can cut the
    kicker out entirely. This class produces square, kicker-centred frames so
    the backbone sees the body (hips, legs, feet) at a usable resolution.

    The window side is constant for the whole clip (``scale`` times the median
    kicker box size), and its centre is the kicker box centre, interpolated over
    frames without detections and smoothed over time to avoid jitter.
    """

    def __init__(self, output_size: int = 224, scale: float = 1.5, smoothing_window: int = 5):
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.output_size = output_size
        self.scale = scale
        self.smoothing_window = max(1, smoothing_window)

    @staticmethod
    def _kicker_box(frame_detections: Dict) -> Optional[Box]:
        detections = frame_detections.get('detections', [])
        if not detections:
            return None
        best = max(detections, key=lambda d: d.get('confidence', 0.0))
        return best['bbox']

    def compute_crop_boxes(self, num_frames: int, player_detections: List[Dict]) -> List[Box]:
        """Return one square crop box ``(x1, y1, x2, y2)`` per frame (may extend past the image)."""
        centers = np.full((num_frames, 2), np.nan, dtype=np.float64)
        sizes = []

        for frame_data in player_detections:
            idx = frame_data['frame']
            box = self._kicker_box(frame_data)
            if box is None or not 0 <= idx < num_frames:
                continue
            x1, y1, x2, y2 = box
            centers[idx] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            sizes.append(max(x2 - x1, y2 - y1))

        valid = ~np.isnan(centers[:, 0])
        if not valid.any():
            raise ValueError("No kicker detections: cannot compute crop boxes")

        frame_idx = np.arange(num_frames)
        for axis in range(2):
            centers[:, axis] = np.interp(frame_idx, frame_idx[valid], centers[valid, axis])

        if self.smoothing_window > 1:
            kernel = np.ones(self.smoothing_window) / self.smoothing_window
            pad = self.smoothing_window // 2
            for axis in range(2):
                padded = np.pad(centers[:, axis], (pad, self.smoothing_window - 1 - pad), mode='edge')
                centers[:, axis] = np.convolve(padded, kernel, mode='valid')

        side = int(round(self.scale * float(np.median(sizes))))
        half = side / 2.0
        logger.info(f"Kicker crop: side={side}px, detections in {int(valid.sum())}/{num_frames} frames")

        return [
            (int(round(cx - half)), int(round(cy - half)), int(round(cx - half)) + side, int(round(cy - half)) + side)
            for cx, cy in centers
        ]

    def crop(self, frames: np.ndarray, crop_boxes: List[Box]) -> np.ndarray:
        """Crop every frame with its box and resize to ``output_size`` x ``output_size``.

        Parts of the box outside the image are filled by replicating the border.
        """
        if len(frames) != len(crop_boxes):
            raise ValueError(f"Got {len(frames)} frames but {len(crop_boxes)} crop boxes")

        height, width = frames.shape[1:3]
        cropped = np.empty((len(frames), self.output_size, self.output_size, frames.shape[3]), dtype=frames.dtype)

        for i, (frame, (x1, y1, x2, y2)) in enumerate(zip(frames, crop_boxes)):
            pad_left, pad_top = max(0, -x1), max(0, -y1)
            pad_right, pad_bottom = max(0, x2 - width), max(0, y2 - height)
            patch = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            if pad_left or pad_top or pad_right or pad_bottom:
                patch = cv2.copyMakeBorder(patch, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE)
            cropped[i] = cv2.resize(patch, (self.output_size, self.output_size), interpolation=cv2.INTER_AREA)

        return cropped
