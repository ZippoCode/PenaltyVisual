from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from penalty_visual.analysis.camera_motion import estimate_camera_motion

PERSON_CLASS_ID = 0


def drop_outliers(boxes: np.ndarray, max_jump: float = 1.2, window: int = 7) -> np.ndarray:
    """Set to NaN the boxes far from the ones around them in time (another player), in box heights."""
    boxes = boxes.copy()
    if not np.isfinite(boxes).any():
        return boxes
    height = np.nanmedian(boxes[:, 3] - boxes[:, 1])
    centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    for t in np.where(np.isfinite(centres[:, 0]))[0]:
        around = centres[max(0, t - window):t + window + 1]
        if np.linalg.norm(centres[t] - np.nanmedian(around, axis=0)) > max_jump * height:
            boxes[t] = np.nan
    return boxes


class KickerGapFiller:
    """Follow the kicker with a generic person detector where the kicker detector loses them.

    Starting from the known kicker boxes next to a gap, the kicker is followed frame
    by frame, forwards and then backwards: their position is predicted from the
    camera motion and their own last step, and the person closest to it is taken.
    The detector looks at an enlarged window around the prediction, because the
    players are too small for it in the whole broadcast frame.
    """

    MAX_STEP = 0.35  # largest distance from the prediction, in kicker heights
    MIN_HEIGHT_RATIO = 0.6
    WINDOW = 4.0  # side of the window the detector sees, in kicker heights
    IMAGE_SIZE = 640
    MAX_HIDDEN = 8  # frames without the kicker before the search stops

    def __init__(self, weights: str, confidence: float = 0.2):
        self.model = YOLO(weights)
        self.confidence = confidence

    def _people(self, frame: np.ndarray, centre: np.ndarray, height: float) -> np.ndarray:
        """Boxes (x1, y1, x2, y2) of the people around a point, in frame pixels."""
        side = self.WINDOW * height
        scale = self.IMAGE_SIZE / side
        corner = centre - side / 2
        matrix = np.float64([[scale, 0, -corner[0] * scale], [0, scale, -corner[1] * scale]])
        window = cv2.warpAffine(frame, matrix, (self.IMAGE_SIZE, self.IMAGE_SIZE), flags=cv2.INTER_LINEAR)
        result = self.model(window, conf=self.confidence, imgsz=self.IMAGE_SIZE, classes=[PERSON_CLASS_ID],
                            verbose=False)[0]
        return result.boxes.xyxy.cpu().numpy().astype(float) / scale + np.tile(corner, 2)

    def _find(self, frame: np.ndarray, centre: np.ndarray, height: float, reach: float) -> Optional[np.ndarray]:
        people = self._people(frame, centre, height)
        heights = people[:, 3] - people[:, 1]
        people = people[(heights > self.MIN_HEIGHT_RATIO * height) & (heights < height / self.MIN_HEIGHT_RATIO)]
        if len(people) == 0:
            return None
        distances = np.linalg.norm((people[:, :2] + people[:, 2:]) / 2 - centre, axis=1)
        best = int(distances.argmin())
        return people[best] if distances[best] <= reach * height else None

    def _follow(self, frames: np.ndarray, boxes: np.ndarray, motion: np.ndarray, order: range) -> None:
        centre, step, height, hidden = None, np.zeros(2), 0.0, 0
        previous_t = None
        for t in order:
            if centre is not None:
                if t > previous_t:
                    matrix = motion[previous_t]
                else:
                    matrix = cv2.invertAffineTransform(motion[t])
                background = matrix[:, :2] @ centre + matrix[:, 2]
                box = boxes[t]
                if not np.isfinite(box[0]) and hidden <= self.MAX_HIDDEN:
                    found = self._find(frames[t], background + step, height, self.MAX_STEP * min(1 + 0.3 * hidden, 2))
                    if found is not None:
                        boxes[t] = box = found
                if np.isfinite(box[0]):
                    new_centre = (box[:2] + box[2:]) / 2
                    if hidden == 0:
                        step = 0.7 * step + 0.3 * (new_centre - background)
                    centre, height, hidden = new_centre, 0.8 * height + 0.2 * (box[3] - box[1]), 0
                else:
                    centre, hidden = background + step, hidden + 1
            elif np.isfinite(boxes[t, 0]):
                centre, height = (boxes[t, :2] + boxes[t, 2:]) / 2, boxes[t, 3] - boxes[t, 1]
            previous_t = t

    def fill(self, frames: np.ndarray, boxes: np.ndarray, start: int, end: int) -> np.ndarray:
        """Return the boxes with the gaps in frames ``start`` to ``end`` (excluded) filled where possible."""
        boxes = boxes.copy()
        known = np.where(np.isfinite(boxes[:, 0]))[0]
        if len(known) == 0 or np.isfinite(boxes[start:end, 0]).all():
            return boxes
        motion = estimate_camera_motion(frames, boxes)
        before, after = known[known <= start], known[known >= end - 1]
        first = before[-1] if len(before) else known[0]
        last = after[0] if len(after) else known[-1]
        self._follow(frames, boxes, motion, range(first, max(end, last + 1)))
        self._follow(frames, boxes, motion, range(max(end, last + 1) - 1, start - 1, -1))
        return boxes
