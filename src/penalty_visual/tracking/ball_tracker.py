from typing import List, Dict

import numpy as np

from penalty_visual.detection.object_detector import ObjectDetector
from penalty_visual.utils import logger


class BallTracker:
    def __init__(self, detector: ObjectDetector):
        self.detector = detector

    def track_frames(self, frames: np.ndarray) -> List[Dict]:
        detections = []
        for frame_idx, frame in enumerate(frames):
            ball_detections = self.detector.detect_ball(frame)
            detections.append({'frame': frame_idx, 'detections': ball_detections})
        return detections
