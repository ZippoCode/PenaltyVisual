from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

from penalty_visual.config.config import Config
from penalty_visual.detection.kick_detector import KickDetector
from penalty_visual.detection.object_detector import ObjectDetector
from penalty_visual.processing.phase_frame_sampler import PhaseFrameSampler
from penalty_visual.processing.video_processor import VideoProcessor
from penalty_visual.tracking.ball_tracker import BallTracker
from penalty_visual.tracking.player_tracker import PlayerTracker
from penalty_visual.utils.logger import logger

Box = Tuple[float, float, float, float]

LANDMARK_NAMES = [landmark.name.lower() for landmark in mp.solutions.pose.PoseLandmark]
# Hips, knees and ankles: the joints that matter for the kick.
LEG_LANDMARKS = [LANDMARK_NAMES.index(name) for name in
                 ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')]


def usable_frames(keypoints: np.ndarray, min_visibility: float = 0.3) -> np.ndarray:
    """Frames whose hip/knee/ankle landmarks have mean visibility >= ``min_visibility``.

    With low detection thresholds MediaPipe can return a skeleton with near-zero
    visibility everywhere (a guessed pose); this filter discards those frames.
    """
    visibility = np.nan_to_num(keypoints[:, LEG_LANDMARKS, 3], nan=0.0)
    return visibility.mean(axis=1) >= min_visibility


class KickerPoseExtractor:
    """Extract the kicker's MediaPipe pose over the run-up and kick frames of a clip.

    The frames are the same ones fed to the HAR backbone (run-up + kick windows
    around the detected kick frame). For each frame, MediaPipe runs on a tight
    crop around the tracked kicker box, so it cannot lock onto another player.
    Keypoints are returned in original frame pixels; world keypoints are
    MediaPipe's 3D estimate in metres, centred on the hips. Frames where no pose
    is found are NaN.
    """

    def __init__(self, config_path: str, padding: float = 0.15, crop_height: int = 384, model_complexity: int = 2,
                 min_confidence: float = 0.5):
        self.config = Config.from_yaml(config_path)
        self.config_path = config_path
        self.padding = padding
        self.crop_height = crop_height
        self.model_complexity = model_complexity
        self.min_confidence = min_confidence

    @staticmethod
    def kicker_boxes(player_detections: List[Dict], num_frames: int) -> List[Box]:
        """Highest-confidence kicker box per frame; frames without one take the nearest detected box."""
        boxes: List[Optional[Box]] = [None] * num_frames
        for frame_data in player_detections:
            idx = frame_data['frame']
            if frame_data['detections'] and 0 <= idx < num_frames:
                boxes[idx] = tuple(max(frame_data['detections'], key=lambda d: d.get('confidence', 0.0))['bbox'])
        known = [i for i, box in enumerate(boxes) if box is not None]
        if not known:
            raise ValueError("No kicker detections: cannot locate the kicker")
        return [boxes[min(known, key=lambda k: abs(k - i))] for i in range(num_frames)]

    def tight_crop(self, frame: np.ndarray, box: Box) -> Tuple[np.ndarray, Tuple[int, int], float]:
        """Crop the kicker box plus a margin and resize it to ``crop_height`` pixels high.

        Returns the crop, its top-left corner in the frame and the resize scale.
        """
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad_x, pad_y = (x2 - x1) * self.padding, (y2 - y1) * self.padding
        x1, y1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
        x2, y2 = int(min(width, x2 + pad_x)), int(min(height, y2 + pad_y))
        patch = frame[y1:y2, x1:x2]
        scale = self.crop_height / patch.shape[0]
        patch = cv2.resize(patch, (max(1, int(round(patch.shape[1] * scale))), self.crop_height),
                           interpolation=cv2.INTER_CUBIC)
        return patch, (x1, y1), scale

    def extract(self, video_path: str) -> Dict:
        """Detect the kicker and the kick, then estimate the pose on the sampled run-up and kick frames."""
        emb = self.config.embedding
        with VideoProcessor(str(video_path)) as vp:
            frames = vp.extract_all_frames_as_array()

        detector = ObjectDetector(config_path=self.config_path)
        player_detections = PlayerTracker(detector).track_frames(frames)
        ball_detections = BallTracker(detector).track_frames(frames)
        segmentation = KickDetector(frames, player_detections, ball_detections).segment_penalty_phases(
            frames_before_kick=emb.kick_frames_before,
            frames_after_kick=emb.kick_frames_after,
            total_frames_before_kick=emb.runup_frames,
        )
        # Sample frame indices with the same sampler used for the HAR inputs.
        sampled = PhaseFrameSampler(np.arange(len(frames)), segmentation).extract_training_frames(
            n_running=emb.runup_frames, n_kicking=emb.kick_frames_before + emb.kick_frames_after)
        frame_indices = np.concatenate([sampled['running_frames'], sampled['kicking_frames']]).astype(int)
        boxes = self.kicker_boxes(player_detections, len(frames))
        return self.estimate_pose(frames, frame_indices, boxes, int(segmentation['kick_frame']))

    def estimate_pose(self, frames: np.ndarray, frame_indices: np.ndarray, boxes: Sequence[Box],
                      kick_frame: int) -> Dict:
        """Pose on the given frames; ``boxes`` holds the kicker box of every frame of the clip."""
        keypoints = np.full((len(frame_indices), len(LANDMARK_NAMES), 4), np.nan, dtype=np.float32)
        world_keypoints = np.full_like(keypoints, np.nan)
        crops, crop_origins, crop_scales = [], [], []
        pose = mp.solutions.pose.Pose(model_complexity=self.model_complexity,
                                      min_detection_confidence=self.min_confidence,
                                      min_tracking_confidence=self.min_confidence)
        try:
            for t, idx in enumerate(frame_indices):
                patch, (ox, oy), scale = self.tight_crop(frames[idx], boxes[idx])
                crops.append(patch)
                crop_origins.append((ox, oy))
                crop_scales.append(scale)
                result = pose.process(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
                if not result.pose_landmarks:
                    continue
                for j, lm in enumerate(result.pose_landmarks.landmark):
                    keypoints[t, j] = (lm.x * patch.shape[1] / scale + ox, lm.y * patch.shape[0] / scale + oy,
                                       lm.z, lm.visibility)
                for j, lm in enumerate(result.pose_world_landmarks.landmark):
                    world_keypoints[t, j] = (lm.x, lm.y, lm.z, lm.visibility)
        finally:
            pose.close()

        detected = ~np.isnan(keypoints[:, 0, 0])
        usable = usable_frames(keypoints)
        logger.info(f"Kicker pose found in {int(detected.sum())}/{len(frame_indices)} frames "
                    f"({int(usable.sum())} usable)")
        return {
            'keypoints': keypoints,
            'world_keypoints': world_keypoints,
            'detected': detected,
            'usable': usable,
            'frame_indices': frame_indices,
            'kicker_boxes': np.array([boxes[i] for i in frame_indices], dtype=np.float32),
            'kick_frame': kick_frame,
            'frame_size': np.array(frames.shape[1:3]),
            'crop_origins': np.array(crop_origins, dtype=np.float32),
            'crop_scales': np.array(crop_scales, dtype=np.float32),
            'crops': crops,
        }


def draw_pose_sheet(result: Dict, picks: Optional[List[int]] = None, tile: int = 384) -> np.ndarray:
    """One row of tight crops with the skeleton drawn, for visual inspection."""
    picks = picks or np.linspace(0, len(result['crops']) - 1, 5, dtype=int).tolist()
    connections = mp.solutions.pose.POSE_CONNECTIONS
    tiles = []
    for t in picks:
        crop = result['crops'][t]
        image = crop.copy()
        if result['detected'][t]:
            # Map frame coordinates back into the crop.
            ox, oy = result['crop_origins'][t]
            scale = result['crop_scales'][t]
            pts = [(int((x - ox) * scale), int((y - oy) * scale), v) for x, y, _, v in result['keypoints'][t]]
            for a, b in connections:
                if pts[a][2] > 0.3 and pts[b][2] > 0.3:
                    cv2.line(image, pts[a][:2], pts[b][:2], (255, 128, 0), 2)
            for x, y, v in pts:
                if v > 0.3:
                    cv2.circle(image, (x, y), 3, (0, 255, 0), -1)
        else:
            cv2.putText(image, 'no pose', (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        canvas = np.zeros((tile, tile, 3), np.uint8)
        image = image[:, :tile] if image.shape[1] > tile else image
        off = (tile - image.shape[1]) // 2
        canvas[:, off:off + image.shape[1]] = image[:tile]
        cv2.rectangle(canvas, (0, 0), (tile, 28), (0, 0, 0), -1)
        cv2.putText(canvas, f"t={t}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(canvas)
    return np.hstack(tiles)
