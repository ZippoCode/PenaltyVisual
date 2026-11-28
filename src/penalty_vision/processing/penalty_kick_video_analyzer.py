import os
from typing import Dict

from penalty_vision.detection.kick_detector import KickDetector
from penalty_vision.detection.object_detector import ObjectDetector
from penalty_vision.processing.kicker_crop import KickerCropper
from penalty_vision.processing.video_processor import VideoProcessor
from penalty_vision.tracking.ball_tracker import BallTracker
from penalty_vision.tracking.player_tracker import PlayerTracker
from penalty_vision.utils import Config, logger


class PenaltyKickVideoAnalyzer:
    def __init__(self, config_path: str):
        self.config = Config.from_yaml(config_path)
        self.player_detector = ObjectDetector(config_path=config_path)
        self.player_tracker = PlayerTracker(self.player_detector)
        self.ball_tracker = BallTracker(self.player_detector)

        embedding_config = self.config.embedding
        self.cropper = None
        if embedding_config.kicker_crop:
            self.cropper = KickerCropper(output_size=embedding_config.crop_size, scale=embedding_config.crop_scale)

        logger.info("PenaltyKickPreprocessor initialized")

    def analyze_video(self, video_path: str) -> Dict:
        logger.info(f"Extracting embeddings data: {video_path}")
        video_name = os.path.basename(video_path).split('.')[0]
        embedding_config = self.config.embedding

        with VideoProcessor(str(video_path)) as vp:
            frames = vp.extract_all_frames_as_array()

            player_detections = self.player_tracker.track_frames(frames)
            ball_detections = self.ball_tracker.track_frames(frames)

            kick_detector = KickDetector(frames, player_detections, ball_detections)
            temporal_segmentation = kick_detector.segment_penalty_phases(
                frames_before_kick=embedding_config.kick_frames_before,
                frames_after_kick=embedding_config.kick_frames_after,
                total_frames_before_kick=embedding_config.runup_frames
            )
            constrained_frames = kick_detector.constrained_frames

        crop_boxes = None
        if self.cropper is not None:
            crop_boxes = self.cropper.compute_crop_boxes(len(constrained_frames), player_detections)
            constrained_frames = self.cropper.crop(constrained_frames, crop_boxes)

        return {
            "video_name": video_name,
            "frames": frames,
            "constrained_frames": constrained_frames,
            "crop_boxes": crop_boxes,
            "temporal_segmentation": temporal_segmentation
        }
