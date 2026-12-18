from typing import Dict, List, Optional, Tuple

import numpy as np

from penalty_visual.analysis import BallMotionAnalyzer, PlayerMotionAnalyzer
from penalty_visual.analysis.ball_departure_analyzer import BallDepartureAnalyzer
from penalty_visual.analysis.distance_motion_analyzer import DistanceMotionAnalyzer
from penalty_visual.processing.context_constraint import ContextConstraint
from penalty_visual.utils import logger


class KickDetector:
    def __init__(self, frames: np.ndarray, player_detections: List[Dict], ball_detections: List[Dict]):
        self.frames = frames
        self.player_detections = player_detections
        self.ball_detections = ball_detections
        self._constrained_frames = None
        self._kick_frame = None
        # How the kick frame was found, from the most to the least reliable:
        # 'flight', 'rest', 'distance', 'motion', 'middle'.
        self.kick_method: Optional[str] = None

    @property
    def constrained_frames(self) -> np.ndarray:
        if self._constrained_frames is None:
            context_constraint = ContextConstraint(self.frames)
            self._constrained_frames = context_constraint.process_tracked_sequence(self.player_detections)
        return self._constrained_frames

    def detect_kick_frame(self, ball_weight=0.8, player_weight=0.2) -> int:
        """First frame after the contact: the ball has left its spot, so the previous frame is the contact."""
        if self._kick_frame is None:
            self._kick_frame, self.kick_method = self._find_kick_frame(ball_weight, player_weight)
            logger.info(f"Detected kick frame {self._kick_frame} (method: {self.kick_method})")
        return self._kick_frame

    def _find_kick_frame(self, ball_weight: float, player_weight: float) -> Tuple[int, str]:
        departure = BallDepartureAnalyzer(self.frames, self.ball_detections, self.player_detections).find_departure()
        if departure is not None:
            return departure.kick_frame, 'flight' if departure.flight_seen else 'rest'
        closest_frame = DistanceMotionAnalyzer(self.ball_detections, self.player_detections).find_closest_frame()
        if closest_frame is not None:
            return closest_frame, 'distance'
        ball_kick = self._analyze_ball_motion()
        player_kick = self._analyze_player_motion()
        if ball_kick is not None and player_kick is not None:
            return int(ball_kick * ball_weight + player_kick * player_weight), 'motion'
        if ball_kick is not None:
            return ball_kick, 'motion'
        if player_kick is not None:
            return player_kick, 'motion'
        return len(self.frames) // 2, 'middle'

    def detect_runup_start(self, kick_frame: Optional[int] = None) -> int:
        if kick_frame is None:
            kick_frame = self.detect_kick_frame()
        motion_analyzer = PlayerMotionAnalyzer(self.constrained_frames)
        motion_analyzer.compute_optical_flow()
        motion_analyzer.smooth_motion()
        runup_start = motion_analyzer.detect_runup_start(kick_frame)
        return runup_start if runup_start is not None else 0

    def segment_penalty_phases(self, frames_before_kick: int = 8, frames_after_kick: int = 8,
                               total_frames_before_kick: int = 32) -> Dict:
        kick_frame = self.detect_kick_frame()
        runup_start = max(0, kick_frame - total_frames_before_kick)
        kick_start = max(0, kick_frame - frames_before_kick)
        kick_end = min(len(self.frames), kick_frame + frames_after_kick)
        return {
            'kick_frame': int(kick_frame),
            'runup_start': int(runup_start),
            'phases': {
                'static': [int(0), int(runup_start)],
                'runup': [int(runup_start), int(kick_frame)],
                'kick': [int(kick_start), int(kick_end)]
            }
        }

    def _analyze_ball_motion(self) -> Optional[int]:
        ball_analyzer = BallMotionAnalyzer(self.frames, self.ball_detections)
        kick_frame = ball_analyzer.detect_kick_frame()
        return kick_frame

    def _analyze_player_motion(self) -> Optional[int]:
        motion_analyzer = PlayerMotionAnalyzer(self.constrained_frames)
        motion_analyzer.compute_optical_flow()
        if motion_analyzer.motion_magnitude is None or len(motion_analyzer.motion_magnitude) == 0:
            return None
        motion_analyzer.smooth_motion()
        return motion_analyzer.detect_kick_frame()
