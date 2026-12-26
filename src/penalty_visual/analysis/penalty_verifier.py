"""Second look at a clip that should contain a penalty: it is accepted only if every check is passed.

The first search (``extract_penalties.py``) has to be fast and works on hours of video. This one is slow and
strict, and uses signs the first one does not have: the goal and the goalkeeper. A doubt is a refusal.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from penalty_visual.analysis.ball_departure_analyzer import BallDepartureAnalyzer

BALL_SIZES = (640, 1280)  # the ball is searched twice, at the training resolution and at a higher one
BATCH_SIZE = 8
GOAL_FRAMES = (-20, -12, -4)  # frames, from the kick, where goal and goalkeeper are searched


@dataclass
class Verdict:
    """``reason`` is None when the clip is accepted. ``kick`` is the kick measured here, if any."""
    reason: Optional[str]
    kick: Optional[int] = None


def box_height(boxes: np.ndarray) -> float:
    return float(np.nanmedian(boxes[:, 3] - boxes[:, 1])) if np.isfinite(boxes).any() else np.nan


class PenaltyVerifier:
    def __init__(self, ball_model, classes, keeper_finder, settings: dict, device: str):
        self.ball_model, self.classes, self.keeper_finder = ball_model, classes, keeper_finder
        self.settings, self.device = settings, device

    def _detect(self, frames: np.ndarray, size: int) -> Dict[int, List[dict]]:
        found = {self.classes.ball: [], self.classes.kicker: []}
        for first in range(0, len(frames), BATCH_SIZE):
            for result in self.ball_model.predict(list(frames[first:first + BATCH_SIZE]), imgsz=size, conf=0.25,
                                                  device=self.device, verbose=False):
                data = result.boxes.data.cpu().numpy()
                for class_id, rows in found.items():
                    boxes = data[data[:, 5] == class_id]
                    best = [{'bbox': tuple(boxes[boxes[:, 4].argmax(), :4])}] if len(boxes) else []
                    rows.append({'frame': len(rows), 'detections': best})
        return found

    def measure_kick(self, frames: np.ndarray) -> Dict[str, object]:
        """Kick seen by the ball at each resolution, and the kicker boxes."""
        kicks, flights, kickers = [], [], np.full((len(frames), 4), np.nan)
        for size in BALL_SIZES:
            found = self._detect(frames, size)
            departure = BallDepartureAnalyzer(frames, found[self.classes.ball], found[self.classes.kicker]).find_departure()
            kicks.append(departure.kick_frame if departure else None)
            flights.append(bool(departure and departure.flight_seen))
            for row in found[self.classes.kicker]:
                if row['detections'] and np.isnan(kickers[row['frame'], 0]):
                    kickers[row['frame']] = row['detections'][0]['bbox']
        return {'kicks': kicks, 'flights': flights, 'kickers': kickers}

    def measure_goal(self, frames: np.ndarray, kick: int, kickers: np.ndarray) -> Dict[str, np.ndarray]:
        goals, keepers = [], []
        for t in sorted({max(0, kick + offset) for offset in GOAL_FRAMES}):
            goal = self.keeper_finder.goal(frames[t])
            goals.append(goal)
            keepers.append(self.keeper_finder.keeper(frames[t], goal, kickers[t]))
        return {'goals': np.array(goals), 'keepers': np.array(keepers)}

    @staticmethod
    def scene_change(frames: np.ndarray) -> float:
        """Smallest correlation between two frames 0.4 s apart: low for a cut and also for a slow fade."""
        small = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA) for frame in frames]
        thumbs = np.array([cv2.GaussianBlur(image, (5, 5), 0) for image in small], float).reshape(len(frames), -1)
        thumbs -= thumbs.mean(axis=1, keepdims=True)
        thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True) + 1e-6
        return float((thumbs[:-10] * thumbs[10:]).sum(axis=1).min()) if len(thumbs) > 10 else 1.0

    def verify(self, frames: np.ndarray, expected_kick: int, cuts: Sequence[int] = ()) -> Verdict:
        """Check a clip whose kick should be around ``expected_kick``; ``cuts`` are the frames where a new shot starts."""
        limits = self.settings
        ball = self.measure_kick(frames)
        kick = self.confirmed_kick(ball['kicks'], ball['flights'], limits['kick_agreement'])
        if kick is None:
            return Verdict('the ball is not clearly kicked')
        if abs(kick - expected_kick) > limits['kick_tolerance']:
            return Verdict('the kick is not where it was expected', kick)
        if kick < limits['frames_before']:
            return Verdict(f'only {kick} frames before the kick', kick)
        if len(frames) - kick < limits['frames_after']:
            return Verdict(f'only {len(frames) - kick} frames after the kick', kick)

        first = kick - limits['frames_before']
        # After the kick the camera may turn very fast to follow the ball: there only a sharp cut counts.
        if self.scene_change(frames[first:kick + 1]) < limits['min_scene_similarity'] or \
                any(first < cut < kick + limits['frames_after'] for cut in cuts):
            return Verdict('the scene changes inside the clip', kick)
        run_up = ball['kickers'][first:kick + 1]
        if np.isfinite(run_up[:, 0]).mean() < limits['min_kicker_seen']:
            return Verdict('the kicker is not always visible', kick)

        found = self.measure_goal(frames, kick, ball['kickers'])
        goals, keepers = (np.isfinite(found[name][:, 0]).sum() for name in ('goals', 'keepers'))
        if goals < len(GOAL_FRAMES) or keepers < limits['min_keeper_frames']:
            return Verdict('goal or goalkeeper not found', kick)
        # Seen from behind the goal, the goalkeeper is much larger than the kicker.
        if box_height(found['keepers']) > limits['max_keeper_to_kicker'] * box_height(run_up):
            return Verdict('seen from behind the goal', kick)
        return Verdict(None, kick)

    @staticmethod
    def confirmed_kick(kicks: List[Optional[int]], flights: List[bool], agreement: int) -> Optional[int]:
        """A kick is trusted if the ball is seen flying away, or if both resolutions give the same moment."""
        flying = [kick for kick, flight in zip(kicks, flights) if flight]
        if flying:
            return int(flying[0])
        if None not in kicks and max(kicks) - min(kicks) <= agreement:
            return int(kicks[0])
        return None
