from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from penalty_visual.analysis.camera_motion import estimate_camera_motion


@dataclass
class Departure:
    """``kick_frame`` is the first frame in which the ball has left its resting spot."""
    kick_frame: int
    # True when the ball was also seen in flight right after leaving the spot.
    flight_seen: bool
    # Frames between the last sighting at rest and the first one in flight (or the end of the search).
    gap: int


class BallDepartureAnalyzer:
    """Find the kick as the moment the ball leaves its resting spot.

    The camera pans during the run-up, so the resting spot is followed with the
    motion of the background (sparse optical flow), and a ball detection counts
    as "at rest" when it falls on the spot predicted from the previous frames.
    The detector often loses the ball when the foot gets close, so the spot is
    also searched for the look of the resting ball (template matching). The kick
    is right after the last sighting at rest. If the ball is seen in flight, the
    flight is prolonged backwards to the spot to find when it left.
    """

    REST_TOLERANCE = 0.6  # distance from the predicted spot, in ball diameters
    MIN_REST_FRAMES = 4
    MAX_HIDDEN = 15  # frames without sightings before the resting ball is considered lost
    MIN_SIMILARITY = 0.8  # correlation between the spot and the look of the resting ball
    PATCH_SIZE = 24  # side in pixels of the patches compared
    MAX_BALL_TO_KICKER = 0.4  # larger "balls" are false detections

    def __init__(self, frames: np.ndarray, ball_detections: List[Dict], player_detections: List[Dict]):
        self.frames = frames
        self.num_frames = len(frames)
        self.kicker = self._first_boxes(player_detections)
        self.ball = self._first_boxes(ball_detections)
        self.kicker_height = float(np.nanmedian(self.kicker[:, 3] - self.kicker[:, 1])) \
            if np.isfinite(self.kicker).any() else np.nan
        size = np.maximum(self.ball[:, 2] - self.ball[:, 0], self.ball[:, 3] - self.ball[:, 1])
        self.ball[size > self.MAX_BALL_TO_KICKER * self.kicker_height] = np.nan

    def _first_boxes(self, detections: List[Dict]) -> np.ndarray:
        boxes = np.full((self.num_frames, 4), np.nan)
        for data in detections:
            if data['detections'] and 0 <= data['frame'] < self.num_frames:
                boxes[data['frame']] = data['detections'][0]['bbox']
        return boxes

    def _patch(self, t: int, centre: np.ndarray, diameter: float, margin: float = 0.0) -> np.ndarray:
        """Square patch around a point, 1.6 ball diameters wide plus a margin, at a fixed ball size."""
        scale = self.PATCH_SIZE / (1.6 * diameter)
        side = int(round(self.PATCH_SIZE * (1 + 2 * margin / 1.6)))
        matrix = np.float64([[scale, 0, side / 2 - scale * centre[0]], [0, scale, side / 2 - scale * centre[1]]])
        return cv2.warpAffine(self.frames[t], matrix, (side, side), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def _find_ball_on_spot(self, t: int, spot: np.ndarray, diameter: float, template: np.ndarray) -> \
            Tuple[float, np.ndarray]:
        """Best correlation with the resting ball within half a ball of the spot, and its position."""
        area = self._patch(t, spot, diameter, margin=0.5)
        scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        centre = (np.array(scores.shape[::-1]) - 1) / 2
        return float(score), spot + (np.array([x, y]) - centre) * 1.6 * diameter / self.PATCH_SIZE

    def _rest_chains(self, centres: np.ndarray, sizes: np.ndarray, motion: np.ndarray) -> List[Tuple[List[int], Dict]]:
        """Runs of sightings that stay on the same spot of the pitch, with the spot followed in every frame."""
        chains, used = [], np.zeros(self.num_frames, bool)
        for start in np.where(np.isfinite(centres[:, 0]))[0]:
            if used[start]:
                continue
            spot, diameter, frames, spots = centres[start].copy(), sizes[start], [int(start)], {int(start): centres[start]}
            detected, template = 1, None
            for t in range(start + 1, self.num_frames):
                spot = motion[t - 1][:, :2] @ spot + motion[t - 1][:, 2]
                if np.isfinite(centres[t, 0]) and \
                        np.linalg.norm(centres[t] - spot) <= self.REST_TOLERANCE * max(diameter, sizes[t] * 0.7):
                    frames.append(t)
                    used[t] = True
                    detected += 1
                    spot = 0.5 * spot + 0.5 * centres[t]
                    diameter = np.nanmedian([sizes[f] for f in frames[-9:]])
                    if detected >= self.MIN_REST_FRAMES:
                        template = self._patch(t, centres[t], diameter)
                elif template is not None:
                    score, position = self._find_ball_on_spot(t, spot, diameter, template)
                    if score >= self.MIN_SIMILARITY:
                        frames.append(t)
                        spot = position
                        template = self._patch(t, position, diameter)
                spots[t] = spot.copy()
                if t - frames[-1] > self.MAX_HIDDEN:
                    break
            if detected >= self.MIN_REST_FRAMES:
                chains.append((frames, spots))
        return chains

    def find_departure(self) -> Optional[Departure]:
        if not np.isfinite(self.kicker_height) or not np.isfinite(self.ball).any():
            return None
        centres = (self.ball[:, :2] + self.ball[:, 2:]) / 2
        sizes = np.maximum(self.ball[:, 2] - self.ball[:, 0], self.ball[:, 3] - self.ball[:, 1])
        seen = np.isfinite(self.kicker[:, 0])
        times = np.arange(self.num_frames)
        feet = np.stack([np.interp(times, times[seen], ((self.kicker[:, 0] + self.kicker[:, 2]) / 2)[seen]),
                         np.interp(times, times[seen], self.kicker[:, 3][seen])], axis=1)

        best = None
        for frames, spots in self._rest_chains(centres, sizes, estimate_camera_motion(self.frames, self.kicker)):
            last = frames[-1]
            # The kicker must be next to the ball when it leaves.
            distance = np.linalg.norm(spots[last] - feet[last]) / self.kicker_height
            if distance > 1.0:
                continue
            departure = self._departure_after(frames, spots, centres, sizes)
            score = len(frames) + (30 if departure.flight_seen else 0) - 20 * distance
            if best is None or score > best[0]:
                best = (score, departure)
        return best[1] if best else None

    def _departure_after(self, frames: List[int], spots: Dict, centres: np.ndarray, sizes: np.ndarray) -> Departure:
        """First frame with the ball away from its spot, for a ball that rested in ``frames``."""
        diameter = float(np.nanmedian(sizes[frames]))
        flight = []
        # The penalty mark under the ball may be detected as a ball after the kick: an earlier flight wins.
        for t in range(frames[0] + 1, min(self.num_frames, frames[-1] + self.MAX_HIDDEN + 1)):
            if t not in spots or not np.isfinite(centres[t, 0]):
                continue
            offset = np.linalg.norm(centres[t] - spots[t])
            if offset <= self.REST_TOLERANCE * diameter:
                continue
            if flight and (t - flight[-1][0] > 3 or offset <= flight[-1][1]):
                flight = []
            if diameter < offset < 3.0 * self.kicker_height or flight:
                flight.append((t, offset))
            if len(flight) >= 2 and flight[-1][1] - flight[-2][1] > 0.5 * diameter * (flight[-1][0] - flight[-2][0]):
                (t1, d1), (t2, d2) = flight[-2:]
                speed = (d2 - d1) / (t2 - t1)
                last_rest = max(f for f in frames if f < t1)
                # Moment at which the flight, prolonged backwards, reaches the resting spot.
                left = t1 - d1 / speed
                kick = int(np.clip(np.floor(left) + 1, last_rest + 1, t1))
                return Departure(kick, True, t1 - last_rest)
        last = frames[-1]
        return Departure(min(last + 1, self.num_frames - 1), False, min(self.MAX_HIDDEN, self.num_frames - 1 - last))
