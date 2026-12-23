"""Redraw a penalty from the measured poses and pitch calibration, with the prediction: no footage is shown.

The kicker, the goalkeeper and the pitch are where they were measured in the clip; clothes and colours are
invented. The view is the one of the camera at the contact, kept still: the camera movement is removed with the
pitch calibration. The run-up is played in slow motion and stops at the contact for the prediction, made without
seeing that clip in training. Then the players go on, and the ball goes to the annotated side: its path is not
measured, it is a straight line to the annotated side and height.

The movement after the contact is only drawn: the model never sees it. It is measured here, the first time a clip
is drawn, and kept in ``paths.schematic_dir/after_contact``, away from the data used by the models.

It needs ``extract_wholebody.py``, ``extract_keeper.py --pose`` and ``extract_pitch.py`` for the clip, and a
``predictions.csv`` with left and right. Each clip gives a GIF and an MP4 in ``paths.schematic_dir``. Compare each
one with its clip before publishing it: the goalkeeper is sometimes the wrong person.

    python scripts/diagnostics/render_schematic.py --predictions path/to/predictions.csv --list
    python scripts/diagnostics/render_schematic.py --predictions path/to/predictions.csv --clips penalty_012
"""
import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import yaml
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.utils import logger

FPS = 25
WIDTH, HEIGHT, OVERSAMPLING = 960, 480, 2
GOAL_LINE, HALF_GOAL, BAR = 52.5, 3.66, 2.44  # metres, origin at the centre spot
SPOT = 11.0
# COCO-WholeBody: joints that swap together when the pose model takes left for right
ARMS = ([5, 7, 9], [6, 8, 10])
LEGS = ([11, 13, 15, 17, 18, 19], [12, 14, 16, 20, 21, 22])
JOINTS = 23
FONT_FAMILIES = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']  # the first one installed
AFTER = 16  # frames drawn after the contact
FONTS = {}  # by size and weight
FLIGHT = 12  # frames the ball takes to the goal: invented, about half a second
# BGR
SKY, GRASS, GRASS_LIGHT = (46, 36, 30), (58, 120, 52), (64, 134, 58)
WHITE, GREY, NET = (245, 248, 245), (185, 185, 185), (120, 120, 120)
ACCENT, GOOD, BAD = (60, 200, 255), (110, 215, 110), (90, 90, 240)
KICKER = {'name': 'kicker', 'shirt': (210, 90, 40), 'shorts': WHITE, 'socks': WHITE, 'skin': (140, 170, 215)}
KEEPER = {'name': 'keeper', 'shirt': (150, 80, 160), 'shorts': (50, 40, 50), 'socks': (150, 80, 160), 'skin': (150, 180, 220)}


def project(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.atleast_2d(points).astype(float)
    result = np.c_[points, np.ones(len(points))] @ homography.T
    return result[:, :2] / result[:, 2:]


def smooth(values: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian smoothing along time; the first and last frames are repeated at the ends."""
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    flat = values.reshape(len(values), -1)
    padded = np.pad(flat, ((radius, radius), (0, 0)), mode='edge')
    columns = [np.convolve(padded[:, k], kernel / kernel.sum(), mode='valid') for k in range(flat.shape[1])]
    return np.stack(columns, axis=1).reshape(values.shape)


def fill_gaps(values: np.ndarray) -> np.ndarray:
    flat = values.reshape(len(values), -1).copy()
    known = np.flatnonzero(np.isfinite(flat).all(axis=1))
    for k in range(flat.shape[1]):
        flat[:, k] = np.interp(np.arange(len(flat)), known, flat[known, k])
    return flat.reshape(values.shape)


def untangle(points: np.ndarray, contact: int) -> np.ndarray:
    """Undo left-right swaps of arms and legs: going away from the contact, keep the closest assignment."""
    points = points.copy()
    for t in [*range(contact - 1, -1, -1), *range(contact + 1, len(points))]:
        near = t + 1 if t < contact else t - 1
        centre, centre_near = points[t, 11:13].mean(axis=0), points[near, 11:13].mean(axis=0)
        for left, right in (ARMS, LEGS):
            now, after = points[t] - centre, points[near] - centre_near
            kept = np.abs(now[left] - after[left]).sum() + np.abs(now[right] - after[right]).sum()
            swapped = np.abs(now[right] - after[left]).sum() + np.abs(now[left] - after[right]).sum()
            if swapped < kept:
                points[t, left + right] = points[t, right + left]
    return points


def measure_after_contact(paths, config_file: str, clip: str) -> Path:
    """Poses and calibration of the frames after the contact, for the drawing only."""
    output = paths.schematic_dir / 'after_contact' / f'{clip}.npz'
    if output.exists():
        return output
    from rtmlib import RTMPose
    from penalty_visual.processing.video_processor import VideoProcessor
    from penalty_visual.tracking.kicker_gap_filler import KickerGapFiller, drop_outliers
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pose'))
    from extract_pitch import PitchCalibrator

    class DivingFiller(KickerGapFiller):
        """A diving goalkeeper moves faster and their box gets much shorter."""
        MAX_STEP, MIN_HEIGHT_RATIO = 0.6, 0.35

    config = Config.from_yaml(config_file)
    with open(config_file, encoding='utf-8') as f:
        settings = yaml.safe_load(f)
    with VideoProcessor(str(paths.videos_dir / f'{clip}.mp4')) as processor:
        images = processor.extract_all_frames_as_array()
    with np.load(paths.kicker_crops_dir / f'{clip}.npz', allow_pickle=True) as crop:
        kick, kicker_boxes = int(crop['kick_frame']), drop_outliers(crop['kicker_boxes'])
    keeper_boxes = np.full((len(images), 4), np.nan)
    with np.load(paths.keeper_boxes_dir / f'{clip}.npz') as found:
        keeper_boxes[found['frame_indices']] = found['keeper_boxes']
    frames = np.arange(kick, min(kick + AFTER, len(images)))
    pose = RTMPose(settings['wholebody']['model'], model_input_size=tuple(settings['wholebody']['input_size']),
                   backend='onnxruntime', device='cpu')
    points = {}
    for name, filler, boxes, margin in (('kicker', KickerGapFiller, kicker_boxes, settings['wholebody']['box_margin']),
                                        ('keeper', DivingFiller, keeper_boxes, settings['keeper']['pose_margin'])):
        boxes = filler(config.yolo.gap_filler_weights).fill(images, boxes, kick - 1, frames[-1] + 1)
        points[name] = np.full((len(frames), JOINTS, 2), np.nan)
        for t, i in enumerate(frames):
            if np.isfinite(boxes[i]).all():
                grow = (boxes[i, 2:] - boxes[i, :2]) * margin
                points[name][t] = pose(images[i], bboxes=[[*(boxes[i, :2] - grow), *(boxes[i, 2:] + grow)]])[0][0, :JOINTS]
    calibrator = PitchCalibrator(paths.calibration_repo_dir, paths.calibration_weights_dir, settings['pitch'], 'cpu')
    calibrated = sorted({*range(kick + 4, frames[-1], 5), int(frames[-1])})
    homographies = np.stack([calibrator.homography(images[i]) for i in calibrated])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, frame_indices=frames, calibrated=calibrated, homographies=homographies, **points)
    return output


class Scene:
    """Everything in the still view of the contact frame, in pixels of the original video."""

    def __init__(self, paths, clip: str, after: Optional[Path] = None):
        with np.load(paths.pitch_calibration_dir / f'{clip}.npz') as found:
            valid = np.isfinite(found['homographies'][:, 0, 0])
            calibrated, homographies = found['frame_indices'][valid], found['homographies'][valid]
            contact = int(found['kick_frame']) - 1
        if len(calibrated) < 2:
            raise ValueError('no calibration')
        with np.load(paths.keeper_keypoints_dir / f'{clip}.npz') as found:
            keeper, keeper_frames = found['keypoints'][:, :JOINTS], found['frame_indices']
        with np.load(paths.wholebody_keypoints_dir / f'{clip}.npz') as found:
            kicker, kicker_frames = found['keypoints'][:, :JOINTS], found['frame_indices']
        frames = np.array([i for i in keeper_frames if i in set(kicker_frames.tolist()) and i >= calibrated[0]])
        if len(frames) < 15 or calibrated[-1] < contact - 5:
            raise ValueError('too few calibrated frames before the contact')
        kicker = kicker[np.searchsorted(kicker_frames, frames)]
        keeper = keeper[np.searchsorted(keeper_frames, frames)]
        for name, points in (('kicker', kicker), ('goalkeeper', keeper)):
            if np.isfinite(points[:, 0, 0]).mean() < 0.8:
                raise ValueError(f'{name} missing in too many frames')
        self.contact = len(frames) - 1
        if after:
            with np.load(after) as found:
                valid = np.isfinite(found['homographies'][:, 0, 0])
                frames = np.r_[frames, found['frame_indices']]
                calibrated = np.r_[calibrated, found['calibrated'][valid]]
                homographies = np.concatenate([homographies, found['homographies'][valid]])
                kicker = np.concatenate([kicker, found['kicker']])
                keeper = np.concatenate([keeper, found['keeper']])

        # The view of every frame, from the image positions of four pitch points around the scene.
        side = np.sign(project(homographies[-1], kicker[np.isfinite(kicker[:, 0, 0])][-1, 15:17])[0, 0])
        self.goal_x, self.inwards = side * GOAL_LINE, -side
        corners = np.array([[self.goal_x, -9.16], [self.goal_x, 9.16], [self.goal_x + 16.5 * self.inwards, 9.16],
                            [self.goal_x + 16.5 * self.inwards, -9.16]])
        seen = np.stack([project(np.linalg.inv(h), corners) for h in homographies])
        seen = np.stack([np.stack([np.interp(frames, calibrated, seen[:, c, k]) for k in range(2)], axis=1)
                         for c in range(4)], axis=1)
        self.view = cv2.getPerspectiveTransform(corners.astype(np.float32), seen[self.contact].astype(np.float32))
        self.kicker = self._still(kicker, seen)
        self.keeper = self._still(keeper, seen)

    def _still(self, points: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """Joints moved to the still view: the feet through the pitch plane, the body by the local scale."""
        points, still = untangle(fill_gaps(points), self.contact), []
        for frame, corners in zip(points, seen):
            to_still = cv2.getPerspectiveTransform(corners.astype(np.float32), seen[self.contact].astype(np.float32))
            feet = frame[15:17].mean(axis=0)
            around = project(to_still, np.array([feet, feet - [20, 0], feet + [20, 0]]))
            scale = np.linalg.norm(around[2] - around[1]) / 40
            still.append(around[0] + (frame - feet) * scale)
        return smooth(np.array(still))

    def pitch(self, across: float, from_goal: float) -> np.ndarray:
        """Image position of a pitch point: metres across from the goal centre and away from the goal line."""
        return project(self.view, np.array([self.goal_x + self.inwards * from_goal, across]))[0]

    def up(self, across: float, from_goal: float, height: float) -> np.ndarray:
        """Image position of a point above the pitch. The camera is far: a metre up is as long as one sideways."""
        base = self.pitch(across, from_goal)
        ground = project(np.linalg.inv(self.view), np.array([base - [5, 0], base + [5, 0]]))
        return base - [0, height * 10 / np.linalg.norm(ground[1] - ground[0])]


class Canvas:
    """Draws the scene, zoomed on the kicker and the goal."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.width, self.height = WIDTH * OVERSAMPLING, HEIGHT * OVERSAMPLING
        goal = [scene.up(y, 0, z) for y in (-HALF_GOAL, HALF_GOAL) for z in (0, BAR)]
        points = np.concatenate([scene.kicker[:, :17].reshape(-1, 2), scene.keeper[:, :17].reshape(-1, 2), goal])
        low, high = points.min(axis=0), points.max(axis=0)
        self.zoom = min(self.width * 0.86 / (high - low)[0], self.height * 0.6 / (high - low)[1])
        self.centre, self.offset = (low + high) / 2, np.array([self.width / 2, self.height * 0.56])
        # Screen left is the kicker's left in every calibrated view.
        first, second = (-HALF_GOAL, HALF_GOAL)
        self.left_post, self.right_post = sorted((first, second), key=lambda y: scene.pitch(y, 0)[0])
        # Thickness of the limbs: the tallest usual height, so that it does not change when a player bends or dives.
        tall = lambda track: np.percentile(np.linalg.norm(track[:, 5:7].mean(axis=1) - track[:, 15:17].mean(axis=1), axis=1), 80)
        self.sizes = {'kicker': tall(scene.kicker) / 0.82 * self.zoom, 'keeper': tall(scene.keeper) / 0.82 * self.zoom}
        self.background = self._background()

    def at(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points) - self.centre) * self.zoom + self.offset

    def _line(self, image: np.ndarray, metres: List[Tuple[float, float]], thickness: int = 5) -> None:
        points = self.at(np.array([self.scene.pitch(*point) for point in metres]))
        cv2.polylines(image, [points.astype(np.int32)], False, WHITE, thickness, cv2.LINE_AA)

    def _background(self) -> np.ndarray:
        image, scene = np.full((self.height, self.width, 3), GRASS, np.uint8), self.scene
        for k in range(1, 8, 2):
            band = [scene.pitch(y, d) for y, d in ((-34, 5.5 * k), (34, 5.5 * k), (34, 5.5 * k + 5.5), (-34, 5.5 * k + 5.5))]
            cv2.fillPoly(image, [self.at(band).astype(np.int32)], GRASS_LIGHT, cv2.LINE_AA)
        a, b = self.at([scene.pitch(-34, 0), scene.pitch(34, 0)])
        edge = [(x, a[1] + (x - a[0]) * (b - a)[1] / (b - a)[0] - 0.02 * self.height) for x in (0, self.width)]
        cv2.fillPoly(image, [np.array([(0, 0), (self.width, 0), edge[1], edge[0]], np.int32)], SKY, cv2.LINE_AA)
        self._line(image, [(-34, 0), (34, 0)])
        for half, depth in ((20.16, 16.5), (9.16, 5.5)):
            self._line(image, [(-half, 0), (-half, depth), (half, depth), (half, 0)])
        angles = np.linspace(-0.926, 0.926, 40)
        self._line(image, [(9.15 * np.sin(t), SPOT + 9.15 * np.cos(t)) for t in angles])
        for y in np.linspace(-HALF_GOAL, HALF_GOAL, 17):
            self._net(image, (y, 0), (y, BAR))
        for z in np.linspace(0, BAR, 8):
            self._net(image, (-HALF_GOAL, z), (HALF_GOAL, z))
        self.frame_of_goal(image)
        return image

    def _net(self, image: np.ndarray, start: Tuple[float, float], end: Tuple[float, float]) -> None:
        a, b = self.at([self.scene.up(y, 0, z) for y, z in (start, end)]).astype(int)
        cv2.line(image, tuple(a), tuple(b), NET, 2, cv2.LINE_AA)

    def frame_of_goal(self, image: np.ndarray) -> None:
        points = [self.scene.up(y, 0, z) for y, z in ((-HALF_GOAL, 0), (-HALF_GOAL, BAR), (HALF_GOAL, BAR), (HALF_GOAL, 0))]
        cv2.polylines(image, [self.at(points).astype(np.int32)], False, WHITE, 13, cv2.LINE_AA)

    def goal_point(self, side: float, height: float) -> np.ndarray:
        """``side`` from 0 (kicker's left post) to 1 (right post), ``height`` from 0 to 1 (bar)."""
        across = self.left_post + (self.right_post - self.left_post) * side
        return self.at(self.scene.up(across, 0, BAR * height))

    def body(self, image: np.ndarray, joints: np.ndarray, colours: dict) -> None:
        joints, size = self.at(joints), self.sizes[colours['name']]
        thick = lambda share: max(2, int(size * share))
        point = lambda p: tuple(int(v) for v in p)

        def limb(a: int, b: int, colour: tuple, share: float, part: float = 1.0) -> None:
            cv2.line(image, point(joints[a]), point(joints[a] + (joints[b] - joints[a]) * part), colour, thick(share), cv2.LINE_AA)

        shadow = joints[15:17].mean(axis=0)
        cv2.ellipse(image, point(shadow), (thick(0.24), thick(0.05)), 0, 0, 360, (42, 94, 40), -1, cv2.LINE_AA)
        for hip, knee, ankle, heel, toe in ((11, 13, 15, 19, 17), (12, 14, 16, 22, 20)):
            limb(hip, knee, colours['skin'], 0.085)
            limb(knee, ankle, colours['socks'], 0.07)
            limb(hip, knee, colours['shorts'], 0.125, 0.6)
            limb(heel, toe, (30, 30, 30), 0.05)
        trunk = joints[[5, 6, 12, 11]].astype(np.int32)
        cv2.fillPoly(image, [trunk], colours['shirt'], cv2.LINE_AA)
        cv2.polylines(image, [trunk], True, colours['shirt'], thick(0.1), cv2.LINE_AA)
        for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
            limb(elbow, wrist, colours['skin'], 0.055)
            limb(shoulder, elbow, colours['shirt'], 0.065)
        neck, head = joints[5:7].mean(axis=0), joints[3:5].mean(axis=0)
        cv2.line(image, point(neck), point(head), colours['skin'], thick(0.06), cv2.LINE_AA)
        cv2.circle(image, point(head), thick(0.075), colours['skin'], -1, cv2.LINE_AA)
        cv2.ellipse(image, point(head), (thick(0.078), thick(0.078)), 0, 180, 360, (45, 50, 60), -1, cv2.LINE_AA)

    def ball(self, image: np.ndarray, position: np.ndarray, radius: float) -> None:
        centre = tuple(int(v) for v in position)
        cv2.circle(image, centre, max(4, int(radius)), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, centre, max(4, int(radius)), (70, 70, 70), 2, cv2.LINE_AA)

    def scenery(self, step: float) -> np.ndarray:
        """The two players at a time of the clip (frames, fractions allowed)."""
        image = self.background.copy()
        self.players(image, step)
        return image

    def players(self, image: np.ndarray, step: float) -> None:
        scene = self.scene
        low = min(int(step), len(scene.kicker) - 1)
        high, share = min(low + 1, len(scene.kicker) - 1), step - low
        for track, colours in ((scene.keeper, KEEPER), (scene.kicker, KICKER)):
            self.body(image, track[low] * (1 - share) + track[high] * share, colours)

    def ball_on_spot(self) -> Tuple[np.ndarray, float]:
        ground, top = self.at([self.scene.pitch(0, SPOT), self.scene.up(0, SPOT, 0.24)])
        return (ground + top) / 2, float(ground[1] - top[1]) / 2


def load_font(size: float, bold: bool = True) -> ImageFont.FreeTypeFont:
    key = (round(size), bold)
    if key not in FONTS:
        style = font_manager.FontProperties(family=FONT_FAMILIES, weight='bold' if bold else 'normal')
        FONTS[key] = ImageFont.truetype(font_manager.findfont(style), key[0])
    return FONTS[key]


def text(image: np.ndarray, words: str, position: Tuple[float, float], size: float, colour: tuple,
         centred: bool = False, bold: bool = True) -> None:
    """``position`` is the left end, or the middle, of the base line. A dark outline keeps it readable on the pitch."""
    font, outline = load_font(size, bold), round(size / 7)
    x, y = (round(v) for v in position)
    anchor = 'ms' if centred else 'ls'
    left, top, right, bottom = font.getbbox(words, anchor=anchor, stroke_width=outline)
    box = [max(0, int(x + left) - 2), max(0, int(y + top) - 2), int(x + right) + 2, int(y + bottom) + 2]
    region = Image.fromarray(image[box[1]:box[3], box[0]:box[2]])
    ImageDraw.Draw(region).text((x - box[0], y - box[1]), words, font=font, fill=colour, anchor=anchor,
                                stroke_width=outline, stroke_fill=SKY)
    image[box[1]:box[3], box[0]:box[2]] = np.asarray(region)


def ease(value: float) -> float:
    return value * value * (3 - 2 * value)


def animate(canvas: Canvas, prediction: pd.Series, slow: int) -> List[np.ndarray]:
    left, side, height = prediction['p_left'], prediction['label'], prediction['height']
    predicted, confidence = ('left', left) if left >= 0.5 else ('right', 1 - left)
    correct, margin = predicted == side, 0.035 * canvas.width
    start, radius = canvas.ball_on_spot()
    target = canvas.goal_point({'left': 0.14, 'right': 0.86}[side], {'low': 0.12, 'mid': 0.48, 'high': 0.82}[height])
    end_radius = radius * np.linalg.norm(canvas.goal_point(0, 0) - canvas.goal_point(0, 1)) / BAR * 0.12 / radius
    contact, last, frames = canvas.scene.contact, len(canvas.scene.kicker) - 1, []

    def halves(image: np.ndarray, strength: float) -> None:
        layer = image.copy()
        for name, a, b in (('left', 0.0, 0.5), ('right', 0.5, 1.0)):
            box = np.array([canvas.goal_point(x, z) for x, z in ((a, 0), (b, 0), (b, 1), (a, 1))], np.int32)
            cv2.fillPoly(layer, [box], ACCENT if name == predicted else (90, 80, 75), cv2.LINE_AA)
        cv2.addWeighted(layer, 0.5 * strength, image, 1 - 0.5 * strength, 0, image)
        for name, middle, value in (('left', 0.25, left), ('right', 0.75, 1 - left)):
            x, y = canvas.goal_point(middle, 1.0)
            text(image, f'{value:.0%}', (x, y - 0.03 * canvas.height), 48, ACCENT if name == predicted else GREY, True)
        canvas.frame_of_goal(image)

    def add(step: float, strength: float = 0.0, flight: float = 0.0) -> None:
        image = canvas.background.copy()
        if strength > 0:
            halves(image, strength)
        if flight > 0:
            for share in np.arange(0, flight, 0.05):
                cv2.circle(image, tuple(int(v) for v in start + (target - start) * share), 4, WHITE, -1, cv2.LINE_AA)
        canvas.players(image, step)
        canvas.ball(image, start + (target - start) * flight, radius + (end_radius - radius) * flight)
        text(image, 'Run-up' if strength == 0 else 'Contact: where will it go?', (margin, 0.09 * canvas.height), 44, WHITE)
        if strength > 0:
            text(image, f'Model: {predicted} {confidence:.0%}', (margin, 0.165 * canvas.height), 56, ACCENT)
        if flight >= 1:
            text(image, f"Shot: {side}, {'correct' if correct else 'wrong'}", (margin, 0.24 * canvas.height), 56,
                 GOOD if correct else BAD)
        cv2.rectangle(image, (0, int(0.925 * canvas.height)), (canvas.width, canvas.height), SKY, -1)
        text(image, 'Redrawn from measured poses. Ball after the contact: annotated side, not a measured path.',
             (margin, 0.975 * canvas.height), 30, GREY, bold=False)
        frames.append(cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))

    for step in np.arange(0, contact + 1e-6, 1 / slow):
        add(step)
    for k in range(10):
        add(contact, ease((k + 1) / 10))
    frames += [frames[-1]] * 40
    for step in np.arange(contact + 1 / slow, last + 1e-6, 1 / slow):
        add(step, 1.0, min(1.0, (step - contact) / FLIGHT))
    return frames + [frames[-1]] * 55


def save(frames: List[np.ndarray], output: Path) -> None:
    raw = b''.join(frame.tobytes() for frame in frames)
    source = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
              '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-']
    subprocess.run([*source, '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(output.with_suffix('.mp4'))],
                   input=raw, check=True)
    palette = 'split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle'
    subprocess.run([*source, '-vf', palette, '-loop', '0', str(output.with_suffix('.gif'))], input=raw, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--predictions', type=Path, required=True, help='CSV with clip, label, p_left and p_right')
    parser.add_argument('--clips', nargs='+', default=[], help='Clips to draw, e.g. penalty_012')
    parser.add_argument('--list', action='store_true', help='List the clips that can be drawn, the largest kicker first')
    parser.add_argument('--slow', type=int, default=2, help='How many times slower the run-up is')
    args = parser.parse_args()
    paths = Config.from_yaml(args.config).paths
    annotations = pd.read_csv(paths.annotations_file)
    annotations['clip'] = annotations['video_file'].map(lambda name: Path(name).stem)
    table = pd.read_csv(args.predictions).merge(annotations.drop(columns=['video_file', 'side']), on='clip')

    if args.list:
        rows = []
        for row in table.itertuples():
            try:
                scene = Scene(paths, row.clip)
            except (FileNotFoundError, ValueError):
                continue
            size = np.linalg.norm(scene.kicker[-1, 5:7].mean(axis=0) - scene.kicker[-1, 15:17].mean(axis=0))
            rows.append((row.clip, row.camera_angle, row.foot, row.label, row.height, row.saved,
                         round(row.p_left, 2), (row.p_left >= 0.5) == (row.label == 'left'), round(size)))
        names = ['clip', 'camera', 'foot', 'side', 'height', 'result', 'p_left', 'correct', 'pixels']
        print(pd.DataFrame(rows, columns=names).sort_values('pixels', ascending=False).head(40).to_string(index=False))
        return

    paths.schematic_dir.mkdir(parents=True, exist_ok=True)
    for clip in args.clips:
        row = table[table['clip'] == clip]
        if row.empty:
            raise SystemExit(f'{clip} has no left or right prediction')
        scene = Scene(paths, clip, measure_after_contact(paths, args.config, clip))
        frames = animate(Canvas(scene), row.iloc[0], args.slow)
        save(frames, paths.schematic_dir / clip)
        size = (paths.schematic_dir / f'{clip}.gif').stat().st_size / 1e6
        logger.info(f'{clip}: {len(frames) / FPS:.1f} s, GIF {size:.1f} MB in {paths.schematic_dir}')


if __name__ == '__main__':
    main()
