"""Extract penalty clips from long match videos, in the same format as the dataset clips.

Put the videos in the folder ``paths.long_videos_dir`` of the config and run:

    python scripts/data/extract_penalties.py run

The clips are written in ``clips/penalty_XXX.mp4`` inside ``paths.new_clips_dir`` (1280x720, 25 fps, H.264,
no audio), numbered after the last clip already in use. The dataset itself is never changed.
Videos already searched and clips already written are skipped, so the same command can be
repeated whenever new videos are added.

``run`` does two steps, also available on their own to check the result in between:

1. ``find`` writes ``candidates.csv`` (one row per possible penalty) and ``previews/``
   (one sheet per video, one strip per candidate). ``keep`` is ``no`` for likely replays.
2. ``cut`` writes the candidates with ``keep`` equal to ``yes``. Before this step ``keep``,
   ``start`` and ``end`` (seconds in the source video) can be corrected by hand.

How a penalty is found: the video is split at the camera cuts and only the shots with enough
grass and few people on it are kept. Two signs are then needed: somebody sprints (run-up of the
kicker or dive of the goalkeeper) and the ball, found with the project YOLO weights, leaves its
resting spot next to the kicker (``BallDepartureAnalyzer``). If the ball is never seen at rest
the sprint alone is used, and ``note`` says so. When many candidates of a video share the same
view, as in a shoot-out, the ones with another view, or right after another penalty, are marked as replays.

Limits: it is made for shoot-outs. Penalties taken during a match, with the other players
around the box, are skipped with the default ``--max_people``. In compilations, where every
penalty has its own view, replays are not recognised.
"""
import argparse
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from penalty_visual.analysis.ball_departure_analyzer import BallDepartureAnalyzer
from penalty_visual.analysis.camera_motion import estimate_camera_motion
from penalty_visual.config.config import Config, add_config_option
from penalty_visual.utils import logger

# Most common format among the dataset clips.
CLIP_WIDTH, CLIP_HEIGHT, CLIP_FPS = 1280, 720, 25

VIDEO_SUFFIXES = {'.mp4', '.mov', '.mkv', '.webm', '.avi'}

THUMB_WIDTH, THUMB_HEIGHT = 64, 36
BANNER_ROWS = 6  # bottom rows of the thumbnail, where advertising banners appear
CUT_MIN_DIFF = 12.0  # mean grey-level change between two frames
CUT_MIN_RATIO = 3.0  # same change, compared with the neighbouring frames
CUT_MIN_AREA = 0.25  # share of the image that changes: LED boards switching colour stay below
DETECTION_STEP = 2  # people are detected every other frame
BATCH_SIZE = 8
SMOOTHING = 0.2  # seconds

# The ball is searched at the training resolution first, then at a higher one for small balls.
BALL_SIZES = (640, 1280)
BALL_CONFIDENCE = 0.25
# Long shots can hold more than one penalty: the ball is searched in overlapping windows (seconds).
WINDOW, WINDOW_STEP = 12, 6
# They are also read in overlapping parts (seconds), to limit the memory.
PART, PART_OVERLAP = 30, 8
SAME_KICK = 2.0  # kicks closer than this (seconds) are the same one
REPLAY_DELAY = 14.5  # in a shoot-out nobody kicks again within this time (seconds)
# Seconds around the ball departure in which somebody must sprint.
SPRINT_BEFORE, SPRINT_AFTER = 1.5, 1.0
SLOW_RUN_UP = 0.6  # share of the minimum speed that is enough when the ball is clearly seen in flight
LOST_BALL = 3.0  # a ball that disappears later than this after a sprint (seconds) was not kicked then
ROUGH_EXTRA = 1.5  # seconds added after a kick estimated from the sprint alone, often too early

SAME_VIEW = 0.5  # minimum correlation between two thumbnails of the same camera view
MIN_SAME_VIEW = 5  # a main camera is recognised from at least these candidates...
MIN_SAME_VIEW_SHARE = 0.4  # ...and this share of the candidates of the video

CANDIDATE_COLUMNS = ['candidate', 'source_video', 'kick', 'start', 'end', 'keep', 'note']
CLIP_COLUMNS = ['video_file', 'candidate', 'source_video', 'start', 'end']


@dataclass
class Shot:
    start: int  # first frame, at CLIP_FPS
    end: int  # last frame + 1
    grass: float


def fit_filter(width: int, height: int) -> str:
    """ffmpeg filter that resizes without changing the proportions, with black bars if needed."""
    return (f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
            f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2')


def read_frames(video: Path, width: int, height: int, start: float = 0.0, num_frames: Optional[int] = None,
                stretch: bool = False) -> np.ndarray:
    """BGR frames resampled at CLIP_FPS, with black bars where needed unless ``stretch``."""
    resize = f'scale={width}:{height}' if stretch else fit_filter(width, height)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{start:.3f}', '-i', str(video), '-an',
               '-vf', f'fps={CLIP_FPS},{resize}']
    if num_frames is not None:
        command += ['-frames:v', str(num_frames)]
    command += ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    raw = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def is_grass(pixels: np.ndarray) -> np.ndarray:
    """From bright green to the yellowish green of worn pitches and old footage."""
    hsv = cv2.cvtColor(np.ascontiguousarray(pixels).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(pixels.shape)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (hue >= 22) & (hue <= 90) & (saturation >= 50) & (value >= 40)


def split_into_shots(video: Path) -> List[Shot]:
    thumbs = read_frames(video, THUMB_WIDTH, THUMB_HEIGHT, stretch=True)[:, :-BANNER_ROWS]
    difference = np.abs(np.diff(thumbs.astype(np.int16), axis=0)).mean(axis=3)
    change, area = difference.mean(axis=(1, 2)), (difference > 8).mean(axis=(1, 2))
    cuts = []
    for i, value in enumerate(change):
        around = np.r_[change[max(0, i - 4):i], change[i + 1:i + 5]]
        if value > CUT_MIN_DIFF and value > CUT_MIN_RATIO * np.median(around) and area[i] > CUT_MIN_AREA:
            cuts.append(i + 1)
    edges = [0] + cuts + [len(thumbs)]
    grass = is_grass(thumbs).mean(axis=(1, 2))
    return [Shot(a, b, float(np.median(grass[a:b]))) for a, b in zip(edges, edges[1:])]


def split_long_shot(shot: Shot) -> List[Shot]:
    length, step = PART * CLIP_FPS, (PART - PART_OVERLAP) * CLIP_FPS
    starts = range(shot.start, max(shot.start + 1, shot.end - PART_OVERLAP * CLIP_FPS), step)
    return [Shot(start, min(shot.end, start + length), shot.grass) for start in starts]


def people_on_grass(model: YOLO, frames: np.ndarray, device: str) -> List[np.ndarray]:
    """Boxes of the people whose feet are on the grass, for every frame: leaves out crowd, benches and boards."""
    people = []
    for first in range(0, len(frames), BATCH_SIZE):
        batch = list(frames[first:first + BATCH_SIZE])
        for frame, result in zip(batch, model.predict(batch, imgsz=frames.shape[2], conf=0.25, classes=[0],
                                                      device=device, verbose=False)):
            kept = []
            for box in result.boxes.xyxy.cpu().numpy():
                x1, _, x2, y2 = box.astype(int)
                side = max(6, (x2 - x1) // 2)
                around = np.concatenate([frame[max(0, y2 - 4):y2 + 4, max(0, x1 - side):max(0, x1)].reshape(-1, 3),
                                         frame[max(0, y2 - 4):y2 + 4, x2:x2 + side].reshape(-1, 3)])
                if len(around) and is_grass(around).mean() > 0.6:
                    kept.append(box)
            people.append(np.array(kept).reshape(-1, 4))
    return people


def highest_speed(frames: np.ndarray, boxes: List[np.ndarray]) -> np.ndarray:
    """Speed of the fastest person at every detection step, in body heights per second.

    Positions are moved to the coordinates of the first frame, to remove the camera motion.
    """
    sampled = frames[::DETECTION_STEP]
    motion = estimate_camera_motion(sampled, np.full((len(sampled), 4), np.nan))
    to_first = np.eye(3)
    tracks = []  # each one: {step: (x, y, height)}
    for step, people in enumerate(boxes):
        if step:
            to_first = to_first @ np.linalg.inv(np.vstack([motion[step - 1], [0, 0, 1]]))
        zoom = np.sqrt(abs(np.linalg.det(to_first[:2, :2])))
        free = [t for t in tracks if step - max(t) <= 4]
        for x1, y1, x2, y2 in people:
            x, y, _ = to_first @ np.array([(x1 + x2) / 2, y2, 1.0])
            height = (y2 - y1) * zoom
            distance = [np.hypot(x - t[max(t)][0], y - t[max(t)][1]) for t in free]
            if distance and min(distance) < 0.6 * height:
                free.pop(int(np.argmin(distance)))[step] = (x, y, height)
            else:
                tracks.append({step: (x, y, height)})

    speed = np.zeros(len(boxes))
    rate = CLIP_FPS / DETECTION_STEP
    lag = max(1, round(2 * SMOOTHING * rate))
    for track in tracks:
        steps = np.array(sorted(track))
        if len(steps) < 2 * lag:
            continue
        values = np.array([track[s] for s in steps])
        full = np.arange(steps[0], steps[-1] + 1)
        kernel = np.ones(3) / 3
        x, y = (np.convolve(np.pad(np.interp(full, steps, values[:, k]), 1, mode='edge'), kernel, 'valid') for k in (0, 1))
        moved = np.hypot(x[lag:] - x[:-lag], y[lag:] - y[:-lag]) / np.median(values[:, 2]) * rate / lag
        middle = full[:-lag] + lag // 2
        speed[middle] = np.maximum(speed[middle], moved)
    return speed


def detect_ball_and_kicker(model: YOLO, classes, frames: np.ndarray, size: int, device: str) -> Tuple[list, list]:
    """Best ball and best kicker of every frame, in the layout of the project trackers."""
    found = {classes.ball: [], classes.kicker: []}
    for first in range(0, len(frames), BATCH_SIZE):
        batch = list(frames[first:first + BATCH_SIZE])
        for result in model.predict(batch, imgsz=size, conf=BALL_CONFIDENCE, device=device, verbose=False):
            data = result.boxes.data.cpu().numpy()
            for class_id, rows in found.items():
                boxes = data[data[:, 5] == class_id]
                best = [{'bbox': tuple(boxes[boxes[:, 4].argmax(), :4])}] if len(boxes) else []
                rows.append({'frame': len(rows), 'detections': best})
    return found[classes.ball], found[classes.kicker]


def find_ball_kicks(model: YOLO, classes, frames: np.ndarray, speed: np.ndarray,
                    args: argparse.Namespace) -> Tuple[List[dict], bool]:
    """Frames in which the ball leaves its spot while somebody sprints, and whether it was ever seen at rest."""
    last_start = max(1, len(frames) - (WINDOW - WINDOW_STEP) * CLIP_FPS)
    windows = [(a, min(len(frames), a + WINDOW * CLIP_FPS)) for a in range(0, last_start, WINDOW_STEP * CLIP_FPS)]
    kicks, at_rest = [], False
    for size in BALL_SIZES:
        balls, kickers = detect_ball_and_kicker(model, classes, frames, size, args.device)
        for a, b in windows:
            if any(a <= kick['frame'] < b for kick in kicks):
                continue
            part = [[{**d, 'frame': d['frame'] - a} for d in found[a:b]] for found in (balls, kickers)]
            departure = BallDepartureAnalyzer(frames[a:b], *part).find_departure()
            if departure is None:
                continue
            at_rest = True
            if not departure.flight_seen and departure.gap < BallDepartureAnalyzer.MAX_HIDDEN:
                continue  # the window ends with the ball still on its spot
            kick = a + departure.kick_frame
            first = max(0, kick - round(SPRINT_BEFORE * CLIP_FPS)) // DETECTION_STEP
            last = (kick + round(SPRINT_AFTER * CLIP_FPS)) // DETECTION_STEP
            fastest = speed[first:last + 1].max(initial=0)
            clear = departure.flight_seen and size == BALL_SIZES[0]  # false balls are rarer at the training resolution
            if fastest >= args.min_speed * (SLOW_RUN_UP if clear else 1):
                kicks.append({'frame': kick, 'speed': fastest, 'rough': False})
            elif not departure.flight_seen:
                # The penalty mark may be taken for the ball after the kick: go back to the sprint.
                first = max(0, kick - round(LOST_BALL * CLIP_FPS)) // DETECTION_STEP
                before = speed[first:kick // DETECTION_STEP]
                if before.max(initial=0) >= args.min_speed:
                    kicks.append({'frame': (first + int(before.argmax())) * DETECTION_STEP, 'speed': before.max(),
                                  'rough': True})
    separate = []
    for kick in sorted(kicks, key=lambda item: item['frame']):
        if not separate or kick['frame'] - separate[-1]['frame'] > SAME_KICK * CLIP_FPS:
            separate.append(kick)
    return separate, at_rest


def find_kick(speed: np.ndarray, min_speed: float) -> Optional[int]:
    """Step of the peak of the first sprint."""
    fast = np.where(speed >= min_speed)[0]
    if not len(fast):
        return None
    peak_window = speed[fast[0]:fast[0] + round(1.0 * CLIP_FPS / DETECTION_STEP)]
    return int(fast[0] + np.argmax(peak_window))


def clip_limits(shot: Shot, kick: float, before: float, after: float) -> Tuple[float, float]:
    """Start and end in seconds, one frame inside the shot to leave out the neighbouring ones."""
    return (max(shot.start / CLIP_FPS + 1 / CLIP_FPS, kick - before),
            min(shot.end / CLIP_FPS - 1 / CLIP_FPS, kick + after))


def make_strip(video: Path, row: dict, columns: int = 10, width: int = 256) -> np.ndarray:
    times = np.linspace(row['start'], row['end'] - 2 / CLIP_FPS, columns)
    height = round(width * CLIP_HEIGHT / CLIP_WIDTH)
    cells = []
    for time in times:
        cell = read_frames(video, width, height, start=time, num_frames=1)[0].copy()
        cv2.putText(cell, f'{time:.1f}s', (4, height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(cell)
    title = np.full((24, width * columns, 3), 40, np.uint8)
    cv2.putText(title, f"candidate {row['candidate']}   {row['start']:.1f}-{row['end']:.1f} s   kick about {row['kick']:.1f} s",
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([title, np.hstack(cells)])


def mark_replays(video: Path, rows: List[dict]) -> None:
    """Set ``keep`` to ``no`` for the candidates that do not share the main camera view, if there is one."""
    if len(rows) < MIN_SAME_VIEW:
        return
    views = []
    for row in rows:
        thumb = read_frames(video, THUMB_WIDTH, THUMB_HEIGHT, max(row['start'], row['kick'] - 1), 1,
                            stretch=True)[0][:-BANNER_ROWS]
        views.append(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).ravel().astype(float))
    similar = np.corrcoef(views) > SAME_VIEW
    main = np.zeros(len(rows), bool)
    for i in range(len(rows)):
        group = similar[i]
        while True:  # add the views similar to any view of the group
            larger = similar[group].any(axis=0)
            if (larger == group).all():
                break
            group = larger
        if group.sum() > main.sum():
            main = group
    if main.sum() < max(MIN_SAME_VIEW, MIN_SAME_VIEW_SHARE * len(rows)):
        return
    # Replays are slower: of the candidates too close in time, the one with the fastest sprint is kept.
    penalties = []
    for row, is_main in sorted(zip(rows, main), key=lambda item: -item[0]['speed']):
        if not is_main:
            row.update(keep='no', note='other camera view: replay?')
        elif any(abs(row['kick'] - kick) < REPLAY_DELAY for kick in penalties):
            row.update(keep='no', note='too close to another penalty: replay?')
        else:
            penalties.append(row['kick'])


def search_video(video: Path, people_model: YOLO, ball_model: YOLO, classes, args: argparse.Namespace) -> List[dict]:
    shots = [s for s in split_into_shots(video)
             if s.grass >= args.min_grass and s.end - s.start >= args.min_shot * CLIP_FPS]
    logger.info(f'{video.name}: {len(shots)} shots with enough grass')
    rows = []
    for shot in (part for whole in shots for part in split_long_shot(whole)):
        frames = read_frames(video, CLIP_WIDTH, CLIP_HEIGHT, shot.start / CLIP_FPS, shot.end - shot.start)
        sampled = people_on_grass(people_model, frames[::CLIP_FPS], args.device)
        count = np.median([len(people) for people in sampled])
        span = f'{shot.start / CLIP_FPS:.1f}-{shot.end / CLIP_FPS:.1f} s'
        if not 2 <= count <= args.max_people:
            logger.info(f'  {span}: skipped, {count:.0f} people on the grass')
            continue
        everyone = np.concatenate(sampled)
        size = np.median(everyone[:, 3] - everyone[:, 1]) / CLIP_HEIGHT
        if size > args.max_size:
            logger.info(f'  {span}: skipped, close-up (people are {size:.0%} of the image height)')
            continue
        speed = highest_speed(frames, people_on_grass(people_model, frames[::DETECTION_STEP], args.device))
        step = find_kick(speed, args.min_speed)
        if speed.max() < args.min_speed * SLOW_RUN_UP:
            logger.info(f'  {span}: skipped, nobody sprints (max {speed.max():.1f} heights/s)')
            continue
        kicks, at_rest = find_ball_kicks(ball_model, classes, frames, speed, args)
        if not kicks and (at_rest or step is None):
            logger.info(f'  {span}: skipped, the ball is not kicked')
            continue
        for found in kicks or [{'frame': step * DETECTION_STEP, 'speed': speed[step], 'rough': True}]:
            kick, rough = (shot.start + found['frame']) / CLIP_FPS, found['rough']
            if rows and abs(kick - rows[-1]['kick']) < SAME_KICK:
                continue  # already found in the previous part
            start, end = clip_limits(shot, kick, args.before, args.after + (ROUGH_EXTRA if rough else 0))
            logger.info(f'  {span}: possible penalty, kick at {kick:.1f} s{" (rough)" if rough else ""}, '
                        f'speed {found["speed"]:.1f}')
            rows.append({'source_video': str(video), 'kick': round(kick, 2), 'start': round(start, 2),
                         'end': round(end, 2), 'keep': 'yes', 'speed': float(found['speed']),
                         'note': 'ball not seen leaving: rough kick time' if rough else ''})
    mark_replays(video, rows)
    return rows


def relative_path(path: Path, root: Path) -> str:
    """Path from the project root, so that the tables work on every computer, or the full path if outside."""
    path = path.resolve()
    return str(path.relative_to(root)) if root in path.parents else str(path)


def read_table(path: Path, columns: List[str]) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=columns)


def find(args: argparse.Namespace) -> None:
    videos = []
    for path in args.videos:
        if not path.exists():
            raise SystemExit(f'{path} does not exist')
        videos += sorted(p for p in path.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES) if path.is_dir() else [path]
    previews = args.output_dir / 'previews'
    previews.mkdir(parents=True, exist_ok=True)
    searched_path = args.output_dir / 'searched_videos.txt'
    searched = set(searched_path.read_text().splitlines()) if searched_path.exists() else set()
    new = [video for video in videos if video.name not in searched]
    logger.info(f'{len(new)} videos to search, {len(videos) - len(new)} already done')
    if not new:
        return
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    people_model = YOLO(str(args.weights))
    yolo = args.settings.yolo
    if not Path(yolo.weights).exists():
        raise SystemExit(f'{yolo.weights} not found: it is needed to find the ball')
    ball_model = YOLO(str(yolo.weights))
    table_path = args.output_dir / 'candidates.csv'
    for video in new:
        rows = search_video(video, people_model, ball_model, yolo.classes, args)
        table = read_table(table_path, CANDIDATE_COLUMNS)
        first = int(table['candidate'].max()) + 1 if len(table) else 1
        for number, row in enumerate(rows, start=first):
            row['candidate'] = number
            row['source_video'] = relative_path(video, args.settings.paths.project_root)
        if rows:
            cv2.imwrite(str(previews / f'{video.stem.replace(" ", "_")}.jpg'),
                        np.vstack([make_strip(video, row) for row in rows]), [cv2.IMWRITE_JPEG_QUALITY, 88])
            new_rows = pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)
            (pd.concat([table, new_rows]) if len(table) else new_rows).to_csv(table_path, index=False)
        with searched_path.open('a') as file:
            file.write(f'{video.name}\n')
        kept = sum(row['keep'] == 'yes' for row in rows)
        logger.info(f'{video.name}: {kept} penalties, {len(rows) - kept} probable replays')


def cut_clip(video: Path, start: float, end: float, output: Path) -> None:
    scale = f'fps={CLIP_FPS},{fit_filter(CLIP_WIDTH, CLIP_HEIGHT)},setsar=1'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-ss', f'{start:.3f}', '-i', str(video), '-t', f'{end - start:.3f}',
                    '-map', '0:v:0', '-an', '-sn', '-dn', '-map_metadata', '-1', '-map_chapters', '-1', '-vf', scale,
                    '-c:v', 'libx264', '-profile:v', 'high', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p',
                    '-tag:v', 'avc1', '-movflags', '+faststart', str(output)], check=True)


def check_clip(path: Path) -> None:
    """Stop if the clip does not have the expected format."""
    streams = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                              'stream=codec_name,codec_tag_string,profile,width,height,pix_fmt,r_frame_rate',
                              '-of', 'default=nw=1', str(path)], capture_output=True, text=True, check=True).stdout.split()
    expected = {'codec_name=h264', 'codec_tag_string=avc1', 'profile=High', f'width={CLIP_WIDTH}',
                f'height={CLIP_HEIGHT}', 'pix_fmt=yuv420p', f'r_frame_rate={CLIP_FPS}/1'}
    if len(streams) != len(expected) or set(streams) != expected:
        raise RuntimeError(f'{path} has an unexpected format: {streams}')


def cut(args: argparse.Namespace) -> None:
    table = read_table(args.output_dir / 'candidates.csv', CANDIDATE_COLUMNS)
    written = read_table(args.output_dir / 'clips.csv', CLIP_COLUMNS)
    keep = table['keep'].astype(str).str.strip().str.lower()
    if not keep.isin(['yes', 'no']).all():
        raise SystemExit('The "keep" column must contain only "yes" or "no"')
    rows = table[(keep == 'yes') & ~table['candidate'].isin(written['candidate'])]
    if (rows['end'] <= rows['start']).any():
        raise SystemExit('"end" must be greater than "start"')
    if rows.empty:
        logger.info('No new clips to write')
        return
    clips = args.output_dir / 'clips'
    clips.mkdir(parents=True, exist_ok=True)
    names = [p.stem for folder in (args.clips_dir, clips) for p in folder.glob('penalty_*.mp4')]
    names += [Path(name).stem for name in written['video_file']]
    used = {int(m[1]) for name in names if (m := re.fullmatch(r'penalty_(\d+)', name))}
    if not used and args.first_id is None:
        raise SystemExit(f'No clips in {args.clips_dir}: give the first number with --first_id')
    first = args.first_id if args.first_id is not None else max(used) + 1
    if used & set(range(first, first + len(rows))):
        raise SystemExit(f'Some numbers from {first} on are already used')
    for number, row in enumerate(rows.itertuples(), start=first):
        output = clips / f'penalty_{number:03d}.mp4'
        cut_clip(args.settings.paths.project_root / row.source_video, row.start, row.end, output)
        check_clip(output)
        clip = pd.DataFrame([[output.name, row.candidate, row.source_video, row.start, row.end]], columns=CLIP_COLUMNS)
        written = pd.concat([written, clip]) if len(written) else clip
        written.to_csv(args.output_dir / 'clips.csv', index=False)
        logger.info(f'{output.name}: {Path(row.source_video).name} {row.start:.1f}-{row.end:.1f} s')
    logger.info(f'{len(rows)} new clips in {clips}')


def run(args: argparse.Namespace) -> None:
    find(args)
    cut(args)


def default_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    add_config_option(common)
    common.add_argument('--output_dir', type=Path, help='default: paths.new_clips_dir in the config')

    finding = argparse.ArgumentParser(add_help=False)
    finding.add_argument('videos', type=Path, nargs='*',
                         help='videos or folders of videos (default: paths.long_videos_dir in the config)')
    finding.add_argument('--weights', type=Path, help='generic YOLO weights for the people, downloaded if missing '
                                                      '(default: yolo.people_weights in the config)')
    finding.add_argument('--device', default=default_device())
    finding.add_argument('--before', type=float, default=2.5, help='seconds kept before the kick')
    finding.add_argument('--after', type=float, default=2.0, help='seconds kept after the kick')
    finding.add_argument('--min_grass', type=float, default=0.33, help='minimum share of the image covered by grass')
    finding.add_argument('--min_shot', type=float, default=3.0, help='minimum length of a shot, in seconds')
    finding.add_argument('--max_people', type=int, default=9, help='maximum number of people on the grass')
    finding.add_argument('--max_size', type=float, default=0.2,
                         help='maximum height of the people, as a share of the image height')
    finding.add_argument('--min_speed', type=float, default=1.0,
                         help='minimum speed of a sprint, in body heights per second')

    cutting = argparse.ArgumentParser(add_help=False)
    cutting.add_argument('--clips_dir', type=Path,
                         help='read only, for the numbering (default: paths.videos_dir in the config)')
    cutting.add_argument('--first_id', type=int, help='number of the first clip (default: after the last one)')

    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('run', parents=[common, finding, cutting], help='find and cut').set_defaults(action=run)
    commands.add_parser('find', parents=[common, finding], help='list the possible penalties').set_defaults(action=find)
    commands.add_parser('cut', parents=[common, cutting], help='write the clips of the candidates').set_defaults(action=cut)
    args = parser.parse_args()
    for tool in ('ffmpeg', 'ffprobe'):
        if shutil.which(tool) is None:
            raise SystemExit(f'{tool} is not installed')
    args.settings = Config.from_yaml(args.config)
    paths = args.settings.paths
    args.output_dir = args.output_dir or paths.new_clips_dir
    if args.action in (run, find):
        args.videos = args.videos or [paths.long_videos_dir]
        args.weights = args.weights or Path(args.settings.yolo.people_weights)
    if args.action in (run, cut):
        args.clips_dir = args.clips_dir or paths.videos_dir
    args.action(args)


if __name__ == '__main__':
    main()
