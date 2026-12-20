"""Find clips that show the same footage, even if they are cut or encoded differently.

Two penalties of the same match share pitch, crowd and camera, so similar images are not
enough: the clips are compared on what moves from one frame to the next. Both comparisons
look for the best alignment in time. The same penalty filmed by another camera is not found.
"""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, NamedTuple

import cv2
import numpy as np

FPS = 12.5
WIDTH, HEIGHT = 96, 54
# Left out: black bars of 4:3 videos at the sides, score at the top, advertising banners at the bottom.
SIDES, TOP, BOTTOM = 14, 5, 9
MIN_OVERLAP = 10  # frames
MIN_LOOK = 0.8  # correlation of the two most similar frames, to skip the clips that look different
# 17 known duplicates score at least 0.53, all the other pairs of 742 clips at most 0.47.
MIN_MOTION = 0.5


class Duplicate(NamedTuple):
    first: int
    second: int
    score: float
    shift: float  # seconds: the second clip at time t shows the first clip at time t - shift


def _read(path: Path) -> np.ndarray:
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-an',
                          '-vf', f'fps={FPS},scale={WIDTH}:{HEIGHT}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                         stdout=subprocess.PIPE).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)
    return frames[:, TOP:-BOTTOM, SIDES:-SIDES].astype(np.float32)


def _normalise(frames: np.ndarray) -> np.ndarray:
    flat = frames.reshape(len(frames), -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)


def _best_alignment(similarity: np.ndarray) -> tuple:
    """Highest mean along a diagonal, and the diagonal."""
    rows, columns = similarity.shape
    overlap = min(MIN_OVERLAP, rows, columns)
    return max((float(np.diagonal(similarity, k).mean()), k) for k in range(overlap - rows, columns - overlap + 1))


def find_duplicates(paths: List[Path], workers: int = 4) -> List[Duplicate]:
    with ThreadPoolExecutor(workers) as pool:
        clips = list(pool.map(_read, paths))
    keep = [i for i, frames in enumerate(clips) if len(frames) > 1]
    if len(keep) < 2:
        return []
    looks = [_normalise(clips[i]) for i in keep]
    motions = [_normalise(np.abs(np.diff(clips[i], axis=0))) for i in keep]
    edges = np.r_[0, np.cumsum([len(look) for look in looks])]
    every_look = np.concatenate(looks)
    found = []
    for i in range(len(keep) - 1):
        best_frame = (looks[i] @ every_look[edges[i + 1]:].T).max(axis=0)
        likely = np.maximum.reduceat(best_frame, edges[i + 1:-1] - edges[i + 1]) > MIN_LOOK
        for j in np.where(likely)[0] + i + 1:
            score, diagonal = _best_alignment(motions[i] @ motions[j].T)
            if score >= MIN_MOTION:
                found.append(Duplicate(keep[i], keep[j], score, diagonal / FPS))
    return sorted(found, key=lambda pair: -pair.score)


def draw_pair(first: Path, second: Path, shift: float, columns: int = 6, width: int = 320) -> np.ndarray:
    """The two clips one above the other, aligned in time."""
    videos = [cv2.VideoCapture(str(path)) for path in (first, second)]
    lengths = [video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS) for video in videos]
    start, end = max(0.0, -shift), min(lengths[0], lengths[1] - shift)
    rows = []
    for video, offset, path in zip(videos, (0.0, shift), (first, second)):
        tiles = []
        for time in np.linspace(start, max(start, end - 0.1), columns):
            video.set(cv2.CAP_PROP_POS_MSEC, (time + offset) * 1000)
            ok, frame = video.read()
            height = round(width * 9 / 16)
            tiles.append(cv2.resize(frame, (width, height)) if ok else np.zeros((height, width, 3), np.uint8))
        cv2.putText(tiles[0], path.stem, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        rows.append(np.hstack(tiles))
        video.release()
    return np.vstack(rows)
