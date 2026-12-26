"""Find clips that show the same footage, even if they are cut, cropped or encoded differently.

Two penalties of the same match share pitch, crowd and camera, so similar images are not enough.
The framing of the second clip is first aligned to the one of the first clip, then two things are
compared for the whole time they share: what moves from one frame to the next, and the background,
which stays aligned only if the camera moves in the same way. The same penalty filmed by another
camera is not found.
"""
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import List, NamedTuple, Tuple

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

FPS = 12.5
WIDTH, HEIGHT = 160, 90
# Left out: black bars of 4:3 videos at the sides, score at the top, advertising banners at the bottom.
SIDES, TOP, BOTTOM = 23, 9, 15
INSIDE = np.zeros((HEIGHT, WIDTH), np.uint8)
INSIDE[TOP:-BOTTOM, SIDES:-SIDES] = 1
MIN_OVERLAP = 12  # frames
LOOK_SIZE = (19, 11)
MIN_LOOK = 0.80  # correlation of the two most similar frames, blurred, to skip the clips that look different
STARTS = 4  # alignments in time tried for every pair
PROMISING = 0.3  # motion score from which the neighbouring alignments in time are tried too
MIN_ALIGNMENT = 0.5
MAX_ZOOM, MAX_MOVE = 1.35, 45  # between the two framings, in pixels of the small frames
# Mean of the two comparisons: known duplicates score at least 0.79, different penalties at most 0.73.
MIN_SCORE = 0.76


class Duplicate(NamedTuple):
    first: int
    second: int
    score: float
    shift: float  # seconds: the second clip at time t shows the first clip at time t - shift


def _read(path: Path) -> np.ndarray:
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-i', str(path), '-an',
                          '-vf', f'fps={FPS},scale={WIDTH}:{HEIGHT}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                         stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)


def _normalise(frames: np.ndarray) -> np.ndarray:
    flat = frames.reshape(len(frames), -1).astype(np.float32)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)


def _blur(frames: np.ndarray, sigma: float) -> np.ndarray:
    return np.stack([cv2.GaussianBlur(frame.astype(np.float32), (0, 0), sigma) for frame in frames])


def _look(frames: np.ndarray) -> np.ndarray:
    small = [cv2.resize(frame, LOOK_SIZE, interpolation=cv2.INTER_AREA)
             for frame in _blur(frames[::2, TOP:-BOTTOM, SIDES:-SIDES], 6)]
    return _normalise(np.stack(small))


def _alignments(similarity: np.ndarray) -> List[Tuple[float, int]]:
    """Mean along every diagonal, highest first, and the diagonal."""
    rows, columns = similarity.shape
    overlap = min(MIN_OVERLAP, rows, columns)
    return sorted(((float(np.diagonal(similarity, k).mean()), k)
                   for k in range(overlap - rows, columns - overlap + 1)), reverse=True)


def _first_guess(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Move that brings the middle of the first frame over the second one: the refinement fails if it starts far away."""
    top, left = 28, 45
    middle = first[top:HEIGHT - top - 6, left:WIDTH - left]
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(second, middle, cv2.TM_CCOEFF_NORMED))
    return np.array([[1, 0, x - left], [0, 1, y - top]], np.float32)


def _align_framing(first: np.ndarray, second: np.ndarray, diagonal: int, similarity: np.ndarray):
    """The second clip with the framing of the first one, and the pixels that both show."""
    start = max(0, -diagonal)
    # The most similar frames: any other one can be covered by a graphic.
    anchor = start + int(np.diagonal(similarity, diagonal).argmax())
    frames = first[anchor], second[anchor + diagonal]
    try:
        quality, warp = cv2.findTransformECC(*frames, _first_guess(*frames), cv2.MOTION_AFFINE, (3, 40, 1e-4), INSIDE, 3)
    except cv2.error:  # it does not converge
        return None
    zoom = np.linalg.svd(warp[:, :2], compute_uv=False)
    if quality < MIN_ALIGNMENT or zoom.max() > MAX_ZOOM or zoom.min() < 1 / MAX_ZOOM or abs(warp[:, 2]).max() > MAX_MOVE:
        return None
    moved = np.stack([cv2.warpAffine(frame, warp, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                      for frame in second])
    shared = cv2.warpAffine(INSIDE, warp, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) & INSIDE
    return moved, shared > 0


def _motion(frames: np.ndarray, shared: np.ndarray) -> np.ndarray:
    return _normalise(np.abs(np.diff(_blur(frames, 1), axis=0))[:, shared])


def _background(first: np.ndarray, second: np.ndarray, shared: np.ndarray, diagonal: int) -> float:
    start = max(0, -diagonal)
    length = min(len(first) - start, len(second) - start - diagonal)
    details = [_normalise((_blur(part, 0.8) - _blur(part, 4))[:, shared])
               for part in (first[start:start + length], second[start + diagonal:start + diagonal + length])]
    return float(np.median((details[0] * details[1]).sum(axis=1)))


def _use_one_thread() -> None:
    """The pairs already run in parallel: more threads in each process only slow the others down."""
    cv2.setNumThreads(1)
    threadpool_limits(1)


def _compare(clips: Tuple[np.ndarray, np.ndarray]) -> Tuple[float, int]:
    """Score of a pair of clips, and the shift in frames."""
    first, second = clips
    looks = [_normalise(clip[:, TOP:-BOTTOM, SIDES:-SIDES]) for clip in clips]
    similarity = looks[0] @ looks[1].T
    starts = []
    for _, diagonal in _alignments(similarity):
        if all(abs(diagonal - other) > 2 for other in starts):
            starts.append(diagonal)
        if len(starts) == STARTS:
            break
    tried = {}

    def evaluate(diagonal: int) -> Tuple[float, int, tuple]:
        """Framing aligned at this shift: the best score of the motion, its shift and the framing."""
        if diagonal not in tried:
            aligned = _align_framing(first, second, diagonal, similarity)
            if aligned is None:
                tried[diagonal] = -1.0, diagonal, None
            else:
                moved, shared = aligned
                tried[diagonal] = *_alignments(_motion(first, shared) @ _motion(moved, shared).T)[0], aligned
        return tried[diagonal]

    for diagonal in starts:
        for _ in range(3):  # a better framing can give a better alignment in time, and the other way round
            diagonal = evaluate(diagonal)[1]
    best = max(tried.values(), key=lambda result: result[0])
    # A framing aligned one frame off lowers the score a lot: follow the best shift and its neighbours.
    while best[0] >= PROMISING:
        lowest, highest = min(MIN_OVERLAP, len(first)) - len(first), len(second) - min(MIN_OVERLAP, len(second))
        near = [evaluate(k) for k in range(best[1] - 1, best[1] + 2) if lowest <= k <= highest]
        better = max(near, key=lambda result: result[0])
        if better[0] <= best[0]:
            break
        best = better
    motion, diagonal, aligned = best
    if aligned is None:
        return -1.0, 0
    return (motion + _background(first, *aligned, diagonal)) / 2, diagonal


def find_duplicates(paths: List[Path], first_new: int = 0, workers: int = 6) -> List[Duplicate]:
    """Pairs of clips with the same footage. The clips before ``first_new`` are not compared with each other."""
    with ThreadPoolExecutor(workers) as pool:
        clips = list(pool.map(_read, paths))
    keep = [i for i, frames in enumerate(clips) if len(frames) > MIN_OVERLAP]
    if len(keep) < 2:
        return []
    looks = [_look(clips[i]) for i in keep]
    starts = np.r_[0, np.cumsum([len(look) for look in looks])[:-1]]
    every_look = np.concatenate(looks)
    pairs = []
    for j, look in enumerate(looks):
        if j and keep[j] >= first_new:
            likely = np.maximum.reduceat((look @ every_look.T).max(axis=0), starts)[:j] > MIN_LOOK
            pairs += [(keep[i], keep[j]) for i in np.where(likely)[0]]
    if not pairs:
        return []
    with ProcessPoolExecutor(workers, initializer=_use_one_thread) as pool:
        results = pool.map(_compare, ((clips[i], clips[j]) for i, j in pairs), chunksize=8)
        found = [Duplicate(i, j, score, diagonal / FPS) for (i, j), (score, diagonal) in zip(pairs, results)
                 if score >= MIN_SCORE]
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
