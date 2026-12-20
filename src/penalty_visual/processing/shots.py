"""Read videos at the frame rate of the dataset and split them at the camera cuts."""
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

# Most common format among the dataset clips.
CLIP_WIDTH, CLIP_HEIGHT, CLIP_FPS = 1280, 720, 25

THUMB_WIDTH, THUMB_HEIGHT = 64, 36
BANNER_ROWS = 6  # bottom rows of the thumbnail, where advertising banners appear
CUT_MIN_DIFF = 12.0  # mean grey-level change between two frames
CUT_MIN_RATIO = 3.0  # same change, compared with the neighbouring frames
CUT_MIN_AREA = 0.25  # share of the image that changes: LED boards switching colour stay below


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


def format_problem(path: Path) -> Optional[str]:
    """What differs from the format of the clips, or None."""
    probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                            'stream=codec_name,codec_tag_string,profile,width,height,pix_fmt,r_frame_rate',
                            '-of', 'default=nw=1', str(path)], capture_output=True, text=True)
    if probe.returncode:
        return 'unreadable'
    streams = probe.stdout.split()
    expected = ['codec_name=h264', 'profile=High', 'codec_tag_string=avc1', f'width={CLIP_WIDTH}',
                f'height={CLIP_HEIGHT}', 'pix_fmt=yuv420p', f'r_frame_rate={CLIP_FPS}/1']
    different = [item for item in streams if item not in expected]
    if different:
        return 'different format: ' + ', '.join(different)
    return None if len(streams) == len(expected) else 'missing or extra streams'
