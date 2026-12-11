from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Literal, Dict, Any
import yaml
import torch


@dataclass
class TrackingConfig:
    tracker_config: str = "bytetrack.yaml"
    persist: bool = True
    track_high_thresh: float = 0.6
    track_low_thresh: float = 0.2
    new_track_thresh: float = 0.7
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True
