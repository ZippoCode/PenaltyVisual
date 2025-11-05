from dataclasses import dataclass
from typing import Optional, Literal


@dataclass
class EmbeddingConfig:
    extractor_type: Literal["mean", "total"] = "mean"
    num_frames: int = 16
    batch_size: int = 8
    stride: Optional[int] = 8
    running_clips: int = 2
    kicking_clips: int = 1
