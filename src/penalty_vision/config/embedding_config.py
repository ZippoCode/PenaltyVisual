from dataclasses import dataclass
from typing import Optional, Literal


@dataclass
class EmbeddingConfig:
    extractor_type: Literal["mean", "total"] = "mean"
    num_frames: int = 16
    batch_size: int = 8
    stride: Optional[int] = 8
    running_clips: int = 1
    kicking_clips: int = 1
    # Temporal segmentation around the detected kick (contact) frame.
    runup_frames: int = 32
    kick_frames_before: int = 16
    kick_frames_after: int = 0
    # Square crop that follows the kicker (see KickerCropper).
    kicker_crop: bool = True
    crop_scale: float = 1.5
    crop_size: int = 224
    # Save the frames exactly as the backbone sees them, for visual inspection.
    save_model_inputs: bool = False
