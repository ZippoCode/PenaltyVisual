from dataclasses import dataclass
from typing import Optional


@dataclass
class LossConfig:
    use_class_weights: bool = True
    focal_loss: bool = False
    focal_gamma: float = 2.0
    focal_alpha: Optional[float] = None
    label_smoothing: float = 0.1
