from dataclasses import dataclass, field


@dataclass
class ClassConfig:
    ball: int = 0
    kicker: int = 1


@dataclass
class YOLOConfig:
    weights: str = "yolo11n.pt"
    fallback_weights: str = "yolo11n.pt"
    # Generic person detectors: people on the pitch in long videos, and the kicker where ``weights`` loses them.
    people_weights: str = ""
    gap_filler_weights: str = ""
    imgsz: int = 640
    confidence: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    classes: ClassConfig = field(default_factory=ClassConfig)
