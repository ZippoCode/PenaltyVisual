from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

@dataclass
class PathConfig:
    project_root: Path = field(default_factory=lambda: Path("/path/to/PenaltyVisual"))
    data_dir: Optional[Path] = None
    embeddings_dir: Optional[Path] = None
    model_inputs_dir: Optional[Path] = None
    frames_dir: Optional[Path] = None
    videos_dir: Optional[Path] = None
    checkpoints_dir: Optional[Path] = None
    logs_dir: Optional[Path] = None
    output_dir: Optional[Path] = None
    configs_dir: Optional[Path] = None

    def __post_init__(self):
        if self.data_dir is None:
            self.data_dir = self.project_root / "data"
        if self.embeddings_dir is None:
            self.embeddings_dir = self.data_dir / "embeddings_mean"
        if self.model_inputs_dir is None:
            self.model_inputs_dir = self.data_dir / "model_inputs"
        if self.frames_dir is None:
            self.frames_dir = self.data_dir / "penalty_frames"
        if self.videos_dir is None:
            self.videos_dir = self.data_dir / "penalty_clips"
        if self.checkpoints_dir is None:
            self.checkpoints_dir = self.project_root / "checkpoints"
        if self.logs_dir is None:
            self.logs_dir = self.project_root / "logs"
        if self.output_dir is None:
            self.output_dir = self.project_root / "output"
        if self.configs_dir is None:
            self.configs_dir = self.project_root / "configs"
