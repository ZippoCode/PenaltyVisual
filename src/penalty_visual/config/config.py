import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any
import yaml
import torch

from penalty_visual.config.data_config import DataConfig
from penalty_visual.config.embedding_config import EmbeddingConfig
from penalty_visual.config.loss_config import LossConfig
from penalty_visual.config.model_config import ModelConfig
from penalty_visual.config.path_config import PathConfig
from penalty_visual.config.tracking_config import TrackingConfig
from penalty_visual.config.training_config import TrainingConfig
from penalty_visual.config.yolo_config import ClassConfig, YOLOConfig

# The only path written in the code: where the config file is, whatever the current folder.
DEFAULT_CONFIG_FILE = Path(__file__).resolve().parents[3] / 'configs' / 'config.yaml'


def add_config_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--config', default=str(DEFAULT_CONFIG_FILE), help='Config file (default: configs/config.yaml)')


@dataclass
class Config:
    paths: Optional[PathConfig] = None  # only set by from_yaml
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)

    experiment_name: str = "penalty_visual"
    seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    save_best_only: bool = True
    save_every_n_epochs: Optional[int] = 10
    resume_from_checkpoint: Optional[Path] = None
    debug: bool = False

    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        config_file = Path(config_path)

        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}. Copy configs/config.example and edit it")

        with open(config_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        config = cls()

        if 'paths' in data:
            config.paths = PathConfig.from_dict(data['paths'], config_file)

        if 'yolo' in data:
            yolo_data = data['yolo'].copy()
            if 'classes' in yolo_data:
                yolo_data['classes'] = ClassConfig(**yolo_data['classes'])
            if config.paths:
                for name in ('weights', 'people_weights', 'gap_filler_weights'):
                    if yolo_data.get(name):
                        yolo_data[name] = str(config.paths.project_root / Path(yolo_data[name]).expanduser())
            config.yolo = YOLOConfig(**yolo_data)

        if 'tracking' in data:
            config.tracking = TrackingConfig(**data['tracking'])

        if 'embedding' in data:
            config.embedding = EmbeddingConfig(**data['embedding'])

        if 'model' in data:
            config.model = ModelConfig(**data['model'])

        if 'data' in data:
            config.data = DataConfig(**data['data'])

        if 'training' in data:
            config.training = TrainingConfig(**data['training'])

        if 'loss' in data:
            config.loss = LossConfig(**data['loss'])

        for k, v in data.items():
            if k not in ['paths', 'yolo', 'tracking', 'embedding', 'model', 'data', 'training', 'loss']:
                setattr(config, k, v)

        return config

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    def save_yaml(self, config_path: str):
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
