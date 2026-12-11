from dataclasses import dataclass
from typing import Literal


@dataclass
class DataConfig:
    label_field: Literal["side", "direction", "outcome"] = "side"
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    n_folds: int = 10
