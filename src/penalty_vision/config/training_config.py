from dataclasses import dataclass
from typing import Optional, Literal



@dataclass
class TrainingConfig:
    num_epochs: int = 100
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    optimizer: Literal["adam", "sgd", "adamw"] = "adam"
    scheduler: Optional[Literal["step", "cosine", "reduce"]] = "reduce"
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    early_stopping_patience: int = 15
    gradient_clip_val: Optional[float] = 1.0
    mixed_precision: bool = False
