from dataclasses import dataclass


@dataclass
class ModelConfig:
    input_size: int = 768
    num_classes: int = 3
    hidden_size: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    metadata_size: int = 16
