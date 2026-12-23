from dataclasses import dataclass


@dataclass
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 5

    learning_rate: float = 3e-4
    weight_decay: float = 0.01

    gradient_clip: float = 1.0
    validation_interval: int = 1
    log_interval: int = 100

    num_workers: int = 0
    seed: int = 42

    checkpoint_dir: str = "checkpoints"
