
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 10

    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    min_learning_rate: float = 1e-5

    scheduler_factor: float = 0.5
    scheduler_patience: int = 2

    gradient_clip: float = 1.0
    validation_interval: int = 1
    log_interval: int = 100

    num_workers: int = 0
    seed: int = 42

    checkpoint_dir: str = "checkpoints/bpe_v3"

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if self.epochs < 1:
            raise ValueError("epochs must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if not 0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError(
                "min_learning_rate must be positive and no greater "
                "than learning_rate."
            )

        if not 0 < self.scheduler_factor < 1:
            raise ValueError("scheduler_factor must be between 0 and 1.")

        if self.scheduler_patience < 0:
            raise ValueError("scheduler_patience cannot be negative.")

        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive.")

        if self.validation_interval < 1:
            raise ValueError("validation_interval must be positive.")

        if self.log_interval < 1:
            raise ValueError("log_interval must be positive.")
