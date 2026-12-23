from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.training.config import TrainingConfig
from src.training.checkpoint import save_checkpoint


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        config: TrainingConfig,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.config = config

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        total_steps = max(
            1,
            config.epochs * len(train_loader),
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=config.learning_rate * 0.1,
        )

        self.criterion = nn.CrossEntropyLoss()

        self.global_step = 0
        self.best_validation_loss = float("inf")

        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        print(f"Training device: {self.device}")

        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    def calculate_loss(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.model(inputs)

        loss = self.criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        return loss

    def train_epoch(self, epoch: int) -> float:
        self.model.train()

        total_loss = 0.0
        batches = len(self.train_loader)

        for batch_index, (inputs, targets) in enumerate(
            self.train_loader,
            start=1,
        ):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            loss = self.calculate_loss(inputs, targets)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip,
            )

            self.optimizer.step()
            self.scheduler.step()

            self.global_step += 1
            total_loss += loss.item()

            if (
                self.global_step % self.config.log_interval == 0
                or batch_index == batches
            ):
                learning_rate = self.optimizer.param_groups[0]["lr"]

                print(
                    f"Epoch {epoch + 1} "
                    f"[{batch_index}/{batches}] "
                    f"Step {self.global_step} "
                    f"Loss {loss.item():.4f} "
                    f"LR {learning_rate:.6g}"
                )

        return total_loss / batches

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()

        total_loss = 0.0
        batches = 0

        for inputs, targets in self.validation_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            loss = self.calculate_loss(inputs, targets)

            total_loss += loss.item()
            batches += 1

        if batches == 0:
            raise ValueError("Validation loader contains no batches.")

        return total_loss / batches

    def save(self, filename: str, epoch: int) -> None:
        save_checkpoint(
            path=self.checkpoint_dir / filename,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=epoch,
            global_step=self.global_step,
            best_validation_loss=self.best_validation_loss,
        )

    def fit(self) -> None:
        print("\nStarting Nyx training...")
        print(f"Epochs: {self.config.epochs}")
        print(f"Training batches per epoch: {len(self.train_loader)}")
        print(f"Validation batches: {len(self.validation_loader)}")

        if len(self.train_loader) == 0:
            raise ValueError("Training loader contains no batches.")

        for epoch in range(self.config.epochs):
            print(f"\n{'=' * 50}")
            print(f"Epoch {epoch + 1}/{self.config.epochs}")
            print(f"{'=' * 50}")

            training_loss = self.train_epoch(epoch)

            print(f"\nTraining loss: {training_loss:.4f}")

            if (epoch + 1) % self.config.validation_interval == 0:
                validation_loss = self.validate()

                print(f"Validation loss: {validation_loss:.4f}")

                if validation_loss < self.best_validation_loss:
                    self.best_validation_loss = validation_loss
                    self.save("best.pt", epoch + 1)
                    print("New best checkpoint saved.")

            self.save("latest.pt", epoch + 1)

        print("\nTraining complete.")
        print(f"Best validation loss: {self.best_validation_loss:.4f}")
