import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import json
import typing as tp

from src.config.config import Config
from src.model.regression_dl import MultiModalRegressionModel

class Trainer:
    def __init__(
        self, 
        model: MultiModalRegressionModel, 
        train_loader: DataLoader, 
        val_loader: DataLoader,
        test_loader: DataLoader, 
        cfg: Config
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.current_epoch = 0
        
        # Setup device
        if cfg.train.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.train.device
        self.model.to(self.device)
        
        # Optimizer and Loss
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.train.learning_rate)
        self.criterion = nn.MSELoss()
        
        # Experiment tracking
        self.save_dir = cfg.experiment.save_dir
        self.history: tp.Dict[str, tp.Any] = {
            "train_loss": [],
            "val_loss": [],
            "best_val_loss": float('inf'),
            "test_loss": -1.0
        }

    def _run_epoch(self, loader: DataLoader, is_train: bool) -> float:
        """Helper function to run a single epoch of training or evaluation."""
        self.model.train(is_train)
        total_loss = 0.0
        
        desc = "Train" if is_train else "Eval"
        pbar = tqdm(loader, desc=f"Epoch {self.current_epoch+1}/{self.cfg.train.num_epochs} [{desc}]")
        
        with torch.set_grad_enabled(is_train):
            for ts_batch, tab_batch, y_batch in pbar:
                ts_batch = ts_batch.to(self.device)
                tab_batch = tab_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                outputs = self.model(ts_batch, tab_batch)
                loss = self.criterion(outputs, y_batch.squeeze(-1))

                if is_train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        return total_loss / len(loader)

    def train(self) -> None:
        print(f"Starting training on device: {self.device}")
        if self.save_dir:
            print(f"Experiment results will be saved in: {self.save_dir}")

        for epoch in range(self.cfg.train.num_epochs):
            self.current_epoch = epoch
            
            train_loss = self._run_epoch(self.train_loader, is_train=True)
            val_loss = self._run_epoch(self.val_loader, is_train=False)
            
            print(f"Epoch {epoch+1}/{self.cfg.train.num_epochs} -> Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            
            if val_loss < self.history["best_val_loss"]:
                print(f"New best validation loss: {val_loss:.4f}. Saving model...")
                self.history["best_val_loss"] = val_loss
                self.save_checkpoint("best_model.pth")
        
        self.save_checkpoint("last_model.pth")
        
        # Run final test evaluation
        print("\nTraining finished. Running final evaluation on the test set...")
        self.test()
        
        self.save_history()
        print("Training and evaluation complete.")

    def test(self) -> None:
        """Runs evaluation on the test set with the best loaded model."""
        # Load the best model for final testing
        best_model_path = os.path.join(self.save_dir, "best_model.pth")
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
            print("Loaded best model for final test evaluation.")
        else:
            print("Warning: best_model.pth not found. Testing with the last model.")

        test_loss = self._run_epoch(self.test_loader, is_train=False)
        self.history["test_loss"] = test_loss
        print(f"Final Test Loss (MSE): {test_loss:.4f}")

    def save_checkpoint(self, filename: str) -> None:
        if self.save_dir:
            path = os.path.join(self.save_dir, filename)
            torch.save(self.model.state_dict(), path)
            print(f"Model saved to {path}")

    def save_history(self) -> None:
        if self.save_dir:
            path = os.path.join(self.save_dir, "training_history.json")
            with open(path, 'w') as f:
                json.dump(self.history, f, indent=4)
            print(f"Training history saved to {path}")
