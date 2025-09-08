import torch
from torch.utils.data import DataLoader, random_split
import argparse
import typing as tp

from src.utils import load_experiment
from src.data.preprocessing import preprocess_data
from src.data.dataset import RegressionDataset

def main(exp_path: str) -> None:
    # 1. Load experiment
    try:
        cfg, model, device = load_experiment(exp_path)
    except FileNotFoundError as e:
        print(e)
        return

    # 2. Load and prepare the *same* dataset used for training
    # Note: It's crucial to use the unseen test split that was created during training.
    # For simplicity here, we re-create it. In a robust pipeline, you'd save the splits or indices.
    if not cfg.data.path_dataset:
        print("Error: `data.path_dataset` not found in the loaded config.")
        return
        
    X_ts, X_tab, y = preprocess_data(cfg.data.path_dataset)
    
    full_dataset = RegressionDataset(X_ts, X_tab, y, seq_len=cfg.model.timeseries_seq_len)
    
    # Recreate the same train/val/test split
    # Ensure the generator seed is the same as the one used in training for reproducibility
    generator = torch.Generator().manual_seed(cfg.experiment.seed)
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    _, _, test_dataset = random_split(full_dataset, [train_size, val_size, test_size], generator=generator)

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False
    )
    print(f"Test dataset loaded with {len(test_dataset)} samples.")

    # 3. Evaluate
    criterion = torch.nn.MSELoss()
    total_loss = 0.0
    with torch.no_grad():
        for ts_batch, tab_batch, y_batch in test_loader:
            ts_batch, tab_batch, y_batch = ts_batch.to(device), tab_batch.to(device), y_batch.to(device)
            outputs = model(ts_batch, tab_batch)
            loss = criterion(outputs, y_batch.squeeze(-1))
            total_loss += loss.item()
            
    avg_loss = total_loss / len(test_loader)
    print(f"\nEvaluation on the test set finished.")
    print(f"  Mean Squared Error (MSE): {avg_loss:.4f}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test set.")
    parser.add_argument(
        "experiment_path", 
        type=str, 
        help="Path to the experiment directory (e.g., 'experiments/20250908_1530_lstm')"
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args.experiment_path)