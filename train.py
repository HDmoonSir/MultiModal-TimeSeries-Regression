import torch
from torch.utils.data import DataLoader, random_split
from omegaconf import OmegaConf
import typing as tp
import os

from src.config.config import Config, setup_experiment
from src.model.regression_dl import MultiModalRegressionModel
from src.model.trainer import Trainer
from src.data.preprocessing import preprocess_data
from src.data.dataset import RegressionDataset

def main() -> None:
    # 1. Load configuration from YAML file
    cfg: Config = OmegaConf.load("config.yaml")
    
    # 2. Setup experiment: create directories, save config, set seed
    cfg = setup_experiment(cfg)

    # 3. Load and preprocess data
    if not cfg.data.path_dataset or not os.path.exists(cfg.data.path_dataset):
        print(f"Error: Dataset path '{cfg.data.path_dataset}' not found.")
        print("Please create a dummy file or provide a valid path in config.yaml.")
        # As a fallback for demonstration, create a dummy pickle file
        import pandas as pd
        import numpy as np
        print("Creating a dummy 'data/sample_data.pkl' for demonstration.")
        os.makedirs('data', exist_ok=True)
        dummy_df = pd.DataFrame(np.random.randn(100, 10), columns=[f'col_{i}' for i in range(10)])
        pd.to_pickle(dummy_df, cfg.data.path_dataset)

    X_ts, X_tab, y = preprocess_data(cfg.data.path_dataset)
    
    full_dataset = RegressionDataset(X_ts, X_tab, y, seq_len=cfg.model.timeseries_seq_len)
    
    # 4. Split dataset into training, validation, and test sets
    generator = torch.Generator().manual_seed(cfg.experiment.seed)
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )

    # 5. Create DataLoaders
    train_loader = DataLoader(dataset=train_dataset, batch_size=cfg.train.batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=cfg.train.batch_size, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=cfg.train.batch_size, shuffle=False)
    
    print(f"Data loaded and split:")
    print(f"  - Training samples:   {len(train_dataset)}")
    print(f"  - Validation samples: {len(val_dataset)}")
    print(f"  - Test samples:       {len(test_dataset)}")

    # 6. Initialize Model
    model = MultiModalRegressionModel(cfg.model)
    print("\nModel architecture:")
    print(model)

    # 7. Initialize and run Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg
    )
    
    trainer.train()

if __name__ == "__main__":
    main()
