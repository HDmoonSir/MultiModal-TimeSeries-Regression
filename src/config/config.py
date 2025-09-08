import typing as tp
from dataclasses import dataclass, field
import torch
import os
from omegaconf import OmegaConf, DictConfig
from datetime import datetime

# --- Dataclasses for Configuration ---

@dataclass
class ExperimentConfig:
    name: tp.Optional[str] = None
    save_dir: str = "experiments"
    resume: bool = False
    seed: int = 42

@dataclass
class ModelConfig:
    # --- General ---
    model_type: str = 'lstm'  # 'lstm', 'cnn', or 'transformer'
    model_dim: int = 128
    dropout_rate: float = 0.1
    output_dim: int = 1
    
    # --- Time Series ---
    timeseries_input_dim: int = 10
    timeseries_seq_len: int = 50
    
    # --- Tabular ---
    tabular_input_dim: int = 15

    # --- LSTM specific ---
    lstm_hidden_dim: int = 128
    lstm_n_layers: int = 2

    # --- 1D CNN specific ---
    cnn_out_channels: int = 64
    cnn_kernel_size: int = 3

    # --- Transformer specific ---
    transformer_nhead: int = 4
    transformer_n_layers: int = 2

@dataclass
class TrainingConfig:
    num_epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 0.001
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: str = "float32"

@dataclass
class DataConfig:
    # For now, we use dummy data, but this would be the path to the dataset
    path_dataset: tp.Optional[str] = None

@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)


# --- Helper Functions ---

def get_torch_dtype(name: str) -> torch.dtype:
    dtype_mapping: tp.Dict[str, torch.dtype] = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name in dtype_mapping:
        return dtype_mapping[name]
    raise ValueError(f"Unsupported dtype: {name}")

def set_seed(num_seed: int) -> None:
    import random
    import numpy as np
    torch.manual_seed(num_seed)
    random.seed(num_seed)
    np.random.seed(num_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(num_seed)

def generate_exp_name(cfg: Config) -> Config:
    if not cfg.experiment.name:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Include model type in the name for clarity
        name_exp = f"{timestamp}_{cfg.model.model_type}"
        cfg.experiment.name = name_exp
    return cfg

def setup_experiment(cfg: Config) -> Config:
    """
    Prepares the experiment directory, saves the config, and sets the seed.
    """
    cfg = generate_exp_name(cfg)
    
    # Create the full experiment path and update the config
    if cfg.experiment.save_dir and cfg.experiment.name:
        cfg.experiment.save_dir = os.path.join(cfg.experiment.save_dir, cfg.experiment.name)
        os.makedirs(cfg.experiment.save_dir, exist_ok=True)
        
        # Save the final configuration to the experiment directory
        OmegaConf.save(cfg, os.path.join(cfg.experiment.save_dir, "config.yaml"))
        
        # Set the random seed for reproducibility
        set_seed(cfg.experiment.seed)
        
        print(f"Experiment directory created at: {cfg.experiment.save_dir}")
        print(f"Seed set to: {cfg.experiment.seed}")
    
    return cfg
