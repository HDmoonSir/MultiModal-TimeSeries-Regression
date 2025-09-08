import torch
from omegaconf import OmegaConf
import os
import typing as tp

from src.config.config import Config
from src.model.regression_dl import MultiModalRegressionModel

def load_experiment(exp_path: str) -> tp.Tuple[Config, MultiModalRegressionModel, torch.device]:
    """
    Loads a trained model and its configuration from an experiment directory.

    Args:
        exp_path (str): Path to the experiment directory.

    Returns:
        A tuple containing:
        - cfg (Config): The experiment's configuration object.
        - model (MultiModalRegressionModel): The loaded model.
        - device (torch.device): The device to run inference on.
    """
    # 1. Load configuration
    config_path = os.path.join(exp_path, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Error: config.yaml not found in {exp_path}")
    cfg: Config = OmegaConf.load(config_path)
    
    # 2. Setup device
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 3. Load Model
    model = MultiModalRegressionModel(cfg.model)
    model_path = os.path.join(exp_path, "best_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Error: best_model.pth not found in {exp_path}")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from {model_path}")
    
    return cfg, model, device
