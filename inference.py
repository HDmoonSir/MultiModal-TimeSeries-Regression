import torch
import argparse
import typing as tp

from src.utils import load_experiment

def main(exp_path: str) -> None:
    # 1. Load experiment
    try:
        cfg, model, device = load_experiment(exp_path)
    except FileNotFoundError as e:
        print(e)
        return

    # 2. Create a single dummy sample for inference
    # Note: In a real application, you would load or receive real data here.
    ts_sample = torch.randn(
        1, 
        cfg.model.timeseries_seq_len, 
        cfg.model.timeseries_input_dim
    ).to(device)
    
    tab_sample = torch.randn(1, cfg.model.tabular_input_dim).to(device)

    # 3. Perform inference
    with torch.no_grad():
        prediction = model(ts_sample, tab_sample)
    
    predicted_value = prediction.item()
    print(f"\nInference on a sample data point finished.")
    print(f"  Predicted Value: {predicted_value:.4f}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained model.")
    parser.add_argument(
        "experiment_path", 
        type=str,
        help="Path to the experiment directory (e.g., 'experiments/20250908_1530_lstm')"
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args.experiment_path)
