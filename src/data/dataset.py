import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import typing as tp

class RegressionDataset(Dataset):
    """
    PyTorch Dataset for the multi-modal regression task.
    """
    def __init__(self, X_ts: pd.DataFrame, X_tab: pd.DataFrame, y: pd.Series, seq_len: int):
        """
        Args:
            X_ts (pd.DataFrame): DataFrame for time series features. 
            Assumes each row is a flattened time series.
            X_tab (pd.DataFrame): DataFrame for tabular features.
            y (pd.Series): Series for the target variable.
            seq_len (int): The sequence length of the time series data.
        """
        self.seq_len = seq_len
        
        # Convert data to numpy arrays for efficiency
        self.X_ts = X_ts.to_numpy(dtype=np.float32)
        self.X_tab = X_tab.to_numpy(dtype=np.float32)
        self.y = y.to_numpy(dtype=np.float32)
        
        # Infer input_dim from the shape
        # Expected shape: (num_samples, seq_len * input_dim)
        self.ts_input_dim = self.X_ts.shape[1] // self.seq_len
        if self.X_ts.shape[1] % self.seq_len != 0:
            raise ValueError(
                "The total number of time series features is not divisible by seq_len. "
                "Ensure the DataFrame contains flattened time series of consistent length."
            )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tp.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Reshape the flattened time series data to (seq_len, input_dim)
        ts_features = self.X_ts[idx].reshape(self.seq_len, self.ts_input_dim)
        
        # Get tabular features and target
        tab_features = self.X_tab[idx]
        target = self.y[idx]
        
        return (
            torch.from_numpy(ts_features),
            torch.from_numpy(tab_features),
            torch.from_numpy(target.reshape(1)) # Reshape target to be (1,)
        )
