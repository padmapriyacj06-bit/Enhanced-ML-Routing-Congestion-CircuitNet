"""
Quantitative Model Evaluation Metrics for VLSI Routing Congestion.
Computes Mean Squared Error (MSE), Mean Absolute Error (MAE), and
Pearson Correlation Coefficient (PCC).
"""

from typing import Dict, Tuple, Union
import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute MSE, MAE, and Pearson Correlation Coefficient for flattened layout predictions.

    Args:
        y_true: Ground truth congestion map.
        y_pred: Predicted congestion map.

    Returns:
        Dictionary with keys: 'mse', 'mae', 'pcc'.
    """
    true_flat = y_true.flatten().astype(np.float64)
    pred_flat = y_pred.flatten().astype(np.float64)

    mse = float(np.mean((true_flat - pred_flat) ** 2))
    mae = float(np.mean(np.abs(true_flat - pred_flat)))

    # Add small epsilon to prevent division by zero in uniform low-density layouts
    pcc, _ = stats.pearsonr(true_flat + 1e-8, pred_flat + 1e-8)
    if np.isnan(pcc):
        pcc = 0.0

    return {
        'mse': mse,
        'mae': mae,
        'pcc': float(pcc)
    }


def evaluate_dataset(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Dict[str, Union[float, int]]:
    """
    Evaluate trained model across the entire dataset and calculate aggregate metrics.

    Args:
        model: PyTorch U-Net neural network.
        dataloader: DataLoader delivering batches of chip layouts.
        device: Target execution device (cuda or cpu).

    Returns:
        Dictionary containing total_chips, avg_mse, avg_mae, avg_pcc.
    """
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_pcc = 0.0
    num_samples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets_np = targets.cpu().numpy()
            preds_np = model(inputs).cpu().numpy()

            batch_size = inputs.size(0)
            for i in range(batch_size):
                m = compute_metrics(targets_np[i], preds_np[i])
                total_mse += m['mse']
                total_mae += m['mae']
                total_pcc += m['pcc']
                num_samples += 1

    return {
        'total_chips': num_samples,
        'avg_mse': total_mse / max(1, num_samples),
        'avg_mae': total_mae / max(1, num_samples),
        'avg_pcc': total_pcc / max(1, num_samples)
    }
