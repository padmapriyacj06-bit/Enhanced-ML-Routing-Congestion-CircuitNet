"""
Deterministic Pin-Access Conflict Penalty and 3-Tier Risk Classification.
Enforces physical design constraints where macroscopic neural predictions are
penalized at local pin bottlenecks to prevent detailed routing DRC violations.
"""

from typing import Union
import numpy as np
import torch


def compute_pin_access_penalty(
    rudy_map: Union[np.ndarray, torch.Tensor],
    cell_density_map: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Computes the deterministic Pin-Access Conflict Penalty:
        P_pin(x, y) = RUDY(x, y) ⊙ CD(x, y)

    where ⊙ denotes the element-wise Hadamard matrix product.

    Args:
        rudy_map: 2D array or tensor of Rectangular Uniform Wire Density.
        cell_density_map: 2D array or tensor of Standard Cell Placement Density.

    Returns:
        2D array or tensor of pin-access penalty values.
    """
    return rudy_map * cell_density_map


def compute_risk_score(
    unet_prediction: Union[np.ndarray, torch.Tensor],
    pin_access_penalty: Union[np.ndarray, torch.Tensor],
    alpha: float = 10.0
) -> Union[np.ndarray, torch.Tensor]:
    """
    Synthesizes macroscopic neural routing prediction with local pin penalty:
        S_risk(x, y) = Y_hat_pred(x, y) * (1.0 + alpha * P_pin(x, y))

    Args:
        unet_prediction: Predicted wire overflow heatmap from U-Net model.
        pin_access_penalty: Computed P_pin heatmap.
        alpha (float): Penalty amplification coefficient (default: 10.0).

    Returns:
        Continuous composite physical risk score heatmap S_risk.
    """
    if isinstance(unet_prediction, np.ndarray):
        clipped_pred = np.clip(unet_prediction, a_min=0.0, a_max=None)
    else:
        clipped_pred = torch.clamp(unet_prediction, min=0.0)

    return clipped_pred * (1.0 + (alpha * pin_access_penalty))


def classify_risk(
    risk_score: Union[np.ndarray, torch.Tensor],
    fanin_threshold: float = 0.01,
    drc_threshold: float = 0.03
) -> Union[np.ndarray, torch.Tensor]:
    """
    Maps continuous risk scores into a discrete 3-tier physical risk classification:
        - Class 0: Safe / Low Congestion (S_risk <= 0.01) -> Blue
        - Class 1: Fan-in Congestion Warning (0.01 < S_risk <= 0.03) -> Yellow
        - Class 2: Severe DRC Violation Risk (S_risk > 0.03) -> Red

    Args:
        risk_score: Continuous risk score heatmap.
        fanin_threshold (float): Lower threshold for fan-in congestion warning.
        drc_threshold (float): Upper threshold for severe DRC violation risk.

    Returns:
        Discretely classified 2D risk map containing labels {0, 1, 2}.
    """
    if isinstance(risk_score, np.ndarray):
        classified = np.zeros_like(risk_score, dtype=np.float32)
        classified[risk_score > fanin_threshold] = 1.0
        classified[risk_score > drc_threshold] = 2.0
    else:
        classified = torch.zeros_like(risk_score, dtype=torch.float32)
        classified[risk_score > fanin_threshold] = 1.0
        classified[risk_score > drc_threshold] = 2.0

    return classified
