"""
Enhanced ML-Based Routing Congestion Prediction Using CircuitNet
VLSI Physical Design Automation Package
"""

from .model import UNet, DoubleConv, Down, Up
from .dataset import CircuitNetDataset, AutoHuntDataset
from .penalty import compute_pin_access_penalty, compute_risk_score, classify_risk
from .metrics import compute_metrics, evaluate_dataset
from .coordinate_extractor import extract_drc_coordinates, generate_engineer_report

__version__ = "1.0.0"
__author__ = "Group 3 - NSS College of Engineering"
__all__ = [
    "UNet",
    "DoubleConv",
    "Down",
    "Up",
    "CircuitNetDataset",
    "AutoHuntDataset",
    "compute_pin_access_penalty",
    "compute_risk_score",
    "classify_risk",
    "compute_metrics",
    "evaluate_dataset",
    "extract_drc_coordinates",
    "generate_engineer_report",
]
