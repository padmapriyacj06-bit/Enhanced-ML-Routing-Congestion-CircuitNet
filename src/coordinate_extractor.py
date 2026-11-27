"""
Physical Design Engineer Coordinate Extraction and Diagnostic Reporting.
Translates neural network risk classifications into actionable physical (X, Y)
coordinates to drive Engineering Change Orders (ECO) and placement re-synthesis.
"""

from typing import List, Tuple
import numpy as np


def extract_drc_coordinates(
    classified_risk: np.ndarray,
    target_class: float = 2.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts 2D grid coordinates where severe DRC risk was detected.

    Args:
        classified_risk: 2D array of discrete risk classes {0, 1, 2}.
        target_class (float): Risk class label to filter (default: 2.0 for Severe DRC).

    Returns:
        Tuple of (drc_x, drc_y) arrays containing matching coordinate pairs.
    """
    drc_y, drc_x = np.where(classified_risk == target_class)
    return drc_x, drc_y


def generate_engineer_report(
    classified_risk: np.ndarray,
    max_display: int = 10
) -> str:
    """
    Generates a formatted terminal report for Physical Design engineers.

    Args:
        classified_risk: 2D array of discrete risk classes {0, 1, 2}.
        max_display (int): Maximum number of top critical coordinates to display.

    Returns:
        Multi-line formatted diagnostic report string.
    """
    drc_x, drc_y = extract_drc_coordinates(classified_risk, target_class=2.0)
    num_drc = len(drc_x)

    lines = []
    lines.append("=" * 60)
    lines.append("🛠️  PHYSICAL DESIGN ENGINEER REPORT 🛠️")
    lines.append("=" * 60)
    lines.append(f"Total Severe DRC Risk Pixels Detected: {num_drc}")

    if num_drc > 0:
        lines.append("Critical Coordinates (X, Y) for routing fixes & cell spreading:")
        limit = min(max_display, num_drc)
        for i in range(limit):
            lines.append(f"   -> Review Location: X={drc_x[i]:3d}, Y={drc_y[i]:3d}")
        if num_drc > limit:
            lines.append(f"   ... and {num_drc - limit} additional critical locations.")
    else:
        lines.append("   -> Chip is clean. No severe DRC risks detected.")
    lines.append("=" * 60)

    return "\n".join(lines)
