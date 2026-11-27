"""
Inference, Quantitative Benchmarking, and Physical Risk Visualization.
Evaluates trained U-Net across CircuitNet layout tiles and renders the 5-panel
physical design diagnostic visualization alongside engineer coordinate reports.
"""

import argparse
import os
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import UNet
from .dataset import CircuitNetDataset
from .penalty import compute_pin_access_penalty, compute_risk_score, classify_risk
from .metrics import evaluate_dataset
from .coordinate_extractor import extract_drc_coordinates, generate_engineer_report


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VLSI Congestion Prediction Model")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root directory containing CircuitNet layout arrays")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to trained PyTorch model weights (.pt). If omitted, initializes model.")
    parser.add_argument("--alpha", type=float, default=10.0,
                        help="Pin-access penalty amplification weight (default: 10.0)")
    parser.add_argument("--output_plot", type=str, default="assets/output_visualization.png",
                        help="Path to save generated 5-panel visualization image")
    parser.add_argument("--chip_idx", type=int, default=0,
                        help="Sample index to inspect for diagnostic report and plotting (default: 0)")
    return parser.parse_args()


def evaluate():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("📊 Evaluating VLSI Physical Design Congestion Model")
    print(f"   Target Device: {device}")
    print("=" * 60)

    # 1. Dataset & DataLoader
    dataset = CircuitNetDataset(feature_dir=args.data_dir, target_size=(256, 256))
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    # 2. Model Initialization
    model = UNet(n_channels=3, n_classes=1).to(device)
    if args.checkpoint and os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"✓ Loaded model checkpoint from: {args.checkpoint}")
    else:
        print("ℹ️  Running with initialized weights (or evaluation mode).")

    # 3. Quantitative Evaluation Across All Chips
    results = evaluate_dataset(model, loader, device)
    print("\n" + "=" * 50)
    print(" 🏆 FINAL MODEL EVALUATION METRICS 🏆")
    print("=" * 50)
    print(f"Total Chips Evaluated:          {results['total_chips']}")
    print(f"Mean Squared Error (MSE):       {results['avg_mse']:.6f}")
    print(f"Mean Absolute Error (MAE):      {results['avg_mae']:.6f}")
    print(f"Pearson Correlation (PCC):      {results['avg_pcc']:.4f}")
    print("=" * 50 + "\n")

    # 4. Detailed Physical Diagnostic on Selected Chip
    inputs, targets = dataset[args.chip_idx]
    inputs_batch = inputs.unsqueeze(0).to(device)
    with torch.no_grad():
        preds_batch = model(inputs_batch)

    inputs_cpu = inputs.numpy()
    target_cpu = targets.squeeze(0).numpy()
    pred_cpu = preds_batch.squeeze(0).squeeze(0).cpu().numpy()

    # Extract input channels
    cell_feature = inputs_cpu[1, :, :]   # Channel 1: Standard Cell Density
    rudy_feature = inputs_cpu[2, :, :]   # Channel 2: RUDY Wire Density

    # Compute Proposed Pin-Access Conflict Penalty and Risk Scoring
    pin_penalty = compute_pin_access_penalty(rudy_feature, cell_feature)
    risk_score = compute_risk_score(pred_cpu, pin_penalty, alpha=args.alpha)
    classified_risk = classify_risk(risk_score, fanin_threshold=0.01, drc_threshold=0.03)

    # Generate and print engineer report
    report_str = generate_engineer_report(classified_risk, max_display=10)
    print(report_str)

    # 5. Render 2-Row 3-Column Diagnostic Plot
    drc_x, drc_y = extract_drc_coordinates(classified_risk, target_class=2.0)
    num_drc = len(drc_x)

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("VLSI Physical Design Congestion Pipeline & Risk Diagnostics",
                 fontsize=20, fontweight='bold', y=0.98)

    # 1. Input Chip Layout (Cell Density)
    im1 = axes[0, 0].imshow(cell_feature, cmap='viridis')
    axes[0, 0].set_title("1. Input Chip Layout (Cell Density)\n(Physical standard cell placement)", fontsize=11, pad=8)
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)

    # 2. Ground Truth Congestion
    im2 = axes[0, 1].imshow(target_cpu, cmap='jet')
    axes[0, 1].set_title("2. Ground Truth Congestion\n(Real global routing overflow)", fontsize=11, pad=8)
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # 3. Standard U-Net Prediction
    im3 = axes[0, 2].imshow(pred_cpu, cmap='jet', vmin=0)
    axes[0, 2].set_title("3. Standard U-Net Prediction\n(Base wire overflow heatmap)", fontsize=11, pad=8)
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # 4. Proposed Pin-Access Penalty
    im4 = axes[1, 0].imshow(pin_penalty, cmap='magma')
    axes[1, 0].set_title("4. Proposed Pin-Access Penalty\n(P_pin = RUDY ⊙ Cell Density)", fontsize=11, pad=8)
    plt.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.04)

    # 5. Final Classified Risk Score
    cmap_risk = ListedColormap(['darkblue', 'yellow', 'red'])
    im5 = axes[1, 1].imshow(classified_risk, cmap=cmap_risk, vmin=0, vmax=2)
    axes[1, 1].set_title("5. Final Classified Risk Score\n(Safe=Blue, Fan-in=Yellow, DRC=Red)", fontsize=11, pad=8)
    cbar = plt.colorbar(im5, ax=axes[1, 1], fraction=0.046, pad=0.04, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(['Safe', 'Fan-in Warning', 'Severe DRC Risk'])

    # 6. Physical Design Engineer Summary Box
    axes[1, 2].axis('off')
    summary_text = (
        "PHYSICAL DESIGN SUMMARY\n"
        "-----------------------------------\n"
        f"Evaluated Tile Index: {args.chip_idx}\n"
        f"Severe DRC Pixels:    {num_drc}\n\n"
        "Top 5 Critical Coordinates (X, Y):\n"
    )
    if num_drc > 0:
        for i in range(min(5, num_drc)):
            summary_text += f"   -> ({drc_x[i]:3d}, {drc_y[i]:3d})\n"
    else:
        summary_text += "   -> No Severe DRC Detected\n"

    axes[1, 2].text(0.1, 0.5, summary_text, fontsize=14, family='monospace', va='center')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(os.path.abspath(args.output_plot)), exist_ok=True)
    plt.savefig(args.output_plot, dpi=300)
    print(f"✓ Saved diagnostic visualization to: {args.output_plot}")


if __name__ == "__main__":
    evaluate()
