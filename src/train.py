"""
End-to-End Training Pipeline for Routing Congestion Prediction.
Trains U-Net on CircuitNet physical design layouts with Adam optimizer and MSE loss.
"""

import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .model import UNet
from .dataset import CircuitNetDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train U-Net for VLSI Routing Congestion Prediction")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root directory containing extracted CircuitNet features and labels")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Mini-batch size for DataLoader (default: 2)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate for Adam optimizer (default: 0.001)")
    parser.add_argument("--save_path", type=str, default="unet_circuitnet.pt",
                        help="Path to save trained PyTorch model checkpoint")
    return parser.parse_args()


def train():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"🚀 Initializing VLSI Congestion Training Pipeline on: {device}")
    print(f"   Data Directory:  {args.data_dir}")
    print(f"   Target Epochs:   {args.epochs}")
    print(f"   Batch Size:      {args.batch_size}")
    print(f"   Learning Rate:   {args.lr}")
    print("=" * 60)

    # 1. Dataset Instantiation with Lazy Loading
    dataset = CircuitNetDataset(
        feature_dir=args.data_dir,
        feature_types=['macro_region', 'cell_density', 'RUDY'],
        target_size=(256, 256)
    )
    print(f"✓ Found {len(dataset)} layout tiles for training.")

    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    # 2. Model Initialization
    model = UNet(n_channels=3, n_classes=1).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 3. Training Loop
    start_total_time = time.time()
    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(train_loader):
                print(f"  Epoch [{epoch + 1}/{args.epochs}] | Batch [{batch_idx + 1}/{len(train_loader)}] "
                      f"| Current Loss: {loss.item():.6f}")

        avg_loss = running_loss / max(1, len(train_loader))
        epoch_duration = time.time() - epoch_start
        print(f"==> Epoch [{epoch + 1}/{args.epochs}] Completed in {epoch_duration:.2f}s | Avg Loss: {avg_loss:.6f}\n")

    total_duration = time.time() - start_total_time
    print(f"🎉 Training Finished in {total_duration:.2f}s!")

    # 4. Save Trained Model Weights
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    print(f"✓ Model weights safely saved to: {args.save_path}")


if __name__ == "__main__":
    train()
