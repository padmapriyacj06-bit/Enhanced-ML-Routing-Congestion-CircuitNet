"""
PyTorch Dataset with Lazy-Loading and Dynamic Bilinear Interpolation.
Engineered specifically for CircuitNet physical layout databases to eliminate
host memory overflow and resolve variable die aspect ratios.
"""

import os
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class CircuitNetDataset(Dataset):
    """
    Lazy-loading PyTorch Dataset for CircuitNet physical design layouts.

    Features:
    1. Zero RAM Bottleneck: Loads individual .npz / .npy arrays on-the-fly during training.
    2. Dynamic Bilinear Interpolation: Standardizes variable physical chip aspect ratios
       (e.g., 438x437, 464x460) to a uniform (256, 256) grid, resolving DataLoader batch
       collation failures.
    3. Resilient File Hunting: Recursively searches directories to match features to labels.

    Args:
        feature_dir (str): Root directory containing physical layout feature folders.
        label_dir (str, optional): Directory containing routing congestion label arrays.
                                   If None, automatically discovered by scanning feature_dir.
        feature_types (List[str]): List of input feature names.
                                   Default: ['macro_region', 'cell_density', 'RUDY'].
        target_size (Tuple[int, int]): Standardized spatial dimensions (height, width).
                                      Default: (256, 256).
    """
    def __init__(
        self,
        feature_dir: str,
        label_dir: Optional[str] = None,
        feature_types: Optional[List[str]] = None,
        target_size: Tuple[int, int] = (256, 256)
    ):
        self.feature_dir = feature_dir
        self.feature_types = feature_types or ['macro_region', 'cell_density', 'RUDY']
        self.target_size = target_size

        # Automatically locate label directory if not explicitly provided
        if label_dir is None:
            self.label_dir = self._find_label_dir(feature_dir)
        else:
            self.label_dir = label_dir

        if not os.path.exists(self.label_dir):
            raise FileNotFoundError(f"Label directory not found at: {self.label_dir}")

        # Index all available label files (.npz or .npy)
        self.label_files = [
            os.path.join(self.label_dir, f)
            for f in sorted(os.listdir(self.label_dir))
            if f.endswith('.npz') or f.endswith('.npy')
        ]

        if len(self.label_files) == 0:
            raise FileNotFoundError(f"No .npz or .npy files located inside {self.label_dir}")

    def _find_label_dir(self, root_dir: str) -> str:
        """Recursively scan for congestion label directories."""
        for root, _, files in os.walk(root_dir):
            if 'congestion' in root.lower() and any(f.endswith('.npz') or f.endswith('.npy') for f in files):
                return root
        # Fallback to direct label path if standard CircuitNet structure is present
        direct_candidate = os.path.join(root_dir, 'congestion', 'congestion_early_global_routing', 'overflow_based')
        if os.path.exists(direct_candidate):
            return direct_candidate
        return root_dir

    def _find_feature(self, f_type: str, filename: str) -> Optional[str]:
        """Hunt through the specific feature folder recursively."""
        search_dir = os.path.join(self.feature_dir, f_type)
        if not os.path.exists(search_dir):
            return None
        for root, _, files in os.walk(search_dir):
            if filename in files:
                return os.path.join(root, filename)
        return None

    def _load_array(self, path: str) -> np.ndarray:
        """Safely load .npz or .npy array into float32."""
        if path.endswith('.npz'):
            with np.load(path) as data:
                key = data.files[0]
                return data[key].astype(np.float32)
        else:
            return np.load(path).astype(np.float32)

    def __len__(self) -> int:
        return len(self.label_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        label_path = self.label_files[idx]
        filename = os.path.basename(label_path)

        # 1. Load ground truth routing overflow map
        y = self._load_array(label_path)
        original_shape = y.shape
        y_tensor = torch.from_numpy(y).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

        # 2. Dynamic Bilinear Interpolation to target size
        y_resized = F.interpolate(
            y_tensor,
            size=self.target_size,
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # [1, target_H, target_W]

        # 3. Load corresponding physical design feature channels
        channels = []
        for f_type in self.feature_types:
            f_path = self._find_feature(f_type, filename)
            if f_path and os.path.exists(f_path):
                feat_data = self._load_array(f_path)
            else:
                # Failsafe: zero-pad missing channels to preserve tensor alignment
                feat_data = np.zeros(original_shape, dtype=np.float32)

            f_tensor = torch.from_numpy(feat_data).unsqueeze(0).unsqueeze(0)
            f_resized = F.interpolate(
                f_tensor,
                size=self.target_size,
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)  # [target_H, target_W]
            channels.append(f_resized)

        x_resized = torch.stack(channels, dim=0)  # [num_channels, target_H, target_W]
        return x_resized, y_resized


# Backward compatibility alias
AutoHuntDataset = CircuitNetDataset
