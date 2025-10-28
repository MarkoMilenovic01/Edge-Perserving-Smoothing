"""
dataset.py — PyTorch Dataset for synthetic denoising project
============================================================

Loads paired (noisy, clean) images produced by generate_dataset.py.

Expected folder structure:
    synthetic_shapes_dataset/
        ├── clean/
        ├── noisy_add/
        └── noisy_mult/

Each subfolder contains .png files like 'img_00000.png'.

Returns:
    noisy : torch.FloatTensor [B, 3, H, W], range [0, 1]
    clean : torch.FloatTensor [B, 3, H, W], range [0, 1]
"""

import os
import glob
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ------------------------------------------------------------
#  Dataset class
# ------------------------------------------------------------
class NoisyCleanPairs(Dataset):
    """
    Dataset for loading paired (noisy, clean) images.
    Args:
        data_dir   (str): Root directory of the dataset.
        noise_type (str): Either 'add' or 'mult' (which noisy folder to use).
        shuffle   (bool): Whether to shuffle image order (useful for training).
    """

    def __init__(self, data_dir: str, noise_type: str = "add", shuffle: bool = True):
        super().__init__()
        assert noise_type in ("add", "mult"), "noise_type must be 'add' or 'mult'"

        clean_dir = os.path.join(data_dir, "clean")
        noisy_dir = os.path.join(data_dir, f"noisy_{noise_type}")

        self.clean_files = sorted(glob.glob(os.path.join(clean_dir, "*.png")))
        self.noisy_files = sorted(glob.glob(os.path.join(noisy_dir, "*.png")))

        if len(self.clean_files) == 0 or len(self.noisy_files) == 0:
            raise FileNotFoundError(
                f"No images found in '{clean_dir}' or '{noisy_dir}'. "
                "Make sure you ran generate_dataset.py first."
            )

        # Shuffle dataset order for training
        if shuffle:
            indices = list(range(len(self.clean_files)))
            random.shuffle(indices)
            self.clean_files = [self.clean_files[i] for i in indices]
            self.noisy_files = [self.noisy_files[i] for i in indices]

    def __len__(self):
        return len(self.clean_files)

    def __getitem__(self, idx):
        # Read both clean and noisy versions
        clean = cv2.cvtColor(cv2.imread(self.clean_files[idx]), cv2.COLOR_BGR2RGB)
        noisy = cv2.cvtColor(cv2.imread(self.noisy_files[idx]), cv2.COLOR_BGR2RGB)

        # Convert to float32 and normalize to [0,1]
        clean = clean.astype(np.float32) / 255.0
        noisy = noisy.astype(np.float32) / 255.0

        # Convert to PyTorch tensors (C,H,W)
        clean_t = torch.from_numpy(clean).permute(2, 0, 1)
        noisy_t = torch.from_numpy(noisy).permute(2, 0, 1)

        return noisy_t, clean_t


# ------------------------------------------------------------
# 2  Helper for DataLoader creation
# ------------------------------------------------------------
def make_loader(
    data_dir: str,
    noise_type: str = "add",
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
):
    """
    Creates a ready-to-use PyTorch DataLoader for the denoising dataset.
    """
    dataset = NoisyCleanPairs(data_dir, noise_type=noise_type, shuffle=shuffle)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


# ------------------------------------------------------------
# 3️  Quick test
# ------------------------------------------------------------
if __name__ == "__main__":
    dataset_path = "synthetic_shapes_dataset"
    loader = make_loader(dataset_path, noise_type="add", batch_size=4)

    noisy, clean = next(iter(loader))
    print(f"Noisy batch shape: {tuple(noisy.shape)}")
    print(f"Clean batch shape: {tuple(clean.shape)}")
    print(f"Pixel range: noisy={noisy.min():.3f}–{noisy.max():.3f}")
