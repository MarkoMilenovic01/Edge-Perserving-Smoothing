"""
visualization.py — Visualize and save denoising results for both noise types
===========================================================================

This script automatically:
  - Loads both model_add.pt and model_mult.pt
  - Evaluates them on the TEST set
  - Saves denoised images in outputs/additive/ and outputs/multiplicative/
  - Displays random sample comparisons and learned filters
"""

import os
import random
import torch
import matplotlib.pyplot as plt
import numpy as np
import cv2

from model import EdgePreservingDenoisingNet
from dataset_loader import make_loader


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
TEST_DIR = os.path.join("synthetic_shapes_dataset", "test")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SAMPLES = 5

print(f"Using device: {DEVICE}")
if not torch.cuda.is_available():
    print("Running on CPU (CUDA not available).")


# ------------------------------------------------------------
# 2. METRIC — PSNR
# ------------------------------------------------------------
@torch.no_grad()
def psnr(y_true, y_pred, max_val=1.0):
    """Peak Signal-to-Noise Ratio."""
    mse = torch.mean((y_true - y_pred) ** 2)
    return 10 * torch.log10((max_val ** 2) / (mse + 1e-10))


# ------------------------------------------------------------
# 3. VISUALIZE + SAVE RANDOM SAMPLES
# ------------------------------------------------------------
@torch.no_grad()
def visualize_and_save_samples(model, loader, n_samples=5, device="cpu", noise_type="add"):
    """Visualize and save random denoised samples."""
    model.eval()

    # Output directory
    save_dir = os.path.join("outputs", "additive" if noise_type == "add" else "multiplicative")
    os.makedirs(save_dir, exist_ok=True)

    indices = random.sample(range(len(loader.dataset)), n_samples)
    print(f"\nDisplaying and saving {n_samples} samples for '{noise_type}' noise → {save_dir}")

    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))

    for row, idx in enumerate(indices):
        noisy, clean = loader.dataset[idx]
        noisy_t = noisy.unsqueeze(0).to(device)
        clean_t = clean.unsqueeze(0).to(device)

        pred_t = model(noisy_t).clamp(0, 1)

        psnr_noisy = psnr(clean_t, noisy_t).item()
        psnr_pred = psnr(clean_t, pred_t).item()

        # Convert to NumPy for visualization/saving
        def to_uint8(t):
            return (t.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        noisy_np = to_uint8(noisy_t)
        pred_np  = to_uint8(pred_t)
        clean_np = to_uint8(clean_t)

        # Save denoised image
        save_path = os.path.join(save_dir, f"denoised_{idx:03d}.png")
        cv2.imwrite(save_path, cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR))

        axes[row, 0].imshow(noisy_np)
        axes[row, 0].set_title(f"Noisy (PSNR={psnr_noisy:.2f})")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(pred_np)
        axes[row, 1].set_title(f"Denoised (PSNR={psnr_pred:.2f})")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(clean_np)
        axes[row, 2].set_title("Clean")
        axes[row, 2].axis("off")

    plt.tight_layout()
    plt.show()
    print(f"Saved {n_samples} denoised images to: {save_dir}")


# ------------------------------------------------------------
# 4. VISUALIZE LEARNED FILTERS
# ------------------------------------------------------------
@torch.no_grad()
def visualize_filters(model, noise_type="add"):
    """Show learned 11×11 filters for each color channel."""
    print(f"\nVisualizing learned 11×11 filters for '{noise_type}' model...")

    r_k = model.filter_branch.conv_r.weight.detach().cpu().numpy()
    g_k = model.filter_branch.conv_g.weight.detach().cpu().numpy()
    b_k = model.filter_branch.conv_b.weight.detach().cpu().numpy()
    filters_per_channel = r_k.shape[0]

    fig, axes = plt.subplots(3, filters_per_channel, figsize=(16, 6))
    for i in range(filters_per_channel):
        def normalize(k):
            return (k - k.min()) / (np.ptp(k) + 1e-8)

        axes[0, i].imshow(normalize(r_k[i, 0]), cmap="RdBu")
        axes[0, i].set_title(f"R-{i+1}")
        axes[0, i].axis("off")

        axes[1, i].imshow(normalize(g_k[i, 0]), cmap="RdBu")
        axes[1, i].set_title(f"G-{i+1}")
        axes[1, i].axis("off")

        axes[2, i].imshow(normalize(b_k[i, 0]), cmap="RdBu")
        axes[2, i].set_title(f"B-{i+1}")
        axes[2, i].axis("off")

    plt.suptitle(f"Learned Filters (11×11) — {noise_type.upper()} model", fontsize=14)
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 5. MAIN — RUN FOR BOTH MODELS
# ------------------------------------------------------------
def run_for_model(model_path, noise_type):
    """Run visualization for one model and noise type."""
    model = EdgePreservingDenoisingNet(filters_per_channel=8, kernel_size=11).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    # Load TEST dataset
    loader = make_loader(TEST_DIR, noise_type=noise_type, batch_size=1, shuffle=False)

    visualize_and_save_samples(model, loader, n_samples=N_SAMPLES, device=DEVICE, noise_type=noise_type)
    visualize_filters(model, noise_type=noise_type)


def main():
    """Run visualization for additive and multiplicative models."""
    models = [
        ("model_add.pt", "add"),
        ("model_mult.pt", "mult"),
    ]

    for model_path, noise_type in models:
        if os.path.exists(model_path):
            run_for_model(model_path, noise_type)
        else:
            print(f"Model file not found: {model_path}")


# ------------------------------------------------------------
# 6. ENTRY POINT
# ------------------------------------------------------------
if __name__ == "__main__":
    main()
