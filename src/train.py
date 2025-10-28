"""
train.py — Edge-Preserving Denoising Network Training (PyTorch)
  - MSELoss
  - Adam optimizer
  - ReduceLROnPlateau scheduler
  - Automatic checkpoint saving
  - Loss curve visualization
"""

import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
from tqdm import tqdm

from Denoising.src.dataset_loader import make_loader
from model import EdgePreservingDenoisingNet


# ------------------------------------------------------------
# 1 CONFIGURATION
# ------------------------------------------------------------
DATA_DIR = "synthetic_shapes_dataset"
BATCH_SIZE = 8
LR = 1e-3
EPOCHS = 70                   # increase for full training around 400
# Trained at around 1750 steps 2000 images / 8 batch size = 250 steps per epoch
# 250 steps * 70 epochs = 17500 steps
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")


# ------------------------------------------------------------
# 2 TRAINING FUNCTION
# ------------------------------------------------------------
def train_model(noise_type="add", epochs=EPOCHS, batch_size=BATCH_SIZE):
    print(f"\n Training model for {noise_type.upper()} noise...")

    # Load dataset
    train_loader = make_loader(DATA_DIR, noise_type=noise_type, batch_size=batch_size, shuffle=True)

    # Initialize model, optimizer, loss, scheduler
    model = EdgePreservingDenoisingNet(filters_per_channel=8, kernel_size=11).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_loss = float("inf")
    save_path = f"model_{noise_type}.pt"

    loss_history = []

    # -------------------------------
    # Training Loop
    # -------------------------------
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for noisy, clean in loop:
            noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)

            pred = model(noisy)
            loss = criterion(pred, clean)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(train_loader)
        loss_history.append(avg_loss)
        scheduler.step(avg_loss)

        print(f"Epoch [{epoch:03d}/{epochs}]  Loss: {avg_loss:.6f}")

        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
            print(f" Saved best model to {save_path} (loss={best_loss:.6f})")

    print(f"\n Training complete for {noise_type.upper()} noise.")
    print(f"Best loss: {best_loss:.6f}")
    return loss_history


# ------------------------------------------------------------
# 3 PLOT TRAINING CURVES
# ------------------------------------------------------------
def plot_training_curves(hist_add, hist_mult):
    plt.figure(figsize=(8, 6))
    plt.plot(hist_add, label="Additive Noise", color="royalblue", linewidth=2)
    plt.plot(hist_mult, label="Multiplicative Noise", color="darkorange", linewidth=2)
    plt.title("Training Loss Curves (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_loss_curves.png", dpi=150)
    plt.show()
    print(" Saved loss plot as training_loss_curves.png")


# ------------------------------------------------------------
# 4 MAIN
# ------------------------------------------------------------
def main():
    hist_add = train_model("add")
    hist_mult = train_model("mult")

    plot_training_curves(hist_add, hist_mult)


if __name__ == "__main__":
    main()
