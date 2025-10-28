"""
test_real_image.py — Apply additive & multiplicative denoising to multiple real images
=====================================================================================

This script:
  ✅ Loads a list of real RGB images
  ✅ Adds synthetic additive & multiplicative noise
  ✅ Denoises each image with its respective model
  ✅ Displays and saves results in outputs/real_images/
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

from model import EdgePreservingDenoisingNet


# ------------------------------------------------------------
# 1️⃣  CONFIGURATION (auto-resolves correct paths)
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_PATHS = [
    os.path.join(BASE_DIR, "synthetic_shapes_dataset", "real_images", "city.jpg"),
    os.path.join(BASE_DIR, "synthetic_shapes_dataset", "real_images", "nature.jpg"),
    os.path.join(BASE_DIR, "synthetic_shapes_dataset", "real_images", "person.jpg"),
]

MODEL_ADD = os.path.join(BASE_DIR, "model_add.pt")
MODEL_MULT = os.path.join(BASE_DIR, "model_mult.pt")
SIGMA = 0.2
TARGET_SIZE = (256, 256)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")


# ------------------------------------------------------------
# 2️⃣  METRIC — PSNR
# ------------------------------------------------------------
@torch.no_grad()
def psnr(y_true, y_pred, max_val=1.0):
    mse = torch.mean((y_true - y_pred) ** 2)
    return 10 * torch.log10((max_val ** 2) / (mse + 1e-10))


# ------------------------------------------------------------
# 3️⃣  TEST ONE IMAGE WITH SPECIFIC MODEL
# ------------------------------------------------------------
@torch.no_grad()
def test_one_image(image_path, model_path, noise_type="add", sigma=0.2, target_size=(256, 256), device="cuda"):
    # --- Load image ---
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    clean = img.astype(np.float32) / 255.0

    # --- Add synthetic noise ---
    if noise_type == "add":
        noisy = clean + np.random.normal(0.0, sigma, clean.shape).astype(np.float32)
    else:
        noisy = clean * np.random.normal(1.0, sigma, clean.shape).astype(np.float32)
    noisy = np.clip(noisy, 0.0, 1.0)

    # --- Load model ---
    model = EdgePreservingDenoisingNet(filters_per_channel=8, kernel_size=11).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # --- Tensors ---
    noisy_t = torch.from_numpy(noisy).permute(2, 0, 1).unsqueeze(0).to(device)
    clean_t = torch.from_numpy(clean).permute(2, 0, 1).unsqueeze(0).to(device)

    # --- Denoise ---
    denoised_t = model(noisy_t).clamp(0, 1)
    denoised = denoised_t.squeeze().permute(1, 2, 0).cpu().numpy()

    # --- Metrics ---
    psnr_noisy = psnr(clean_t, noisy_t).item()
    psnr_denoised = psnr(clean_t, denoised_t).item()

    # --- Visualization ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    imgs = [noisy, denoised, clean]
    titles = [
        f"Noisy ({noise_type})\nPSNR={psnr_noisy:.2f} dB",
        f"Denoised\nPSNR={psnr_denoised:.2f} dB",
        "Original"
    ]
    for ax, im, title in zip(axes, imgs, titles):
        ax.imshow(im)
        ax.set_title(title)
        ax.axis("off")

    plt.suptitle(f"Result for '{os.path.basename(image_path)}' [{noise_type}]")
    plt.tight_layout()
    plt.show()

    # --- Save denoised image ---
    out_dir = os.path.join("outputs", "real_images", "additive" if noise_type == "add" else "multiplicative")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    save_path = os.path.join(out_dir, f"{base}_{noise_type}.png")
    cv2.imwrite(save_path, cv2.cvtColor((denoised * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    print(f"✅ Saved denoised image: {save_path}")
    print(f"PSNR (Noisy): {psnr_noisy:.2f} | PSNR (Denoised): {psnr_denoised:.2f}\n")


# ------------------------------------------------------------
# 4️⃣  MAIN — RUN BOTH MODELS ON MULTIPLE IMAGES
# ------------------------------------------------------------
def main():
    for img_path in IMAGE_PATHS:
        print(f"\n🖼️ Processing: {img_path}")
        test_one_image(img_path, MODEL_ADD, "add", SIGMA, TARGET_SIZE, DEVICE)
        test_one_image(img_path, MODEL_MULT, "mult", SIGMA, TARGET_SIZE, DEVICE)


if __name__ == "__main__":
    main()
