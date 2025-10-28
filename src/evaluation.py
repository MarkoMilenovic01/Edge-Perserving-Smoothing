import os
import torch
import numpy as np
from tqdm import tqdm

from dataset_loader import make_loader
from model import EdgePreservingDenoisingNet


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
TEST_DIR = os.path.join("synthetic_shapes_dataset", "test")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1                  # Evaluate one image at a time
N_SAMPLES = None                # Use all test images (set to e.g. 200 to limit)

print(f"Using device: {DEVICE}")
if not torch.cuda.is_available():
    print("⚠ GPU not found — running on CPU.")


# ------------------------------------------------------------
# 2. METRICS
# ------------------------------------------------------------
@torch.no_grad()
def psnr(y_true, y_pred, max_val=1.0):
    """Peak Signal-to-Noise Ratio."""
    mse = torch.mean((y_true - y_pred) ** 2)
    if mse == 0:
        return torch.tensor(float("inf"))
    return 10 * torch.log10((max_val ** 2) / mse)

@torch.no_grad()
def snr(y_true, y_pred):
    """Signal-to-Noise Ratio."""
    signal = torch.mean(y_true ** 2)
    noise = torch.mean((y_true - y_pred) ** 2)
    return 10 * torch.log10(signal / (noise + 1e-10))

@torch.no_grad()
def mae(y_true, y_pred):
    """Mean Absolute Error."""
    return torch.mean(torch.abs(y_true - y_pred))


# ------------------------------------------------------------
# 3. EVALUATION LOOP
# ------------------------------------------------------------
def evaluate_model(model_path, noise_type="add"):
    print(f"\nEvaluating model on TEST set ({noise_type.upper()} noise)...")

    # Data loader — from TEST folder
    loader = make_loader(TEST_DIR, noise_type=noise_type, batch_size=BATCH_SIZE, shuffle=False)

    # Load model
    model = EdgePreservingDenoisingNet(filters_per_channel=8, kernel_size=11).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    psnrs, snrs, maes = [], [], []

    for i, (noisy, clean) in enumerate(tqdm(loader, desc=f"Evaluating {noise_type}")):
        if N_SAMPLES and i >= N_SAMPLES:
            break

        noisy = noisy.to(DEVICE)
        clean = clean.to(DEVICE)

        pred = model(noisy)

        psnrs.append(psnr(clean, pred).item())
        snrs.append(snr(clean, pred).item())
        maes.append(mae(clean, pred).item())

    stats = {
        "PSNR": (np.mean(psnrs), np.std(psnrs)),
        "SNR":  (np.mean(snrs), np.std(snrs)),
        "MAE":  (np.mean(maes), np.std(maes)),
        "n": len(psnrs),
    }

    print(f"\nResults on {stats['n']} TEST images ({noise_type} noise):")
    print(f"  PSNR: {stats['PSNR'][0]:.2f} ± {stats['PSNR'][1]:.2f} dB")
    print(f"  SNR : {stats['SNR'][0]:.2f} ± {stats['SNR'][1]:.2f} dB")
    print(f"  MAE : {stats['MAE'][0]:.4f} ± {stats['MAE'][1]:.4f}")

    return stats


# ------------------------------------------------------------
# 4. MAIN EVALUATION (ADD & MULT)
# ------------------------------------------------------------
def main():
    results = {}

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    add_model_path = "model_add.pt"
    mult_model_path = "model_mult.pt"

    # Check if models exist
    for path in [add_model_path, mult_model_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing model file: {path}")

    results["add"] = evaluate_model(add_model_path, "add")
    results["mult"] = evaluate_model(mult_model_path, "mult")

    print("\n=====================================")
    print("Evaluation complete (TEST SET ONLY)")
    print("=====================================")
    print(f" Additive PSNR:       {results['add']['PSNR'][0]:.2f} dB")
    print(f" Multiplicative PSNR: {results['mult']['PSNR'][0]:.2f} dB")
    print(f" Additive MAE:        {results['add']['MAE'][0]:.4f}")
    print(f" Multiplicative MAE:  {results['mult']['MAE'][0]:.4f}")
    print("=====================================")


# ------------------------------------------------------------
# 5. ENTRY POINT
# ------------------------------------------------------------
if __name__ == "__main__":
    main()
