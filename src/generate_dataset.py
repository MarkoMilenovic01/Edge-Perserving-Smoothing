import os
import math
import random
import csv
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------
# 1. PATHS & CONSTANTS
# ------------------------------------------------------------
OUT_DIR = "synthetic_shapes_dataset"
IMG_SIZE = 256
N_IMAGES = 2500            # number of generated examples
N_EACH_SHAPE = 5           # how many of each shape per image
SEED = 42
SHOW_SAMPLES = 6           # how many examples to visualize
TEST_RATIO = 0.2           # 20% test split

random.seed(SEED)
np.random.seed(SEED)

# Create output directories
for split in ["train", "test"]:
    for sub in ["clean", "noisy_add", "noisy_mult"]:
        os.makedirs(os.path.join(OUT_DIR, split, sub), exist_ok=True)


# ------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------
def rand_color(low=0, high=255):
    """Return a random RGB color."""
    return tuple(int(np.random.randint(low, high)) for _ in range(3))


def clip01(x):
    """Clip array values to [0,1]."""
    return np.clip(x, 0.0, 1.0)


def to_float(img_uint8):
    """Convert uint8 [0,255] → float32 [0,1]."""
    return img_uint8.astype(np.float32) / 255.0


def to_uint8(img_float):
    """Convert float32 [0,1] → uint8 [0,255]."""
    return (clip01(img_float) * 255.0 + 0.5).astype(np.uint8)


def random_point():
    """Return a random (x, y) coordinate within image bounds."""
    return (
        np.random.randint(0, IMG_SIZE),
        np.random.randint(0, IMG_SIZE)
    )


# ------------------------------------------------------------
# 3. SHAPE GENERATORS
# ------------------------------------------------------------
def triangle():
    """Generate a triangle using 3 random points."""
    return np.array([random_point() for _ in range(3)], dtype=np.int32)


def quad():
    """Generate a quadrilateral using 4 random points."""
    return np.array([random_point() for _ in range(4)], dtype=np.int32)


def ellipse_params():
    """Return random ellipse parameters: center, axes, and angle."""
    center = random_point()
    ax1 = np.random.randint(15, 60)
    ax2 = np.random.randint(15, 60)
    angle = np.random.uniform(0, 180)
    return center, (ax1, ax2), angle


def star(img, n_arms=None, center=None, color=None):
    """Draw a star: one center point and 4–5 random arms connected to it."""
    n_arms = n_arms or np.random.choice([4, 5])
    center = center or random_point()
    color = color or rand_color()
    cx, cy = center

    for _ in range(n_arms):
        arm_end = random_point()
        cv2.line(img, (cx, cy), arm_end, color, 2, lineType=cv2.LINE_AA)


# ------------------------------------------------------------
# 4. DRAWING FUNCTION
# ------------------------------------------------------------
def draw_shapes(img):
    """Draw multiple random shapes on an image."""
    for _ in range(N_EACH_SHAPE):
        cv2.fillPoly(img, [triangle()], rand_color(), lineType=cv2.LINE_AA)
    for _ in range(N_EACH_SHAPE):
        cv2.fillPoly(img, [quad()], rand_color(), lineType=cv2.LINE_AA)
    for _ in range(N_EACH_SHAPE):
        c, a, ang = ellipse_params()
        cv2.ellipse(img, c, a, ang, 0, 360, rand_color(), -1, lineType=cv2.LINE_AA)
    for _ in range(N_EACH_SHAPE):
        star(img)


# ------------------------------------------------------------
# 5. NOISE MODELS
# ------------------------------------------------------------
def add_additive_noise(img, sigma):
    """Additive Gaussian noise with mean=0."""
    noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
    return clip01(img + noise)


def add_multiplicative_noise(img, sigma):
    """Multiplicative Gaussian noise with mean=1."""
    mult = np.random.normal(1.0, sigma, img.shape).astype(np.float32)
    return clip01(img * mult)


# ------------------------------------------------------------
# 6. MAIN GENERATION LOOP (with train/test split)
# ------------------------------------------------------------
def main():
    # Split indices into train/test
    indices = np.arange(N_IMAGES)
    train_idx, test_idx = train_test_split(indices, test_size=TEST_RATIO, random_state=SEED)

    meta_path = os.path.join(OUT_DIR, "metadata.csv")
    with open(meta_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "split", "sigma_add", "sigma_mult",
            "bg_r", "bg_g", "bg_b",
            "clean_path", "noisy_add_path", "noisy_mult_path"
        ])

        for i in tqdm(range(N_IMAGES), desc="Generating images"):
            split = "test" if i in test_idx else "train"

            # Background
            bg = rand_color()
            clean = np.full((IMG_SIZE, IMG_SIZE, 3), bg, dtype=np.uint8)

            # Draw shapes
            draw_shapes(clean)

            # Add noise
            clean_f = to_float(clean)
            sigma_add = float(np.random.uniform(0.1, 0.3))
            sigma_mult = float(np.random.uniform(0.1, 0.3))

            noisy_add = to_uint8(add_additive_noise(clean_f, sigma_add))
            noisy_mult = to_uint8(add_multiplicative_noise(clean_f, sigma_mult))

            # Save images
            clean_p = os.path.join(OUT_DIR, split, "clean", f"img_{i:05d}.png")
            add_p = os.path.join(OUT_DIR, split, "noisy_add", f"img_{i:05d}.png")
            mult_p = os.path.join(OUT_DIR, split, "noisy_mult", f"img_{i:05d}.png")

            cv2.imwrite(clean_p, cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))
            cv2.imwrite(add_p, cv2.cvtColor(noisy_add, cv2.COLOR_RGB2BGR))
            cv2.imwrite(mult_p, cv2.cvtColor(noisy_mult, cv2.COLOR_RGB2BGR))

            # Metadata
            writer.writerow([
                i, split, f"{sigma_add:.4f}", f"{sigma_mult:.4f}",
                bg[0], bg[1], bg[2],
                clean_p, add_p, mult_p
            ])

    print(f"\nDone. Files saved in '{OUT_DIR}'")
    show_examples(SHOW_SAMPLES)


# ------------------------------------------------------------
# 7. VISUALIZATION
# ------------------------------------------------------------
def show_examples(n=6):
    """Display a few random sample triplets from both splits."""
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))

    # Randomly sample from train/test
    for r, split in enumerate(["train", "test"]):
        idxs = np.random.choice(int(N_IMAGES * (1 - TEST_RATIO if split == "train" else TEST_RATIO)),
                                size=min(n // 2, N_IMAGES), replace=False)
        for i, idx in enumerate(idxs):
            clean_p = os.path.join(OUT_DIR, split, "clean", f"img_{idx:05d}.png")
            add_p = os.path.join(OUT_DIR, split, "noisy_add", f"img_{idx:05d}.png")
            mult_p = os.path.join(OUT_DIR, split, "noisy_mult", f"img_{idx:05d}.png")

            clean = cv2.cvtColor(cv2.imread(clean_p), cv2.COLOR_BGR2RGB)
            add = cv2.cvtColor(cv2.imread(add_p), cv2.COLOR_BGR2RGB)
            mult = cv2.cvtColor(cv2.imread(mult_p), cv2.COLOR_BGR2RGB)

            axes[i, 0].imshow(clean); axes[i, 0].set_title(f"{split} - Clean"); axes[i, 0].axis("off")
            axes[i, 1].imshow(add);   axes[i, 1].set_title("Additive Noise");   axes[i, 1].axis("off")
            axes[i, 2].imshow(mult);  axes[i, 2].set_title("Multiplicative");   axes[i, 2].axis("off")

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 8. ENTRY POINT
# ------------------------------------------------------------
if __name__ == "__main__":
    main()
