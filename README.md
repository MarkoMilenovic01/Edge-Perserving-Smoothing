# 🧼 Edge-Preserving Image Denoising (PyTorch)

This project implements an **edge-preserving image denoising neural network** trained on a **synthetic dataset** with **additive** and **multiplicative Gaussian noise**.

The goal is to remove noise **without oversmoothing edges or fine structures**, using a **learned filter-bank** combined with **pixel-wise adaptive weighting**.

The repository contains:

* synthetic dataset generation
* a custom CNN denoising architecture
* training and evaluation pipelines
* quantitative metrics (PSNR, SNR, MAE)
* qualitative results on synthetic and real images

---

## 📂 Repository Structure

```
.
├── src/
│   ├── generate_dataset.py     # Synthetic dataset generation
│   ├── dataset_loader.py       # PyTorch Dataset & DataLoader
│   ├── model.py                # Edge-Preserving Denoising Network
│   ├── train.py                # Training script
│   ├── evaluation.py           # Quantitative evaluation (PSNR, SNR, MAE)
│   ├── test_real_image.py      # Denoising on real images
│   └── visualization.py        # Visual results & learned filters
│
├── outputs/
│   ├── additive/               # Denoised images (additive noise)
│   ├── multiplicative/         # Denoised images (multiplicative noise)
│   └── real_images/            # Results on real photographs
│
├── model_add.pt                # Trained model (additive noise)
├── model_mult.pt               # Trained model (multiplicative noise)
├── training_loss_curves.png    # Training loss curves
├── requirements.txt
└── README.md
```

---

## 🧠 Model Overview

### Architecture Concept

The network consists of **two cooperating branches**:

### 🔹 Filtering Branch

* Learns **K = 8 spatial filters per color channel**
* Uses **large 11×11 kernels** to capture context
* Produces multiple filtered versions of the input image

### 🔹 Classification Branch

* Residual CNN (ResNet-style blocks)
* Predicts **pixel-wise softmax weights**
* Selects which filter dominates at each pixel

### 🔹 Final Output

A **pixel-wise weighted sum** of filtered images:

[
\hat{x}(p) = \sum_{k=1}^{K} w_k(p) \cdot F_k(x)(p)
]

This enables **adaptive, edge-aware denoising**, instead of uniform smoothing.

---

## 🧪 Synthetic Dataset

The dataset is procedurally generated and includes:

* random geometric shapes (triangles, quads, ellipses, stars)
* random colors and backgrounds
* two noise models:

  * **Additive Gaussian noise**
  * **Multiplicative Gaussian noise**

**Dataset properties**

* Image size: **256 × 256**
* RGB images
* Automatic **train / test split**
* Metadata saved for reproducibility

---

## 🚀 How to Run

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

### 2️⃣ Generate dataset

```bash
python src/generate_dataset.py
```

Creates the synthetic dataset with clean and noisy image pairs.

---

### 3️⃣ Train the models

```bash
python src/train.py
```

Trains two separate models:

* `model_add.pt`  → additive noise
* `model_mult.pt` → multiplicative noise

---

### 4️⃣ Evaluate on test set

```bash
python src/evaluation.py
```

Reports:

* **PSNR**
* **SNR**
* **MAE**

---

### 5️⃣ Test on real images

```bash
python src/test_real_image.py
```

Applies both denoising models to real photographs with synthetic noise.

---

## 📊 Training Curves

### Training Loss (MSE)

![Training Loss](training_loss_curves.png)

Both models show stable convergence during training.

---

## 🖼️ Denoising Results

### 🔹 Additive Noise (Examples)

![Additive](outputs/additive/denoised_1008.png)
![Additive](outputs/additive/denoised_1011.png)
![Additive](outputs/additive/denoised_1023.png)

---

### 🔹 Multiplicative Noise (Examples)

![Multiplicative](outputs/multiplicative/denoised_1097.png)
![Multiplicative](outputs/multiplicative/denoised_1336.png)
![Multiplicative](outputs/multiplicative/denoised_151.png)

---

### 🔹 Real Image Denoising

Results on real photographs are saved in:

```
outputs/real_images/
├── city_add.png
├── city_mult.png
├── nature_add.png
├── nature_mult.png
├── person_add.png
└── person_mult.png
```

The models preserve edges while reducing noise, even outside the synthetic domain.

---

## 📈 Quantitative Metrics

Evaluation is performed **only on the test set**, reporting:

* PSNR (Peak Signal-to-Noise Ratio)
* SNR (Signal-to-Noise Ratio)
* MAE (Mean Absolute Error)

Both models consistently outperform the noisy inputs.

---

## 🎯 Key Learning Outcomes

* Synthetic dataset design for supervised denoising
* Understanding additive vs multiplicative noise
* Edge-preserving filtering with learned kernels
* Pixel-wise adaptive filter selection
* Proper quantitative and qualitative evaluation
* Generalization from synthetic to real images

---

## 🛠️ Technologies Used

* Python
* PyTorch
* OpenCV
* NumPy
* Matplotlib
* scikit-learn

---

## 📌 Notes

* Designed for **educational and research purposes**
* Architecture emphasizes **interpretability** and **edge preservation**
* Easily extendable to perceptual losses, deeper networks, or real-world noise models

---

⭐ If you find this project useful, feel free to star the repository.
