import torch

if torch.cuda.is_available():
    print("✅ CUDA is available!")
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
else:
    print("❌ CUDA not detected — running on CPU.")
