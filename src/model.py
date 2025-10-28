"""

Structure mirrors the TensorFlow version:
  - ResNetBlock          → Conv3×3 → BN → ReLU → Conv3×3 → BN + skip → ReLU
  - FilteringBranch      → per-channel Conv2D filters (11×11)
  - ClassificationBranch → 3× ResNet blocks + softmax weights (8 classes)
  - EdgePreservingDenoisingNet → weighted sum of filtered outputs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F



# ResNet block with Conv BatchNorm ReLU Conv BatchNorm + skip connection with Conv 1x1
# I have read something about the BatchNormalization that it isnt always a good idea for image denoising tasks.
# Therefore, I added an option to disable it (use_bn=False)
class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_bn=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()

        # Initially, the ResNet block didnt have Conv1x1 as i used Initial projection Conv layer to project from 3 to 32 channels.
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        skip = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + skip)
        return out


# FilteringBranch: learns 8 different filters for each color channel and applies them independently,
# producing multiple filtered versions of the image for later combination.
class FilteringBranch(nn.Module):
    def __init__(self, filters_per_channel=8, kernel_size=11):
        super().__init__()
        pad = kernel_size // 2
        self.conv_r = nn.Conv2d(1, filters_per_channel, kernel_size, padding=pad)
        self.conv_g = nn.Conv2d(1, filters_per_channel, kernel_size, padding=pad)
        self.conv_b = nn.Conv2d(1, filters_per_channel, kernel_size, padding=pad)

    def forward(self, x):
        # Split color channels: (B,1,H,W)
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        # Apply per-channel filters → (B,8,H,W)
        r_f = self.conv_r(r)
        g_f = self.conv_g(g)
        b_f = self.conv_b(b)

        # Stack to (B,3,8,H,W)
        out = torch.stack([r_f, g_f, b_f], dim=1)
        return out


# ClassificationBranch: uses 3 ResNet blocks to learn pixel-wise weights for 8 filters,
# deciding which filter from the FilteringBranch should be applied at each pixel.
class ClassificationBranch(nn.Module):
    def __init__(self, num_classes=8, channels=32):
        super().__init__()

        # Initial projection
        self.proj = nn.Conv2d(3, channels, 3, padding=1)
        # The model was already trained with Initial projection Cov instead of having Conv1x1 in ResNet blocks 
        self.block1 = ResNetBlock(channels, channels)
        self.block2 = ResNetBlock(channels, channels)
        self.block3 = ResNetBlock(channels, channels)
        self.head = nn.Conv2d(channels, num_classes, 3, padding=1)

    def forward(self, x):
        x = self.proj(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        logits = self.head(x)
        weights = F.softmax(logits, dim=1)
        return weights  # (B,K,H,W)


# EdgePreservingDenoisingNet: combines filtered images using pixel-wise weights
# to create a clean RGB output while keeping edges sharp.
class EdgePreservingDenoisingNet(nn.Module):
    """Filtering branch × Classification weights → pixel-wise weighted sum."""
    def __init__(self, filters_per_channel=8, kernel_size=11):
        super().__init__()
        self.filter_branch = FilteringBranch(filters_per_channel, kernel_size)
        self.class_branch = ClassificationBranch(num_classes=filters_per_channel)

    def forward(self, x):
        # Filtering: (B,3,K,H,W)
        filtered = self.filter_branch(x)
        # Weights:   (B,K,H,W)
        weights = self.class_branch(x)
        # Inser a dimension at channel position
        # Broadcast weights to channels: (B,1,K,H,W)
        weights_exp = weights.unsqueeze(1)
        # Weighted sum across filters: (B,3,H,W)
        out = (filtered * weights_exp).sum(dim=2)
        return out


# ------------------------------------------------------------
#  Quick test
# ------------------------------------------------------------
if __name__ == "__main__":
    model = EdgePreservingDenoisingNet(filters_per_channel=8, kernel_size=11)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print("Input :", x.shape)
    print("Output:", y.shape)
