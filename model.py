import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Three-block VGG-style CNN for CIFAR-10: stacked 3x3 convs (wider channels,
# more depth) instead of SimpleNet's two 5x5 convs, and global average
# pooling instead of a flatten + two large FC layers. Shapes/params/receptive
# field derived by hand before implementation -- see notes/debt.md exp/07 entry.
class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1, bias=False)   # bias redundant: BatchNorm follows
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d(1)  # collapses each channel's HxW to a single value -- replaces flatten + large FC head
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 3x32x32 -> 32x32x32 -> 32x16x16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 32x16x16 -> 64x16x16 -> 64x8x8
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # 64x8x8 -> 128x8x8 -> 128x4x4
        x = self.gap(x)                                  # 128x4x4 -> 128x1x1
        x = rearrange(x, 'b c h w -> b (c h w)')          # 128x1x1 -> 128
        x = self.fc(x)
        return x
