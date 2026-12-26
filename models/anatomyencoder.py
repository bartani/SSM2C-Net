import torch
import torch.nn as nn
from block import ConvBlock, Down


class AnatomyEncoder(nn.Module):
    """U-Net style encoder returning multi-scale spatial features (skips)."""
    def __init__(self, in_ch=1, base_ch=32, n_down=4):
        super().__init__()
        self.initial = ConvBlock(in_ch, base_ch, kernel=3, stride=1, padding=1, activation="relu")
        ch = base_ch
        self.downs = nn.ModuleList()
        for _ in range(n_down):
            self.downs.append(Down(ch, ch * 2))
            ch *= 2
        self.bottleneck = ConvBlock(ch, ch, kernel=3, stride=1, padding=1, activation="relu")
    def forward(self, x):
        x = self.initial(x)
        for d in self.downs:
            x = d(x)
        x = self.bottleneck(x)
        return x