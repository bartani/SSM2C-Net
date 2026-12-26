import torch
import torch.nn as nn
from block import ConvBlock, Down

class ModalityEncoder(nn.Module):
    """Conv -> GAP -> latent z. Also returns logits for modality classification."""
    def __init__(self, in_ch=1, base_ch=32, latent_dim=512):
        super().__init__()
        self.conv1 = ConvBlock(in_ch, base_ch, kernel=7, stride=1, padding=3)
        self.conv2 = Down(base_ch, base_ch * 2)
        self.conv3 = Down(base_ch * 2, base_ch * 4)
        self.conv4 = Down(base_ch * 4, base_ch * 8)
        self.conv5 = Down(base_ch * 8, base_ch * 16)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(latent_dim, 2)  # MRI vs CT
    def forward(self, x, with_kld=False):
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x); x = self.conv4(x); x = self.conv5(x)
        z = self.gap(x).view(x.shape[0], -1)
        logits = self.classifier(z)
        return z, logits