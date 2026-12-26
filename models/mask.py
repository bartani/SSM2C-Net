

import torch
import torch.nn as nn
from block import CNNBlock


class mask(nn.Module):
    def __init__(self, in_channels=1, features=64):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(
                in_channels,
                features,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode="reflect",
            ),
            nn.LeakyReLU(0.2),
        )
        self.layer1 = CNNBlock(features, features*2)
        self.final_layer = nn.Sequential(
            nn.Conv2d(features*2, 1, 3, 1, 1, padding_mode="reflect"),
            nn.Sigmoid()
        )


    def forward(self, x):
        x = self.initial(x)
        x = self.layer1(x)
        x = self.final_layer(x)
        return x
