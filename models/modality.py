import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from block import Block

import torch.nn.functional as F

class Modality_Encoder(nn.Module):
    def __init__(self, in_channels=1, features=64, num_classes=1):
        super().__init__()
        self.initial_down = Block(in_channels, features, down=True, act="relu", use_dropout=False)

        self.down1 = Block(features, features * 2, down=True, act="relu", use_dropout=False)
        self.down2 = Block(
            features * 2, features * 4, down=True, act="relu", use_dropout=False
        )
        self.down3 = Block(
            features * 4, features * 8, down=True, act="relu", use_dropout=False
        )
        self.pooling = nn.AdaptiveAvgPool2d((2, 2))
        self.Flatten = nn.Flatten()
        self.FC = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.initial_down(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        logits = self.pooling(x)
        logits = self.Flatten(logits)
        logits = self.FC(logits)
        
        return torch.nn.functional.sigmoid(logits), x


def test():
    x = torch.randn((8, 1, 256, 256))
    model = Modality_Encoder(in_channels=1, features=64)
    logits, feat_x = model(x)
    print(logits.shape, x.shape)

    print(feat_x.min(), feat_x.max())
    feat_x = F.normalize(feat_x, dim=1)
    print(feat_x.min(), feat_x.max())



if __name__ == "__main__":
    test()
