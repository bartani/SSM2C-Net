import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from block import Block

class Anatomy_Encoder(nn.Module):
    def __init__(self, in_channels=1, features=64):
        super().__init__()
        self.initial_down = Block(in_channels, features, down=True, act="relu", use_dropout=False)

        self.down1 = Block(features, features * 2, down=True, act="relu", use_dropout=False)
        self.down2 = Block(
            features * 2, features * 4, down=True, act="relu", use_dropout=False
        )
        self.down3 = Block(
            features * 4, features * 8, down=True, act="relu", use_dropout=False
        )

    def forward(self, x):
        x = self.initial_down(x)
        x = self.down1(x)
        x = self.down2(x)
        return self.down3(x)


def test():
    x = torch.randn((8, 1, 256, 256))
    model = Anatomy_Encoder(in_channels=1, features=64)
    preds = model(x)
    print(preds.shape)


if __name__ == "__main__":
    test()
