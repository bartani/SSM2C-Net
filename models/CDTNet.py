import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from anatomy import Anatomy_Encoder
from modality import Modality_Encoder

class CDTNet(nn.Module):
    def __init__(self, in_channels=1, features=64, num_classes=1):
        super().__init__()

        self.anatomy = Anatomy_Encoder(in_channels=in_channels, features=features)
        self.modality = Modality_Encoder(in_channels=in_channels, features=features, num_classes=num_classes)

    def forward(self, x):
        ana_x = self.anatomy(x)
        
        logits_x, mode_l = self.modality(x)
        return ana_x, logits_x, mode_l


def test():
    x = torch.randn((8, 1, 256, 256))
    model = CDTNet(in_channels=1, features=64)
    ana_x, logits_x, mode_l = model(x)
    print(ana_x.shape, logits_x.shape, mode_l.shape)


if __name__ == "__main__":
    test()
