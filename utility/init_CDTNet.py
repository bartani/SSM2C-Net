
from models.CDTNet import CDTNet
import torch.optim as optim
import torch
from ckp import load_checkpoint

def initialize_CTNet(DEVICE, LEARNING_RATE, load_checkpoints, path):
    model = CDTNet().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999),)
    if load_checkpoints:
        load_checkpoint(path, model, opt, LEARNING_RATE, DEVICE)

    return model, opt