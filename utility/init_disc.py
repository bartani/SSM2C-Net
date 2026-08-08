from models.discriminator import Discriminator
import torch.optim as optim
import torch
from ckp import load_checkpoint


def initialize_Discriminator(DEVICE, LEARNING_RATE, load_checkpoints, path):
    model = Discriminator(in_channels=1).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999),)
    if load_checkpoints:
        load_checkpoint(path, model, opt, LEARNING_RATE)

    return model, opt