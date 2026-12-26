from models.mask import mask
import torch.optim as optim


def init_mask(DEVICE, LEARNING_RATE):
    model = mask(in_channels=1, features=64).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999),)
    return model, opt