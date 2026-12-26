from models.discriminator import Discriminator
import torch.optim as optim


def init_discriminator(DEVICE, LEARNING_RATE):
    model = Discriminator().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999),)

    return model, opt