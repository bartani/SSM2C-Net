from models.generator import Generator
import torch.optim as optim


def init_generator(DEVICE, LEARNING_RATE):
    model = Generator().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999),)

    return model, opt