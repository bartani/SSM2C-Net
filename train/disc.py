import torch


def train_disc(disc, opt, mri, fake, ct, bce):

    D_real = disc(mri, ct)
    D_real_loss = bce(D_real, torch.ones_like(D_real))
    D_fake = disc(mri, fake.detach())
    D_fake_loss = bce(D_fake, torch.zeros_like(D_fake))

    loss = (D_real_loss + D_fake_loss) / 2

    opt.zero_grad(); loss.backward(); opt.step() 
    
    return disc, opt, loss