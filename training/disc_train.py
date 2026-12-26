from tqdm import tqdm
import torch
from torch.amp import autocast
import torch.nn.functional as F

def train_one_epoch_disc(
    model,
    optimizer,
    scaler,
    based_image,
    real_image,
    fake_image,
    device,
    USE_AMP,
    GRADIENT_CLIP,
    bce
):

    # train discriminator
    optimizer.zero_grad(set_to_none=True)
    with autocast(device_type="cuda", enabled=USE_AMP):
        d_real = model(based_image, real_image)
        d_fake = model(based_image, fake_image.detach())
        real_loss = bce(d_real, torch.ones_like(d_real))
        fake_loss = bce(d_fake, torch.zeros_like(d_fake))
        disc_loss = (real_loss+fake_loss)/2

    scaler.scale(disc_loss).backward()
    scaler.unscale_(optimizer)

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP)
    scaler.step(optimizer)
    scaler.update()
    

    return disc_loss