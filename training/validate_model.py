import torch
import torch.nn.functional as F

import numpy as np


@torch.no_grad()
def validate(
        gen,
        val_loader,
        device
    ):
    gen.eval()
    validation_loss = 0.0

    mri, ct = next(iter(val_loader))
    mri = mri.to(device, non_blocking=True)
    ct = ct.to(device, non_blocking=True)

    with torch.no_grad():
        fake = gen(mri)
    
    validation_loss = F.l1_loss(fake, ct)
    gen.train()
    return validation_loss

