from tqdm import tqdm
import torch
from torch.amp import autocast
import torch.nn.functional as F

def train_one_epoch(
    model,
    train_loader,
    optimizer,
    scaler,
    device,
    USE_AMP,
    GRADIENT_CLIP
):

    model.train()
    loop = tqdm(train_loader, leave=True)

    running_loss = 0.0

    for idx, (mri, ct, mask) in enumerate(loop):
        mri, ct, mask = mri.to(device, non_blocking=True), ct.to(device, non_blocking=True), mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", enabled=USE_AMP):
            msk_mri = model(mri)
            msk_ct = model(ct)
            loss = F.binary_cross_entropy_with_logits(msk_mri, mask) + F.binary_cross_entropy_with_logits(msk_ct, mask)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP)
        scaler.step(optimizer)
        scaler.update()

        loop.set_postfix(
            loss=loss.item(),
        )

        running_loss += loss.item()
    epoch_loss = running_loss /idx

    return epoch_loss