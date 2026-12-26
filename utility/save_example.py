import torch
from torchvision.utils import save_image


def save_some_mask(model, loader, epoch, device, path):
    mri, ct, mask = next(iter(loader))
    mri, ct, mask = mri.to(device, non_blocking=True), ct.to(device, non_blocking=True), mask.to(device, non_blocking=True)

    model.eval()

    with torch.no_grad():
        msk_mri= model(mri)
        ct_mri= model(ct)

        concat_cover = torch.cat((mri*.5+.5, ct*.5+.5, mask, msk_mri, ct_mri), 2)

        save_image(concat_cover, f"{path}/mask_{epoch}.png")

    model.train()

def save_some_gen(model, loader, epoch, device, path):
    mri, ct = next(iter(loader))
    mri, ct = mri.to(device, non_blocking=True), ct.to(device, non_blocking=True)

    model.eval()

    with torch.no_grad():
        fake= model(mri)

        concat_cover = torch.cat((mri*.5+.5, ct*.5+.5, fake*.5+.5), 2)

        save_image(concat_cover, f"{path}/gen_{epoch}.png")

    model.train()