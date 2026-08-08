from tqdm import tqdm
import torch


def train(model, opt, loader, L_ana, L_mod, L_orth, lambda_ana, lambda_mod, lambda_orth, epoch, DEVICE):
    loop = tqdm(loader, leave=True)
    for idx, (mri, ct) in enumerate(loop):
        mri, ct = mri.to(DEVICE), ct.to(DEVICE)

        ana_m, logits_m, feat_m = model(mri)
        ana_c, logits_c, feat_c = model(ct)
        
        # loss Anatomy
        L_a = L_ana(ana_m, ana_c)

        # Loss mod
        label_m = torch.zeros_like(logits_m, device=DEVICE)
        label_c = torch.ones_like(logits_c, device=DEVICE)
        L_m = L_mod(logits_m, label_m) + L_mod(logits_c, label_c)

        # Loss orth
        L_o = L_orth(ana_m, feat_m) + L_orth(ana_c, feat_c)

        loss_CDT = lambda_ana*L_a + lambda_mod*L_m + lambda_orth*L_o

        opt.zero_grad(); loss_CDT.backward(); opt.step()


        loop.set_postfix(
            ana=L_a.item(),
            mod=L_m.item(),
            orth=L_o.item(),
            Total=loss_CDT.item(),
            epoch=epoch,
        )
    return model, opt