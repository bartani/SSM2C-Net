from tqdm import tqdm
import torch
from torch.amp import autocast
import torch.nn.functional as F
from disc_train import train_one_epoch_disc

def train_one_epoch(
    E_a, E_m, dec,
    D_mri, opt_mri, scaler_mri, D_ct, opt_ct, scaler_ct,
    train_loader,
    optimizer,
    scaler,
    device,
    USE_AMP,
    GRADIENT_CLIP,
    l1,
    bce,
    ce,
    rec_LAMBDA,
    cd_LAMBDA,
    rep_LAMBDA,
    cls_LAMBDA,
):

    E_a.train(); E_m.train(); dec.train(); D_mri.train(); D_ct.train()
    loop = tqdm(train_loader, leave=True)

    running_loss = 0.0

    for idx, (mri, ct) in enumerate(loop):
        mri, ct = mri.to(device, non_blocking=True), ct.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", enabled=USE_AMP):
            a_mri = E_a(mri); a_ct = E_a(ct)
            t_mri, logit_mri = E_m(mri); t_ct, logit_ct = E_m(ct)

            rec_mri = dec(a_mri, t_mri); rec_ct = dec(a_ct, t_ct)
            fake_ct = dec(a_mri, t_ct); fake_mri = dec(a_ct, t_mri)

            L_rec = (l1(rec_mri, mri) + l1(rec_ct, ct))/2
            L_cls = ce(logit_mri, logit_ct)

            t_fake_ct, _ = E_m(fake_ct); t_fake_mri, _ = E_m(fake_mri)
            L_rep = (
                l1(E_a(fake_ct), a_mri)
                + l1(E_a(fake_mri), a_ct)
                + l1(t_fake_ct, t_ct)
                + l1(t_fake_mri, t_mri)
            )

            D_real_mri = D_mri(mri, fake_mri)
            D_real_ct = D_ct(ct, fake_ct)
            L_adv = (bce(D_real_mri, torch.ones_like(D_real_mri)) + bce(D_real_ct, torch.ones_like(D_real_ct)))/2
            loss = rec_LAMBDA*L_rec + cls_LAMBDA*L_cls + rep_LAMBDA*L_rep + cd_LAMBDA*L_adv
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(E_a.parameters())
            +list(E_m.parameters())
            +list(dec.parameters()),
            max_norm=GRADIENT_CLIP
        )

        scaler.step(optimizer)
        scaler.update()

        # train both discriminator
        disc_mri_loss = train_one_epoch_disc(
            model=D_mri,
            optimizer=opt_mri,
            scaler=scaler_mri,
            based_image=mri,
            real_image=mri,
            fake_image=fake_mri,
            device=device,
            USE_AMP=USE_AMP,
            GRADIENT_CLIP=GRADIENT_CLIP,
            bce=bce
        )
        disc_ct_loss = train_one_epoch_disc(
            model=D_ct,
            optimizer=opt_ct,
            scaler=scaler_ct,
            based_image=ct,
            real_image=ct,
            fake_image=fake_ct,
            device=device,
            USE_AMP=USE_AMP,
            GRADIENT_CLIP=GRADIENT_CLIP,
            bce=bce
        )

        


        loop.set_postfix(
            disc_mri=disc_mri_loss.item(),
            disc_ct=disc_ct_loss.item(),
            loss=loss.item(),
        )

        running_loss += loss.item()
    epoch_loss = running_loss /idx

    return epoch_loss