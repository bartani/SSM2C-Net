from tqdm import tqdm
import torch
from disc import train_disc
import numpy as np

def train(gen, opt_gen, disc, opt_disc, cdt, loader, l1, bce, ssim, teacher, epoch, DEVICE, L1_LAMBDA, lambda_teacher, lambda_cons, lambda_disc, num_epoch):
    loop = tqdm(loader, leave=True)
    for idx, (P_mri, P_ct, U_mri, U_ct, augmented) in enumerate(loop):
        P_mri, P_ct = P_mri.to(DEVICE), P_ct.to(DEVICE)
        U_mri, U_ct = U_mri.to(DEVICE), U_ct.to(DEVICE)

        p_fake = gen(P_mri)
        u_fake = gen(U_mri)

        disc, opt_disc, disc_loss = train_disc(disc, opt_disc, P_mri, p_fake, P_ct, bce)

        # supervised branch
        D_fake = disc(P_mri, p_fake)
        L_adv = bce(D_fake, torch.ones_like(D_fake))
        L_sup = l1(p_fake, P_ct)*L1_LAMBDA + ssim(p_fake, P_ct) + L_adv

        # unsupervised branch
        _D_fake = disc(U_mri, u_fake)
        L_disc = bce(_D_fake, torch.ones_like(_D_fake))

        with torch.no_grad():
            ana_feak, logits, _ = cdt(u_fake)
            ana_mri, _, _ = cdt(U_mri)
        L_teacher = teacher(ana_feak, ana_mri, logits)

        L_con = 0
        for aug in augmented:
            aug = aug.to(DEVICE)
            fake_aug = gen(aug)
            L_con += l1(u_fake, fake_aug)
        L_con = L_con/len(augmented)
        
        L_unsup = lambda_teacher*L_teacher + lambda_disc*L_disc + lambda_cons*L_con


        # calculate total loss
        lambda_e = 0.5
        if epoch<num_epoch/2:
            lambda_e = 0.5 + 0.25*(1+np.cos(np.pi * epoch/num_epoch))
        total = lambda_e*L_sup + (1-lambda_e)*L_unsup


        opt_gen.zero_grad(); total.backward(); opt_gen.step()

        loop.set_postfix(
            disc=disc_loss.item(),
            sup=L_sup.item(),
            unsup=L_unsup.item(),
            Total=total.item(),
            epoch=epoch,
        )

    return gen, opt_gen, disc, opt_disc