from tqdm import tqdm
import torch
from torch.amp import autocast
import math
from disc_train import train_one_epoch_disc
import torch.nn.functional as F

def add_noise_to_images(x, mean=0, std=0.01):
    noise = torch.randn_like(x) * std + mean
    return x + noise

def train_one_epoch(
    gen, optimizer, scaler,
    disc, opt_disc, scaler_disc,
    paired_loader, unpaired_loader,
    device, USE_AMP, GRADIENT_CLIP, epoch, num_epoch, l1_lambda,
    l1_mask, lp, bce, l1,
    mask_net, E_a, E_m,
    dis_LAMBDA,
    adv_LAMBDA,
    mask_LAMBDA,
    cons_LAMBDA,
    num_agumentation
    
):

    gen.train()
    disc.train()
    mask_net.eval(); E_a.eval(), E_m.eval()
    
    paired_iter = iter(paired_loader)
    unpaired_iter = iter(unpaired_loader)
    num_iterations = max(len(paired_loader), len(unpaired_loader))
    loop = tqdm(range(num_iterations), leave=True, desc=f"Epoch {epoch+1}/{num_epoch}")
    for iteration in loop:
        # Paired data
        try:
            mri, ct, mask = next(paired_iter)
        except StopIteration:
            paired_iter = iter(paired_loader)
            mri, ct, mask = next(paired_iter)

        # Unpaired data
        try:
            x, y = next(unpaired_iter)
        except StopIteration:
            unpaired_iter = iter(unpaired_loader)
            x, y = next(unpaired_iter)

        mri, ct, mask = mri.to(device, non_blocking=True), ct.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # train discriminator
        # opt_disc.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", enabled=USE_AMP):
            fake = gen(mri)
            fake_x = gen(x)
            

        
        disc_loss = train_one_epoch_disc(
            model=disc,
            optimizer=opt_disc,
            scaler=scaler_disc,
            based_image=mri,
            real_image=ct,
            fake_image=fake,
            device=device,
            USE_AMP=USE_AMP,
            GRADIENT_CLIP=GRADIENT_CLIP,
            bce=bce
        )

        # train generator
        lambda_e = 0.5
        if epoch < num_epoch//2 :
            lambda_e = 0.5 + (0.5*math.cos((math.pi*epoch)/num_epoch))

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", enabled=USE_AMP):
            d_real = disc(mri, fake)
            # calculate supervised objectives
            sup_loss = (
                l1_lambda*l1_mask(fake, ct, mask)
                + lp(fake, ct)
                + bce(d_real, torch.ones_like(d_real))
            )


            # calculate unsupervised objectives          
            
            L_mask = l1(mask_net(fake_x), mask_net(x))
            L_dis = (l1(E_a(fake_x), E_a(x)) + l1(E_m(fake_x)[0], E_m(y)[0]))/2

            d_real_x = disc(x, fake_x)
            L_adv = bce(d_real_x, torch.ones_like(d_real_x))

            unsup_loss = dis_LAMBDA*L_dis + mask_LAMBDA*L_mask + adv_LAMBDA*L_adv

            L_cons = 0
            for aug in range(num_agumentation):
                L_cons += l1(fake_x, gen(add_noise_to_images(x=x)))
            L_cons = L_cons/num_agumentation


            loss = lambda_e*sup_loss + (1-lambda_e)*unsup_loss + cons_LAMBDA*L_cons

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=GRADIENT_CLIP)
        scaler.step(optimizer)
        scaler.update()

        loop.set_postfix(
            disc=disc_loss.item(),
            sup=sup_loss.item(),
            unsup=unsup_loss.item(),
            gen = loss.item(),
        )
        running_loss += loss.item()
    epoch_loss = running_loss/num_iterations

    return epoch_loss
