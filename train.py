import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


import sys
sys.path.append('dataset')
sys.path.append('models')
sys.path.append('utility')
sys.path.append('training')

import config
from dataset.myloader import train_paired_loader, train_unpaired_loader, valid_loader
from utility.init_generator import init_generator
from utility.init_discriminator import init_discriminator
from utility.init_mask import init_mask
from utility.init_dis import init_dis
from utility.save_checkpoint import save_checkpoint
from utility.load_checkpoint import load_checkpoint
from training.generator import train_one_epoch
from utility.save_example import save_some_gen
from training.validate_model import validate

from losses.bce import BCE
from losses.l1_mask import L1_mask
from losses.perceptual import Perceptual
from losses.l1 import L1

from torch.amp import autocast, GradScaler

def train(
    gen, optimizer, scaler,
    disc, opt_disc, scaler_disc,
    paired_loader, unpaired_loader,
    device, USE_AMP, GRADIENT_CLIP, start_epoch,
    l1_mask, lp, bce, l1,
    mask, E_a, E_m,
    val_loader
):
    best_val_loss = float("inf")
    train_losses = []
    valid_losses = []

    print()
    print("=" * 60)
    print("Conditional DDPM Training")
    print("=" * 60)
    print(f"Device:          {config.DEVICE}")
    print(f"Learning rate:   {config.LEARNING_RATE}")
    print(f"Epochs:          {config.NUM_EPOCHS}")
    print(f"Start epoch from:{start_epoch}")
    print(f"AMP:             {config.USE_AMP}")
    print("=" * 60)
    print()

    for epoch in range(start_epoch, config.NUM_EPOCHS):

        train_loss = train_one_epoch(
            gen=gen, optimizer=optimizer, scaler=scaler,
            disc=disc, opt_disc=opt_disc, scaler_disc=scaler_disc,
            paired_loader=paired_loader, unpaired_loader=unpaired_loader,
            device=device, USE_AMP=USE_AMP, GRADIENT_CLIP=GRADIENT_CLIP, epoch=start_epoch, 
            num_epoch=config.NUM_EPOCHS, l1_lambda=config.L1_LAMBDA,
            l1_mask=l1_mask, lp=lp, bce=bce, l1=l1,
            mask_net=mask, E_a=E_a, E_m=E_m,
            dis_LAMBDA = config.dis_LAMBDA,
            adv_LAMBDA = config.adv_LAMBDA,
            mask_LAMBDA = config.mask_LAMBDA,
            cons_LAMBDA = config.cons_LAMBDA,
            num_agumentation=config.num_agumentation
        )
        # ----------------------------------------------------
        val_loss = validate(gen=gen, val_loader=val_loader, device=device)
        # ----------------------------------------------------


        # ----------------------------------------------------
        # Store losses
        # ----------------------------------------------------

        train_losses.append(
            train_loss
        )
        valid_losses.append(
            val_loss
        )

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print()
        print(
            f"Train Loss: {train_loss:.6f}"
        )

        print(
            f"Val Loss:   {val_loss:.6f}"
        )

        # ----------------------------------------------------
        # Save latest checkpoint
        # ----------------------------------------------------

        save_checkpoint(
            epoch=epoch + 1,
            model=gen,
            optimizer=optimizer,
            scaler=scaler,
            path=config.LATEST_GEN_PATH
        )
        save_checkpoint(
            epoch=epoch + 1,
            model=disc,
            optimizer=opt_disc,
            scaler=scaler_disc,
            path=config.LATEST_DISC_PATH
        )

        
        if val_loss < best_val_loss:
        
            best_val_loss = val_loss
        
            save_checkpoint(
                epoch=epoch + 1,
                model=gen,
                optimizer=optimizer,
                scaler=scaler,
                train_loss=train_loss,
                val_loss=val_loss,
                path=config.BEST_GEN_PATH
            )
        
            print(
                f"✓ Best model saved "
                f"(Val Loss: {val_loss:.6f})"
            )

        # ----------------------------------------------------
        # Periodic checkpoint
        # ----------------------------------------------------

        if (epoch + 1) % config.SAVE_EVERY == 0:

            save_some_gen(model=gen, loader=val_loader, epoch=epoch + 1, device=config.DEVICE, path=config.GEN_DIR)

            print(
                f"✓ Some eamples are saved: {config.GEN_DIR}"
            )




    return train_losses

def initialize_dis():
    E_a, E_m, _, opt = init_dis(DEVICE=config.DEVICE, LEARNING_RATE=config.LEARNING_RATE)
    scaler = GradScaler("cuda", enabled=config.USE_AMP)  
    E_a, _, _, _ = load_checkpoint(config.LATEST_Anatomy_PATH, E_a, opt, scaler, config.DEVICE)
    E_m, _, _, _ = load_checkpoint(config.LATEST_modelity_PATH, E_m, opt, scaler, config.DEVICE)

    return E_a, E_m


def initialize_mask():
    model, opt = init_mask(DEVICE=config.DEVICE, LEARNING_RATE=config.LEARNING_RATE)
    scaler = GradScaler("cuda", enabled=config.USE_AMP)  
    model, _, _, _ = load_checkpoint(config.LATEST_MASK_PATH, model, opt, scaler, config.DEVICE)
    # model.eval()
    return model

def main():
    paired_loader = train_paired_loader()
    unpaired_loader = train_unpaired_loader()
    val_loader = valid_loader()
    
    mask = initialize_mask()
    E_a, E_m = initialize_dis()

    gen, optimizer = init_generator(DEVICE=config.DEVICE, LEARNING_RATE=config.LEARNING_RATE)
    disc, opt_disc = init_discriminator(DEVICE=config.DEVICE, LEARNING_RATE=config.LEARNING_RATE)    
    scaler = GradScaler("cuda", enabled=config.USE_AMP)  
    scaler_disc = GradScaler("cuda", enabled=config.USE_AMP)  
    epoch = 0  
    if config.load_gen_checkpoint:
        gen, optimizer, scaler, epoch = load_checkpoint(config.LATEST_GEN_PATH, gen, optimizer, scaler, config.DEVICE)
        disc, opt_disc, scaler_disc, _ = load_checkpoint(config.LATEST_DISC_PATH, disc, opt_disc, scaler_disc, config.DEVICE)

    l1_mask = L1_mask(outside_weight=0.1)
    lp = Perceptual(device=config.DEVICE)
    bce = BCE()
    l1 = L1()

    train_losses = train(
        gen=gen, optimizer=optimizer, scaler=scaler,
        disc=disc, opt_disc=opt_disc, scaler_disc=scaler_disc,
        paired_loader=paired_loader, unpaired_loader=unpaired_loader,
        device=config.DEVICE, USE_AMP=config.USE_AMP, GRADIENT_CLIP=config.GRADIENT_CLIP, start_epoch = epoch,
        l1_mask=l1_mask, lp=lp, bce=bce, l1=l1,
        mask=mask, E_a=E_a, E_m=E_m,
        val_loader=val_loader
    )
    
    print()
    print("=" * 60)
    print("Training finished.")
    print("=" * 60)
    

if __name__ == "__main__":
    main()