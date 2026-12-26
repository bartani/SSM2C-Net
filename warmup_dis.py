import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


import sys
sys.path.append('dataset')
sys.path.append('models')
sys.path.append('utility')
sys.path.append('training')

import config
from dataset.myloader import train_unpaired_loader
from utility.init_dis import init_dis
from utility.init_discriminator import init_discriminator
from utility.save_checkpoint import save_checkpoint
from utility.load_checkpoint import load_checkpoint
from training.dis import train_one_epoch
from losses.bce import BCE
from losses.l1 import L1
from losses.classification import Classification


from torch.amp import autocast, GradScaler


def train(
    E_a, E_m, dec,
    D_mri, opt_mri, scaler_mri, D_ct, opt_ct, scaler_ct,
    train_loader,
    optimizer,
    scaler,
    device,
    USE_AMP,
    GRADIENT_CLIP,
    start_epoch,
    l1,
    bce,
    ce
):
    train_losses = []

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
            E_a=E_a, E_m=E_m, dec=dec,
            D_mri=D_mri, opt_mri=opt_mri, scaler_mri=scaler_mri, D_ct=D_ct, opt_ct=opt_ct, scaler_ct=scaler_ct,
            train_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            USE_AMP=USE_AMP,
            GRADIENT_CLIP=GRADIENT_CLIP,
            l1=l1,
            bce=bce,
            ce=ce,
            rec_LAMBDA = config.rec_LAMBDA,
            cd_LAMBDA = config.cd_LAMBDA,
            rep_LAMBDA = config.rep_LAMBDA,
            cls_LAMBDA = config.cls_LAMBDA,
        )


        # ----------------------------------------------------
        # Store losses
        # ----------------------------------------------------

        train_losses.append(
            train_loss
        )
        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print()
        print(
            f"Train Loss: {train_loss:.6f}"
        )

        # ----------------------------------------------------
        # Save latest checkpoint
        # ----------------------------------------------------

        save_checkpoint(
            epoch=epoch + 1,
            model=E_a,
            optimizer=optimizer,
            scaler=scaler,
            path=config.LATEST_Anatomy_PATH
        )
        save_checkpoint(
            epoch=epoch + 1,
            model=E_m,
            optimizer=optimizer,
            scaler=scaler,
            path=config.LATEST_modelity_PATH
        )
        save_checkpoint(
            epoch=epoch + 1,
            model=dec,
            optimizer=optimizer,
            scaler=scaler,
            path=config.LATEST_decoder_PATH
        )

        
        save_checkpoint(
            epoch=epoch + 1,
            model=D_mri,
            optimizer=opt_mri,
            scaler=scaler_mri,
            path=config.LATEST_disc_mri_PATH
        )
        
        save_checkpoint(
            epoch=epoch + 1,
            model=D_ct,
            optimizer=opt_ct,
            scaler=scaler_ct,
            path=config.LATEST_disc_ct_PATH
        )




    return train_losses


def main():
    trn_loader = train_unpaired_loader()
    # anatimy and modality encoders with decoder
    E_a, E_m, dec, opt = init_dis(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE
    )
    
    scaler = GradScaler("cuda", enabled=config.USE_AMP)

    # discriminators --- D_ct, D_mri
    D_mri, opt_mri = init_discriminator(DEVICE=config.DEVICE, LEARNING_RATE=config.LEARNING_RATE)
    D_ct, opt_ct = init_discriminator(DEVICE=config.DEVICE, LEARNING_RATE=config.LEARNING_RATE)
    scaler_mri = GradScaler("cuda", enabled=config.USE_AMP)
    scaler_ct = GradScaler("cuda", enabled=config.USE_AMP)

    epoch = 0  
    if config.load_dis_checkpoint:
        E_a, opt, scaler, epoch = load_checkpoint(config.LATEST_Anatomy_PATH, E_a, opt, scaler, config.DEVICE)
        E_m, opt, scaler, epoch = load_checkpoint(config.LATEST_modelity_PATH, E_m, opt, scaler, config.DEVICE)
        dec, opt, scaler, epoch = load_checkpoint(config.LATEST_decoder_PATH, dec, opt, scaler, config.DEVICE)
        
        D_mri, opt_mri, scaler_mri, _ = load_checkpoint(config.LATEST_disc_mri_PATH, D_mri, opt_mri, scaler_mri, config.DEVICE)
        D_ct, opt_ct, scaler_ct, _ = load_checkpoint(config.LATEST_disc_ct_PATH, D_ct, opt_ct, scaler_ct, config.DEVICE)

    l1 = L1()
    bce = BCE()
    ce = Classification()

    train_losses = train(
        E_a=E_a, E_m=E_m, dec=dec,
        D_mri=D_mri, opt_mri=opt_mri, scaler_mri=scaler_mri, D_ct=D_ct, opt_ct=opt_ct, scaler_ct=scaler_ct,
        train_loader=trn_loader,
        optimizer=opt,
        scaler=scaler,
        device=config.DEVICE,
        USE_AMP=config.USE_AMP,
        GRADIENT_CLIP=config.GRADIENT_CLIP,
        start_epoch = epoch,
        l1=l1,
        bce=bce,
        ce=ce
    )
    
    print()
    print("=" * 60)
    print("Training finished.")
    print("=" * 60)


if __name__ == "__main__":
    main()