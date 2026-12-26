import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


import sys
sys.path.append('dataset')
sys.path.append('models')
sys.path.append('utility')
sys.path.append('training')

import config
from dataset.myloader import train_paired_loader
from utility.init_mask import init_mask
from utility.save_checkpoint import save_checkpoint
from utility.load_checkpoint import load_checkpoint
from training.mask import train_one_epoch
from utility.save_example import save_some_mask


from torch.amp import autocast, GradScaler


def train(
    model,
    train_loader,
    optimizer,
    scaler,
    device,
    USE_AMP,
    GRADIENT_CLIP,
    start_epoch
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
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            USE_AMP=USE_AMP,
            GRADIENT_CLIP=GRADIENT_CLIP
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
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            path=config.LATEST_MASK_PATH
        )

        # ----------------------------------------------------
        # Periodic checkpoint
        # ----------------------------------------------------

        if (epoch + 1) % config.SAVE_EVERY == 0:

            save_some_mask(model=model, loader=train_loader, epoch=epoch + 1, device=config.DEVICE, path=config.MSAK_DIR)

            print(
                f"✓ Some example are saved: {config.MSAK_DIR}"
            )




    return train_losses

def main():
    trn_loader = train_paired_loader()
    model, opt = init_mask(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE
    )
    
    scaler = GradScaler("cuda", enabled=config.USE_AMP)  
    epoch = 0  
    if config.load_mask_checkpoint:
        model, opt, scaler, epoch = load_checkpoint(config.LATEST_MASK_PATH, model, opt, scaler, config.DEVICE)

    train_losses = train(
        model=model,
        train_loader=trn_loader,
        optimizer=opt,
        scaler=scaler,
        device=config.DEVICE,
        USE_AMP=config.USE_AMP,
        GRADIENT_CLIP=config.GRADIENT_CLIP,
        start_epoch = epoch
    )
    
    print()
    print("=" * 60)
    print("Training finished.")
    print("=" * 60)

if __name__ == "__main__":
    main()