import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


import sys
sys.path.append('dataset')
sys.path.append('models')
sys.path.append('utility')
sys.path.append('training')

import config
from dataset.myloader import test_loader, valid_loader
from utility.init_generator import init_generator
from utility.init_discriminator import init_discriminator
from utility.load_checkpoint import load_checkpoint

from torch.amp import autocast, GradScaler
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from tqdm import tqdm
import torch
from torchvision.utils import save_image
import numpy as np

def main():
    CHECKPOINT_PATH = config.LATEST_GEN_PATH
    loader = test_loader()
    model, optimizer = init_generator(DEVICE=config.DEVICE, LEARNING_RATE=config.LEARNING_RATE)
    scaler = GradScaler("cuda", enabled=config.USE_AMP)
    model, optimizer, scaler, _ = load_checkpoint(CHECKPOINT_PATH, model, optimizer, scaler, config.DEVICE)


    model.eval()

    print("=" * 60)
    print("Checkpoint loaded successfully")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("=" * 60)
    
    all_mae = []
    all_psnr = []
    all_ssim = []

    
    loop = tqdm(loader, leave=True)
    with torch.no_grad():
        for idx, (mri, ct) in enumerate(loop):
            mri, ct = mri.to(config.DEVICE, non_blocking=True), ct.to(config.DEVICE, non_blocking=True)
            fake = model(mri)
            concat_cover = torch.cat((mri*.5+.5, ct*.5+.5, fake*.5+.5), 2)
            save_image(concat_cover, f"{config.GEN_DIR}/gen_{idx}.png")


            ct = ct.squeeze(0).squeeze(0)
            fake = fake.squeeze(0).squeeze(0)
            
            ct_np = ct.cpu().numpy().astype(np.float32)
            sct_np = fake.cpu().numpy().astype(np.float32)

            ssim_ = structural_similarity(
                ct_np,
                sct_np,
                data_range=2.0
            )
            mae_ = np.mean(np.abs(ct_np - sct_np))
            psnr_ = peak_signal_noise_ratio(
                ct_np,
                sct_np,
                data_range=2.0
            )
                            
            all_mae.append(mae_)
            all_psnr.append(psnr_)
            all_ssim.append(ssim_)

    print("=" * 60)
    avg_psnr = np.mean(all_psnr) 
    print(f"Average PSNR: {avg_psnr:.4f}")
    avg_ssim = np.mean(all_ssim) 
    print(f"Average SSIM: {avg_ssim:.4f}")
    avg_mae = np.mean(all_mae) 
    print(f"Average MAE: {avg_mae:.4f}")
    print("=" * 60)






if __name__ == "__main__":
    main()

