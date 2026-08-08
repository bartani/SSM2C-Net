import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
sys.path.append('dataset')
sys.path.append('models')
sys.path.append('utility')
sys.path.append('train')

from dataset.paired_dataset import train_loader, test_loader
from utility.init_CDTNet import initialize_CTNet
import config
from utility.save_model import save_models
from utility.loss import AnatomyContrastiveLoss, BCE, Orthogonality
from train.CDTNet import train
import torch
from tqdm import tqdm
from utility.CDTNet_Plotting import plot_anatomy, plot_modality_orth

def main():
    trn_loader = train_loader()
    # tst_loader = test_loader()
    model, opt = initialize_CTNet(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE, 
        load_checkpoints=config.load_checkpoints_CDT, 
        path=config.CDTNET_path
    )

    L_ana = AnatomyContrastiveLoss(device=config.DEVICE)
    L_mod = BCE()
    L_orth = Orthogonality()

    for epoch in range(38, 100): # brain 100, pelvic 23 TH 24 ab 50
        model, opt = train(
            model, opt, trn_loader, 
            L_ana, L_mod, L_orth, 
            config.lambda_ana, config.lambda_mod, config.lambda_orth, 
            epoch, config.DEVICE
        )
        save_models(model, opt, config.CDTNET_path)

def test():
    tst_loader = test_loader()
    model, _ = initialize_CTNet(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE, 
        load_checkpoints=config.load_checkpoints_CDT, 
        path=config.CDTNET_path
    )
    model.eval()
    threshold = .5
    # mri, ct = next(iter(tst_loader))
    # mri, ct = mri.to(config.DEVICE), ct.to(config.DEVICE)
    # with torch.no_grad():    
    #     _, logits_m, _ = model(mri)
    #     _, logits_c, _ = model(ct)
    #     label_m = torch.zeros_like(logits_m, device=config.DEVICE)
    #     label_c = torch.ones_like(logits_c, device=config.DEVICE)
        
    #     pred_m = (logits_m >=threshold).long()
    #     pred_c = (logits_c >=threshold).long()
    #     print((pred_m==label_m).sum().item())

    corr_m = 0
    corr_c = 0
    loop = tqdm(tst_loader, leave=True)
    for idx, (mri, ct) in enumerate(loop):         
        mri, ct = mri.to(config.DEVICE), ct.to(config.DEVICE)
        with torch.no_grad():        
            _, logits_m, _ = model(mri)
            _, logits_c, _ = model(ct)

            pred_m = (logits_m >=threshold).long()
            pred_c = (logits_c >=threshold).long()

            
            label_m = torch.zeros_like(logits_m, device=config.DEVICE)
            label_c = torch.ones_like(logits_c, device=config.DEVICE)

            corr_m += (pred_m==label_m).sum().item()
            corr_c += (pred_c==label_c).sum().item()
    
    print(corr_m, corr_c) # 4197 2173---> 5433 2109--->


def plot():
    loader = test_loader()
    model, _ = initialize_CTNet(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE, 
        load_checkpoints=config.load_checkpoints_CDT, 
        path=config.CDTNET_path
    )
    model.eval()

    # plot_anatomy(model, loader, config.DEVICE)
    plot_modality_orth(model, loader, config.DEVICE)

if __name__ == "__main__":
    # main()
    # test()
    plot()