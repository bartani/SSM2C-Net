import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
sys.path.append('dataset')
sys.path.append('models')
sys.path.append('utility')
sys.path.append('train')

from dataset.mydataset import train_loader
from utility.init_CDTNet import initialize_CTNet
from utility.init_disc import initialize_Discriminator
from utility.init_gen import initialize_Generator
import config
from utility.save_model import save_models
from train.generator import train
from utility.loss import BCE, L1, SSIM, Teacher


def main():
    # load dataset
    trn_loader = train_loader()
    # load teacher network (CDT-Net)
    cdt_Net, _ = initialize_CTNet(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE, 
        load_checkpoints=config.load_checkpoints_CDT, 
        path=config.CDTNET_path
    )
    cdt_Net.eval()
    # load disc and gen networks
    
    disc, opt_disc = initialize_Discriminator(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE, 
        load_checkpoints=config.load_checkpoints_models, 
        path=config.DISCRIMINATOR_path
    )    
    gen, opt_gen = initialize_Generator(
        DEVICE=config.DEVICE, 
        LEARNING_RATE=config.LEARNING_RATE, 
        load_checkpoints=config.load_checkpoints_models, 
        path=config.GENERATOR_path
    )
    # initilize loss function
    bce = BCE()
    l1 = L1()
    ssim = SSIM()
    teacher = Teacher()
    # train models
    for epoch in range(config.NUM_EPOCHS):
        gen, opt_gen, disc, opt_disc = train(
            gen, opt_gen, disc, opt_disc, cdt_Net,  
            trn_loader, l1, bce, ssim, teacher,
            epoch, config.DEVICE, config.L1_LAMBDA, config.lambda_teacher, config.lambda_cons, config.lambda_disc, config.NUM_EPOCHS
        )
        save_models(gen, opt_gen, config.GENERATOR_path)
        save_models(disc, opt_disc, config.DISCRIMINATOR_path)


if __name__ == "__main__":
    main()