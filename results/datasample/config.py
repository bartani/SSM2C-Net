import torch
import os


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-4
NUM_EPOCHS = 100
L1_LAMBDA = 100

rec_LAMBDA = 1.0
cd_LAMBDA = 1.0
rep_LAMBDA = 1.0
cls_LAMBDA = 0.5


dis_LAMBDA = 1.0
adv_LAMBDA = 1.0
mask_LAMBDA = 1.0
cons_LAMBDA = 0.5

num_agumentation = 4

USE_AMP = DEVICE == "cuda"
GRADIENT_CLIP = 1.0
SAVE_EVERY = 20

load_mask_checkpoint = True
load_dis_checkpoint = False
load_gen_checkpoint = False

CHECKPOINT_DIR = f"checkpoints"
LATEST_MASK_PATH = os.path.join(
    CHECKPOINT_DIR,
    "mask.pth"
)
LATEST_GEN_PATH = os.path.join(
    CHECKPOINT_DIR,
    "gen.pth"
)
BEST_GEN_PATH = os.path.join(
    CHECKPOINT_DIR,
    "best_gen.pth"
)
LATEST_DISC_PATH = os.path.join(
    CHECKPOINT_DIR,
    "disc.pth"
)
LATEST_Anatomy_PATH = os.path.join(
    CHECKPOINT_DIR,
    "anatomy.pth"
)
LATEST_modelity_PATH = os.path.join(
    CHECKPOINT_DIR,
    "modality.pth"
)
LATEST_decoder_PATH = os.path.join(
    CHECKPOINT_DIR,
    "decoder.pth"
)
LATEST_disc_mri_PATH = os.path.join(
    CHECKPOINT_DIR,
    "D_mri.pth"
)
LATEST_disc_ct_PATH = os.path.join(
    CHECKPOINT_DIR,
    "D_ct.pth"
)



OUTPUT_DIR = f"./results"
MSAK_DIR = os.path.join(
    OUTPUT_DIR,
    "mask"
)
GEN_DIR = os.path.join(
    OUTPUT_DIR,
    "gen"
)