import torch


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

load_checkpoints_CDT = True
load_checkpoints_models = False
save_checkpoints = True

task = "Brain"
CDTNET_path = f"checkpoint/{task}/cdt-{task}.pth.tar"
GENERATOR_path = f"checkpoint/{task}/gen-{task}.pth.tar"
DISCRIMINATOR_path = f"checkpoint/{task}/disc-{task}.pth.tar"

# ep = 120
# GENERATOR_path = f"weights/{task}/gen-{task}-{ep}.pth.tar"

LEARNING_RATE = 1e-4
NUM_EPOCHS = 300
L1_LAMBDA = 100
lambda_ana = 1
lambda_mod = 1
lambda_orth = .5
lambda_teacher = 1
lambda_cons = .5
lambda_disc = .1