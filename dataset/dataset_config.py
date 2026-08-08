from pathlib import Path
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import random
from PIL import ImageFilter
import os
import glob
import torch

task = "Brain"
PAIRED_TRAIN_PATH = f"D:/datasets/Medical Image/MRI-CT Image Format/dataset/{task}/SSM2C-Net configeration/paired"
UNPAIRED_TRAIN_PATH = f"D:/datasets/Medical Image/MRI-CT Image Format/dataset/{task}/SSM2C-Net configeration/unpaired"
TEST_PATH = f"D:/datasets/Medical Image/MRI-CT Image Format/dataset/{task}/test"
#---------------------------------------------------
IMAGE_SIZE = 256
ZOOM_SIZE = 300
batch_size = 8
num_workers = 2
K_augmented = 4
#---------------------------------------------------
tfms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])
weak_tfms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
    transforms.Grayscale(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10, expand=False),
    transforms.RandomVerticalFlip(0.5),
    # transforms.ColorJitter(brightness=.5, contrast=.1, saturation=0, hue=0),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])
#---------------------------------------------------
def get_image_files(folder_path):
    # Define the allowed image file extensions
    allowed_extensions = ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp"]  # Add more if needed

    image_files = []
    for ext in allowed_extensions:
        # Use glob to find files with allowed extensions in the folder path
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))

    return image_files

def apply_transforms(img1, img2):
    img1 = TF.resize(img1, (ZOOM_SIZE, ZOOM_SIZE))
    img2 = TF.resize(img2, (ZOOM_SIZE, ZOOM_SIZE))

    if random.random() > 0.5:
        img1 = TF.vflip(img1)
        img2 = TF.vflip(img2)

    if random.random() > 0.5:
        img1 = TF.hflip(img1)
        img2 = TF.hflip(img2)

        
    if random.random() > 0.5:
        angle = random.random()*15
        img1 = TF.rotate(img1, angle=angle)
        img2 = TF.rotate(img2, angle=angle)
    
    return img1, img2

def add_gaussian_noise_to_images(x, mean=0, std=0.01):
    if random.random() < 0.5:
        noise = torch.randn_like(x) * std + mean
        x = x + noise
    return x