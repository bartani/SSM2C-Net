

import torchvision.transforms as transforms
import os
import glob
import random
import torchvision.transforms.functional as TF
import torch


paired_path = "D:/datasets/Medical Image/MRI-CT Image Format/dataset/Brain/SSM2C-Net configeration/paired"
unpaired_path = "D:/datasets/Medical Image/MRI-CT Image Format/dataset/Brain/SSM2C-Net configeration/unpaired"

test_path = "D:/datasets/Medical Image/MRI-CT Image Format/dataset/Brain/test"
valid_path = "D:/datasets/Medical Image/MRI-CT Image Format/dataset/Brain/valid"

IMAGE_SIZE = 256
batch_size = 8
num_workers = 2

unpaired_tfms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

paired_tfms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def get_image_files(folder_path):
    # Define the allowed image file extensions
    allowed_extensions = ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp"]  # Add more if needed

    image_files = []
    for ext in allowed_extensions:
        # Use glob to find files with allowed extensions in the folder path
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))

    return image_files

def apply_transforms(img1, img2, img3):

    if random.random() > 0.5:
        img1 = TF.vflip(img1)
        img2 = TF.vflip(img2)
        img3 = TF.vflip(img3)

    if random.random() > 0.5:
        img1 = TF.hflip(img1)
        img2 = TF.hflip(img2)
        img3 = TF.hflip(img3)

        
    if random.random() > 0.5:
        angle = random.random()*15
        img1 = TF.rotate(img1, angle=angle)
        img2 = TF.rotate(img2, angle=angle)
        img3 = TF.rotate(img3, angle=angle)
    
    return img1, img2, img3

def add_gaussian_noise_to_images(x, mean=0, std=0.01):
    if random.random() < 0.5:
        noise = torch.randn_like(x) * std + mean
        x = x + noise
    return x