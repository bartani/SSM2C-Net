
from torch.utils.data import Dataset
from pathlib import Path
import os
import dataset_config as config
from PIL import Image

class paired_dataset(Dataset):
    def __init__(self, mri, transforms=True):
        self.mri = mri
        self.transforms = transforms

    def __len__(self):
        return len(self.mri)

    def __getitem__(self, index):
        mri_path = self.mri[index]
        image_path = Path(mri_path)
        mri_name = image_path.name
        ct_path = os.path.join(config.paired_path, "CT", mri_name)
        mask_path = os.path.join(config.paired_path, "Mask", mri_name)

        
        mri = Image.open(mri_path).convert('L')
        ct = Image.open(ct_path).convert('L')
        msk = Image.open(mask_path).convert('L')
        
        mri = config.paired_tfms(mri)
        ct = config.paired_tfms(ct)
        msk = config.paired_tfms(msk)

        if self.transforms:
            mri, ct, msk = config.apply_transforms(mri, ct, msk)        
            mri = config.add_gaussian_noise_to_images(mri, mean=0, std=0.1)
        
        return mri, ct, msk

class unpaired_dataset(Dataset):
    def __init__(self, mri, ct):

        self.mri = mri
        self.ct = ct
        
        self.length_dataset = max(len(self.mri), len(self.ct))
        self.mri_len = len(self.mri)
        self.ct_len = len(self.ct)

    def __len__(self):
        return self.length_dataset

    def __getitem__(self, index):
        
        mri_path = self.mri[index % self.mri_len]
        ct_path = self.ct[index % self.ct_len]
        
        mri = Image.open(mri_path).convert('L')
        ct = Image.open(ct_path).convert('L')
        
        mri = config.unpaired_tfms(mri)
        ct = config.unpaired_tfms(ct)
        
        return mri, ct

class test_dataset(Dataset):
    def __init__(self, mri, root):
        self.mri = mri
        self.root = root

    def __len__(self):
        return len(self.mri)

    def __getitem__(self, index):
        mri_path = self.mri[index]
        image_path = Path(mri_path)
        mri_name = image_path.name
        ct_path = os.path.join(self.root, "CT", mri_name)

        
        mri = Image.open(mri_path).convert('L')
        ct = Image.open(ct_path).convert('L')
        
        mri = config.paired_tfms(mri)
        ct = config.paired_tfms(ct)

        
        return mri, ct