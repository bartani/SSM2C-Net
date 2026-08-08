from PIL import Image
from torch.utils.data import Dataset, DataLoader
import dataset_config as config
import os
from torchvision.utils import save_image
import torch
from pathlib import Path
import random

class mydataset(Dataset):
    def __init__(self, P_MRI_imgs, P_src_path, U_MRI_imgs, U_CT_imgs, tfsm=True):
        self.tfsm = tfsm

        self.P_files = P_MRI_imgs
        self.P_src_path = P_src_path

        self.U_MRI =  U_MRI_imgs
        self.U_CT = U_CT_imgs

        self.len_U_MRI = len(U_MRI_imgs)
        self.len_U_CT = len(U_CT_imgs)

        self.len_paired = len(self.P_files)
        self.len_unpaired = max(self.len_U_MRI, self.len_U_CT)

        self.max_len = max(self.len_paired, self.len_unpaired)

    def __len__(self):
        return self.max_len

    def get_paired_ctpath(self, path):
        image_path = Path(path)
        _name = image_path.name
        return os.path.join(self.P_src_path, "CT", _name)

    def __getitem__(self, index):

        # get paired images
        P_mri_path = self.P_files[index % self.len_paired]
        P_ct_path = self.get_paired_ctpath(P_mri_path)
        
        P_mri = Image.open(P_mri_path).convert('L')
        P_ct = Image.open(P_ct_path).convert('L')

        # get unpaired images
        U_mri_path = self.U_MRI[index % self.len_U_MRI]
        U_ct_path = self.U_CT[index % self.len_U_CT]

        U_mri = Image.open(U_mri_path).convert('L')
        U_ct = Image.open(U_ct_path).convert('L')

        if self.tfsm:
            P_mri, P_ct = config.apply_transforms(P_mri, P_ct)
            U_mri, U_ct = config.weak_tfms(U_mri), config.weak_tfms(U_ct)
            P_mri, P_ct = config.tfms(P_mri), config.tfms(P_ct)
            P_mri = config.add_gaussian_noise_to_images(P_mri, mean=0, std=0.1)
        

        augmented = [config.add_gaussian_noise_to_images(U_mri, mean=0.0, std=0.1) for _ in range(config.K_augmented)]
           
        
        return P_mri, P_ct, U_mri, U_ct, augmented
    
def train_loader():
    Paired_MRI_imgs = config.get_image_files(os.path.join(config.PAIRED_TRAIN_PATH, "MRI"))
    P_src_path = config.PAIRED_TRAIN_PATH
    U_MRI_imgs = config.get_image_files(os.path.join(config.UNPAIRED_TRAIN_PATH, "MRI")); random.shuffle(U_MRI_imgs)
    U_CT_imgs = config.get_image_files(os.path.join(config.UNPAIRED_TRAIN_PATH, "CT")); random.shuffle(U_CT_imgs)

    myds = mydataset(Paired_MRI_imgs, P_src_path, U_MRI_imgs, U_CT_imgs)
    loader = DataLoader(
        myds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    return loader

if __name__ == "__main__":
    loader = train_loader()
    
    P_mri, P_ct, U_mri, U_ct, augmented = next(iter(loader))
    print(P_mri.shape)
    print(P_ct.shape)
    print(U_mri.shape)
    print(U_ct.shape)
    print(len(augmented))
    print(augmented[0].shape)

    # concat_cover = torch.cat((P_mri*.5+.5, P_ct*.5+.5, U_mri*.5+.5, U_ct*.5+.5), 2)
    concat_cover = torch.cat((U_mri*.5+.5, U_ct*.5+.5), 2)
    save_image(concat_cover, "outputs/datasample/data_unpaired.png")
    save_image(augmented[0]*.5+.5, "outputs/datasample/augmented.png")