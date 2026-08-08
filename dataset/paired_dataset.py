
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from PIL import Image
from torch.utils.data import Dataset, DataLoader
import dataset_config as config
import os
from torchvision.utils import save_image
import torch
from pathlib import Path


class mydataset(Dataset):
    def __init__(self, MRI_imgs, src_path, tfsm=True):
        self.files = MRI_imgs
        self.tfsm = tfsm
        self.src_path = src_path

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        mri_path = self.files[index]
        image_path = Path(mri_path)
        mri_name = image_path.name
        ct_path = os.path.join(self.src_path, "CT", mri_name)

        
        mri = Image.open(mri_path).convert('L')
        ct = Image.open(ct_path).convert('L')

        if self.tfsm:
            mri, ct = config.apply_transforms(mri, ct)
        
        mri = config.tfms(mri)
        ct = config.tfms(ct)

        if self.tfsm:
            mri = config.add_gaussian_noise_to_images(mri, mean=0, std=0.1)
        
        return mri, ct
def train_loader():
    myds = mydataset(config.get_image_files(os.path.join(config.PAIRED_TRAIN_PATH, "MRI")), src_path=config.PAIRED_TRAIN_PATH)
    loader = DataLoader(
        myds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    return loader

def test_loader():
    myds = mydataset(config.get_image_files(os.path.join(config.TEST_PATH, "MRI")), src_path=config.TEST_PATH, tfsm=False)
    loader = DataLoader(
        myds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    return loader

if __name__ == "__main__":
    loader = train_loader()
    
    mri, ct = next(iter(loader))
    print(mri.shape)
    print(ct.shape)

    concat_cover = torch.cat((mri*.5+.5, ct*.5+.5), 2)

    save_image(concat_cover, "outputs/datasample/data.png")




