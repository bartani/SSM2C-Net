import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from torch.utils.data import DataLoader
from mydataset import paired_dataset, unpaired_dataset, test_dataset
import os
import dataset_config as config
from torchvision.utils import save_image
import torch
import random

def train_paired_loader():
    mri_path = os.path.join(config.paired_path, "MRI")
    myds = paired_dataset(config.get_image_files(mri_path), root=config.paired_path, transforms=True)
    loader = DataLoader(
        myds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    return loader


def train_unpaired_loader():
    mri_path = os.path.join(config.unpaired_path, "MRI")
    ct_path = os.path.join(config.unpaired_path, "CT")

    mri = config.get_image_files(mri_path)
    ct = config.get_image_files(ct_path)

    mri = random.sample(mri, len(mri))
    ct = random.sample(ct, len(ct))

    myds = unpaired_dataset(mri, ct)
    loader = DataLoader(
        myds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    return loader


def test_loader():
    mri_path = os.path.join(config.test_path, "MRI")
    myds = test_dataset(config.get_image_files(mri_path), root=config.test_path)
    loader = DataLoader(
        myds,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return loader


def valid_loader():
    mri_path = os.path.join(config.valid_path, "MRI")
    myds = test_dataset(config.get_image_files(mri_path), root=config.valid_path)
    loader = DataLoader(
        myds,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return loader




if __name__ == "__main__":
    loader = valid_loader()
    
    mri, ct = next(iter(loader))
    print(mri.shape)
    print(ct.shape)

    
    concat_cover = torch.cat((mri*.5+.5, ct*.5+.5), 2)

    save_image(concat_cover, "results/datasample/test_data.png")