import os
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from model.categories import CATEGORY_TO_ID


class UnderwaterDataset(Dataset):
    def __init__(self, root_dir, image_size=128, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        self.samples = []
        for class_name in CATEGORY_TO_ID.keys():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                for path in class_dir.rglob(ext):
                    self.samples.append((path, CATEGORY_TO_ID[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, class_id = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, class_id


def get_dataloaders(data_root="data", batch_size=1, image_size=128):
    train_dir = os.path.join(data_root, "train")
    valid_dir = os.path.join(data_root, "valid")

    train_transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    valid_transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    train_ds = UnderwaterDataset(train_dir, image_size=image_size, transform=train_transform)
    valid_ds = UnderwaterDataset(valid_dir, image_size=image_size, transform=valid_transform)

    # ФИКС СКОРОСТИ: num_workers=2 вместо 0 — данные грузятся параллельно с обучением
    # pin_memory=True ускоряет перенос данных на GPU
    use_gpu = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=use_gpu
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=use_gpu
    )

    return train_loader, valid_loader