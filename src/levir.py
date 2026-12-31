import torch
from torch.utils.data import Dataset
from torchgeo.datasets import LEVIRCD


class LEVIRCrops(Dataset):
    """LEVIR-CD pairs. Train: random crops loaded from disk each time. Val/test: full 1024x1024 images."""

    def __init__(self, root="data/levircd", split="train", crop=256, crops_per_image=4):
        self.base = LEVIRCD(root=root, split=split, download=True)
        self.split, self.crop, self.cpi = split, crop, crops_per_image

    def __len__(self):
        # training: several random crops per image per epoch; val/test: one full image each
        return len(self.base) * (self.cpi if self.split == "train" else 1)

    def __getitem__(self, i):
        sample = self.base[i % len(self.base)]
        image = sample["image"] / 255.0          # (2, 3, 1024, 1024), values 0..1
        mask = sample["mask"][0]                 # (1024, 1024), 0 or 1
        if self.split == "train":
            H, W = mask.shape
            y = int(torch.randint(0, H - self.crop + 1, (1,)))
            x = int(torch.randint(0, W - self.crop + 1, (1,)))
            image = image[:, :, y:y + self.crop, x:x + self.crop]
            mask = mask[y:y + self.crop, x:x + self.crop]
        return image, mask