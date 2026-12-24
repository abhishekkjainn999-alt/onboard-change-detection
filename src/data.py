import torch
from torch.utils.data import Dataset
from torchgeo.datasets import OSCD


class OSCDPatches(Dataset):
    """Cuts every OSCD region into fixed-size square patches."""

    def __init__(self, root="data/oscd", split="train", regions=None,
                 exclude=(), patch_size=96):
        base = OSCD(root=root, split=split, download=True)
        self.images, self.masks, self.names = [], [], []

        for i in range(len(base)):
            name = base.files[i]["region"]
            if regions is not None and name not in regions:
                continue
            if name in exclude:
                continue

            sample = base[i]
            img = sample["image"] / 10000        # (2, 13, H, W), reflectance
            mask = sample["mask"][0]             # (H, W), 0 or 1
            H, W = mask.shape

            for y in range(0, H - patch_size + 1, patch_size):
                for x in range(0, W - patch_size + 1, patch_size):
                    self.images.append(img[:, :, y:y + patch_size, x:x + patch_size])
                    self.masks.append(mask[y:y + patch_size, x:x + patch_size])
                    self.names.append(name)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], self.masks[i]