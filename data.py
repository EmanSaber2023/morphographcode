"""Datasets / transforms.  AMME (deterministic) is applied once per image and cached on disk as PNG."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from amme import AMME
from prep import read_gray

IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BASE = 256  # AMME / augmentation base resolution; final network input is 224


class Gray2RGB:
    def __call__(self, x):
        return x.repeat(3, 1, 1)


def build_transform(train, size=224):
    tail = [T.ToTensor(), Gray2RGB(), T.Normalize(IMNET_MEAN, IMNET_STD)]
    if train:  # paper Table 3: flip p=.5, rot +-10, resized-crop 0.8-1.0, brightness/contrast 0.2
        aug = [T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
               T.RandomHorizontalFlip(0.5), T.RandomRotation(10),
               T.ColorJitter(brightness=0.2, contrast=0.2)]
    else:
        aug = [T.Resize((size, size))]
    return T.Compose(aug + tail)


def get_amme(out_dir, train_paths, clip=2.0, eta0=0.20):
    """Load sigma_max if already fitted for this config, otherwise estimate it on TRAIN images only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"amme_clip{clip}_eta{eta0}.json"
    if f.exists():
        return AMME.load(f)
    a = AMME(clip_limit=clip, eta0=eta0)
    imgs = (cv2.resize(read_gray(p), (BASE, BASE), interpolation=cv2.INTER_AREA) for p in train_paths[:1500])
    print("fitted sigma_max =", a.fit_sigma_max(imgs))
    a.save(f)
    return a


class MRIDataset(Dataset):
    def __init__(self, df, train, amme=None, cache_dir=None, size=224):
        self.paths, self.labels = df.path.tolist(), df.label.astype(int).tolist()
        self.amme, self.tf = amme, build_transform(train, size)
        self.cache = None
        if amme is not None and cache_dir is not None:
            tag = hashlib.md5(json.dumps(amme.params(), sort_keys=True).encode()).hexdigest()[:8]
            self.cache = Path(cache_dir) / f"amme_{tag}"
            self.cache.mkdir(parents=True, exist_ok=True)

    def raw(self, i):
        """Original (pre-AMME) grayscale image at BASE resolution, uint8."""
        return cv2.resize(read_gray(self.paths[i]), (BASE, BASE), interpolation=cv2.INTER_AREA)

    def _load(self, i):
        if self.amme is None:
            return self.raw(i)
        if self.cache is not None:
            cp = self.cache / (hashlib.md5(self.paths[i].encode()).hexdigest() + ".png")
            if cp.exists():
                return cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE)
        out = self.amme(self.raw(i))
        if self.cache is not None:
            cv2.imwrite(str(cp), out)
        return out

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self._load(i))), self.labels[i], i


def make_loaders(df, amme, bs=16, workers=2, cache_dir=None, augment=True):
    ds = {s: MRIDataset(df[df.split == s], train=(s == "train" and augment), amme=amme, cache_dir=cache_dir)
          for s in ["train", "val", "test"]}
    ld = {s: DataLoader(d, batch_size=bs if s == "train" else max(bs, 32), shuffle=(s == "train"),
                        num_workers=workers, pin_memory=torch.cuda.is_available(), drop_last=False)
          for s, d in ds.items()}
    return ds, ld
