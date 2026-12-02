"""AMME: Adaptive Morphology-aware MRI Enhancement (deterministic, non-learnable).

Pipeline (paper Eq. 4-8):
  1) CLAHE                       X_c = CLAHE(X)
  2) Morphological gradient      G   = dilate(X_c) - erode(X_c)
  3) Adaptive coefficient        eta = eta0 * (1 - sigma_local / sigma_max)
  4) Fusion                      X~  = X_c + eta * G

Unspecified in the paper (defaults chosen here, expose them in the paper's setup table):
  * CLAHE library / clip-limit scale. OpenCV clipLimit is NOT on the same scale as the
    value 0.2 quoted in the paper (that looks like skimage's normalized clip_limit).
    Default here: OpenCV clipLimit=2.0, tileGridSize=(8,8).  Report whatever you use.
  * Structuring element S: 3x3 ellipse.  Local-std window: 5x5.
  * sigma_max: 99th percentile of the local std over the TRAINING images (fit once, saved to json).
"""
import json
from pathlib import Path

import cv2
import numpy as np


class AMME:
    def __init__(self, clip_limit=2.0, tile=(8, 8), eta0=0.20, se_size=3, win=5, sigma_max=None):
        self.clip_limit, self.tile, self.eta0 = float(clip_limit), tuple(tile), float(eta0)
        self.se_size, self.win, self.sigma_max = int(se_size), int(win), sigma_max
        self._clahe = None
        self._se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.se_size, self.se_size))

    # ---- helpers -------------------------------------------------------------------------
    def local_std(self, x01):
        k = (self.win, self.win)
        m = cv2.blur(x01, k)
        m2 = cv2.blur(x01 * x01, k)
        return np.sqrt(np.maximum(m2 - m * m, 0.0))

    def fit_sigma_max(self, images_u8, q=99.0, max_images=500, seed=0):
        """Estimate sigma_max from training images only (list/iterator of uint8 gray images)."""
        imgs = list(images_u8)
        rng = np.random.RandomState(seed)
        if len(imgs) > max_images:
            imgs = [imgs[i] for i in rng.choice(len(imgs), max_images, replace=False)]
        vals = np.concatenate([self.local_std(i.astype(np.float32) / 255.0).ravel()[::7] for i in imgs])
        self.sigma_max = float(np.percentile(vals, q))
        return self.sigma_max

    # ---- main op -------------------------------------------------------------------------
    def __call__(self, img_u8):
        assert self.sigma_max is not None, "call fit_sigma_max() or load() first"
        if self._clahe is None:  # created lazily (cv2 objects are not picklable for DataLoader workers)
            self._clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile)
        x = img_u8.astype(np.float32) / 255.0
        xc = self._clahe.apply(img_u8).astype(np.float32) / 255.0
        g = cv2.dilate(xc, self._se) - cv2.erode(xc, self._se)
        eta = self.eta0 * np.clip(1.0 - self.local_std(x) / self.sigma_max, 0.0, 1.0)
        out = np.clip(xc + eta * g, 0.0, 1.0)
        return (out * 255.0 + 0.5).astype(np.uint8)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_clahe"] = None
        return d

    # ---- persistence ---------------------------------------------------------------------
    def params(self):
        return dict(clip_limit=self.clip_limit, tile=list(self.tile), eta0=self.eta0,
                    se_size=self.se_size, win=self.win, sigma_max=self.sigma_max)

    def save(self, path):
        Path(path).write_text(json.dumps(self.params(), indent=2))

    @classmethod
    def load(cls, path):
        p = json.loads(Path(path).read_text())
        p["tile"] = tuple(p["tile"])
        return cls(**p)
