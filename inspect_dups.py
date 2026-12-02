"""Look at what the de-duplication removed (run after prep.py).

  python inspect_dups.py --splits splits.csv --removed splits.removed.csv --n 12 --class-id 2 --out dup_check.png
Prints removals per class/reason, how many removed images are BYTE-IDENTICAL (same pixels) to a kept one vs only near-identical,
and saves a contact sheet  [removed | kept partner]  with the pHash Hamming distance.  Class ids: 0 glioma, 1 meningioma, 2 notumor, 3 pituitary.
"""
import argparse

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prep import CLASSES, _POP, phash_bytes, read_gray

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="splits.csv")
ap.add_argument("--removed", default="splits.removed.csv")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--class-id", type=int, default=-1)
ap.add_argument("--stats-n", type=int, default=300, help="images used for the identical/near statistics")
ap.add_argument("--out", default="dup_check.png")
a = ap.parse_args()

rem, kept = pd.read_csv(a.removed), pd.read_csv(a.splits)
rem["class"] = rem.label.map(dict(enumerate(CLASSES)))
print("removed per class / reason:\n", pd.crosstab(rem["class"], rem.reason, margins=True), "\n")
if a.class_id >= 0:
    rem = rem[rem.label == a.class_id]
first = kept.drop_duplicates("group").set_index("group")


def partner(g):
    return first.loc[g] if g in first.index else None


rng = np.random.RandomState(0)
sample = rem.iloc[rng.permutation(len(rem))[:max(a.n, a.stats_n)]]
dist, ident, flipped = [], 0, 0
rows = []
for _, r in sample.iterrows():
    p = partner(r.group)
    if p is None:
        continue
    x, y = read_gray(r.path), read_gray(p.path)
    d = int(_POP[phash_bytes(x) ^ phash_bytes(y)].sum())
    dist.append(d)
    same = x.shape == y.shape and np.array_equal(x, y)
    ident += int(same)
    flipped += int((not same) and x.shape == y.shape and (np.array_equal(x, y[:, ::-1]) or np.array_equal(x, y[::-1])))
    rows.append((r, p, x, y, d, same))
n = max(len(dist), 1)
print(f"checked {len(dist)} removed images: pixel-identical to a kept image: {100 * ident / n:.0f}% | mirrored copies: {100 * flipped / n:.0f}% "
      f"| median pHash distance {np.median(dist) if dist else float('nan'):.1f}, max {max(dist) if dist else float('nan')}")
print("Identical => the dataset really contains repeated images (e.g. oversampled classes). "
      "Mostly 'near' but not identical => the threshold may be removing genuinely different scans: lower --hamming.")

k = min(a.n, len(rows))
fig, ax = plt.subplots(k, 2, figsize=(5, 2.6 * k), squeeze=False)
for i, (r, p, x, y, d, same) in enumerate(rows[:k]):
    ax[i, 0].imshow(x, cmap="gray"); ax[i, 0].set_title(f"removed ({CLASSES[r.label]})", fontsize=7)
    ax[i, 1].imshow(y, cmap="gray"); ax[i, 1].set_title(f"kept ({CLASSES[int(p.label)]}) d={d}{' IDENTICAL' if same else ''}", fontsize=7)
    ax[i, 0].axis("off"); ax[i, 1].axis("off")
fig.tight_layout(); fig.savefig(a.out, dpi=130)
print("saved", a.out)
