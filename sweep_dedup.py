"""Compare de-duplication thresholds in ONE pass (hashes computed once, nothing is trained or written except a csv).

  python sweep_dedup.py --root /path/to/dataset
Columns:  pairs = near-duplicate pairs at group_thr | pct_in_groups = % of all images that sit in a multi-image group
          largest_group = biggest single-linkage chain | removed_dup_of_test = train images directly (<= drop_thr) near a test image
          chained = kept train images indirectly linked to a test image (residual leakage) | pool = cleaned training pool size
Pick the setting where largest_group is modest (tens, not hundreds), chained is small, and the pool is still reasonably balanced.
"""
import argparse

import numpy as np
import pandas as pd

from prep import CLASSES, groups_from_pairs, hamming_pairs, phash_bytes, read_gray, scan_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--group-thr", type=int, nargs="+", default=[0, 2, 4, 6])
ap.add_argument("--drop-thr", type=int, nargs="+", default=[0, 2, 4])
ap.add_argument("--out", default="dedup_sweep.csv")
a = ap.parse_args()

df = scan_dataset(a.root)
n = len(df)
H = np.stack([phash_bytes(read_gray(p)) for p in df.path])
pairs = hamming_pairs(H, max(a.group_thr + a.drop_thr))
is_test = (df.origin == "Testing").to_numpy()
lab = df.label.to_numpy()
rows = []
for gt in a.group_thr:
    g = groups_from_pairs(n, [p for p in pairs if p[2] <= gt])
    sizes = pd.Series(g).value_counts()
    tsz = pd.Series(g[is_test]).value_counts()
    tg = set(g[is_test])
    for dt in a.drop_thr:
        near_test, conflict = set(), set()
        for x, y, d in pairs:
            if d > dt:
                continue
            if lab[x] != lab[y]:
                conflict.update((x, y))
            if is_test[x] != is_test[y]:
                near_test.add(y if is_test[x] else x)
        removed = near_test | {i for i in conflict if not is_test[i]}
        keep_train = np.array([(not is_test[i]) and (i not in removed) for i in range(n)])
        chained = int(sum(1 for i in np.where(keep_train)[0] if g[i] in tg))
        cls = {CLASSES[c]: int(((lab == c) & keep_train).sum()) for c in range(4)}
        rows.append(dict(group_thr=gt, drop_thr=dt, pairs=sum(1 for p in pairs if p[2] <= gt),
                         pct_in_groups=round(100 * sizes[sizes > 1].sum() / n, 1), largest_group=int(sizes.max()),
                         test_internal_groups=int((tsz > 1).sum()), removed_dup_of_test=len(near_test),
                         chained=chained, pool=int(keep_train.sum()), **{f"pool_{k}": v for k, v in cls.items()}))
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(a.out, index=False)
print("saved", a.out)
