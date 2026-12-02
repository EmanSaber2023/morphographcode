"""Dataset scan, near-duplicate removal (pHash [+ optional embedding cosine]) and leakage-aware splits.

Usage
  python prep.py --root /data/brain-tumor-mri-dataset --out splits.csv --hamming 4
  python prep.py --root ... --out splits.csv --protocol official --hamming 0 --folds 5   # FINAL protocol (below)
  python prep.py --root ... --out splits.csv --protocol random                          # old: merge + random 20% test

FINAL protocol (--protocol official)
  * independent TEST  = the original Testing folder, kept intact (never removed, never used for training / tuning)
  * TRAIN POOL        = the original Training folder after cleaning:
        - drop train images DIRECTLY near-identical (pHash dist <= --drop-hamming) to a test image  (duplicate_of_test)
        - drop train images directly near-identical to an image of ANOTHER class                    (conflicting_label)
        - near-duplicate groups inside the pool (dist <= --hamming, single linkage) are either
            --within-train group : KEPT, but every group goes entirely to one split / one CV fold   [default]
            --within-train drop  : reduced to one image per group
          ('group' keeps the data and still prevents same-scan / same-patient slices straddling splits.)
  * train / val       = stratified, group-aware 80/20 of the pool (fixed seed, same split for all 5 training seeds)
  * 5-fold CV         = stratified, group-aware folds over the pool ONLY (train+val); column 'fold' (-1 for test rows)

Notes
  * The Kaggle "Brain Tumor MRI Dataset" (Nickparvar) is a merge of Figshare + SARTAJ + Br35H.  It has no
    patient IDs, so a patient-level split is impossible; near-duplicate removal reduces (not removes) leakage.
  * Paper protocol: merge all 7,023 images -> 20% stratified test -> remaining 80/20 train/val.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
_ALIASES = {"glioma": 0, "meningioma": 1, "notumor": 2, "no_tumor": 2, "no tumor": 2, "pituitary": 3}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def scan_dataset(root):
    rows = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in IMG_EXT and p.parent.name.lower() in _ALIASES:
            origin = "Testing" if "test" in str(p.parent.parent.name).lower() else "Training"
            rows.append((str(p), _ALIASES[p.parent.name.lower()], origin))
    df = pd.DataFrame(rows, columns=["path", "label", "origin"])
    assert len(df) > 0, f"no images found under {root}"
    return df


def read_gray(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(path)
    return im


def phash_bytes(img, hs=8):
    im = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(im)[:hs, :hs].ravel()
    return np.packbits(d > np.median(d[1:]))  # 8 bytes for hs=8


def hamming_pairs(H, thr, chunk=200):
    """All pairs (i<j, distance) with Hamming distance <= thr.  H: [N,8] uint8."""
    pairs = []
    for s in range(0, len(H), chunk):
        x = H[s:s + chunk, None, :] ^ H[None, :, :]
        d = _POP[x].sum(-1)
        ii, jj = np.where(d <= thr)
        for a, b in zip(ii + s, jj):
            if a < b:
                pairs.append((int(a), int(b), int(d[a - s, b])))
    return pairs


def embedding_pairs(paths, encoder, thr=0.98, device="cpu"):
    """Optional: cosine similarity between frozen-encoder CLS embeddings (needs torch + the encoder)."""
    import torch
    from models import FrozenEncoder
    enc = FrozenEncoder(encoder).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    for s in range(0, len(paths), 32):
        b = [cv2.resize(read_gray(p), (224, 224)) for p in paths[s:s + 32]]
        x = torch.from_numpy(np.stack(b)).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
        cls, _ = enc((x - mean) / std)
        feats.append(torch.nn.functional.normalize(cls, dim=-1).cpu())
    F = torch.cat(feats)
    pairs = []
    for s in range(0, len(F), 512):
        sim = F[s:s + 512] @ F.T
        ii, jj = torch.where(sim >= thr)
        pairs += [(int(a) + s, int(b), 0) for a, b in zip(ii, jj) if int(a) + s < int(b)]
    return pairs


def groups_from_pairs(n, pairs):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, *_ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def group_folds(pool, n_splits, seed):
    """Stratified + group-aware folds: images of one near-duplicate group never straddle two folds."""
    sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sg.split(pool, pool.label, pool.group))


def clean_official(df, pairs, drop_thr, within, val_frac, seed):
    n = len(df)
    is_test = (df.origin == "Testing").to_numpy()
    lab, g = df.label.to_numpy(), df.group.to_numpy()
    near_test, conflict = set(), set()
    for a, b, d in pairs:
        if d > drop_thr:
            continue
        if lab[a] != lab[b]:
            conflict.update((a, b))
        if is_test[a] != is_test[b]:
            near_test.add(b if is_test[a] else a)
    test_groups = set(g[is_test])
    reason = np.array([""] * n, dtype=object)
    for i in range(n):
        if is_test[i]:
            continue
        if i in near_test:
            reason[i] = "duplicate_of_test"
        elif i in conflict:
            reason[i] = "conflicting_label"
        elif within == "drop" and g[i] in test_groups:
            reason[i] = "duplicate_of_test"
    if within == "drop":
        seen = set()
        for i in range(n):
            if is_test[i] or reason[i]:
                continue
            if g[i] in seen:
                reason[i] = "duplicate_within_train"
            else:
                seen.add(g[i])
    df = df.copy()
    df["reason"] = reason
    tsz = df[is_test].groupby("group").size()
    print(f"test-internal duplicate groups (kept, report them): {int((tsz > 1).sum())}"
          f" | test images with a directly conflicting-label neighbour: {sum(1 for i in conflict if is_test[i])}")
    removed = df[df.reason != ""]
    print("removed from TRAIN pool:", removed.reason.value_counts().to_dict() or "none")
    df = df[df.reason == ""].drop(columns="reason").reset_index(drop=True)
    te = (df.origin == "Testing").to_numpy()
    tg = set(df.group[te])
    chained = int(((~te) & df.group.isin(tg).to_numpy()).sum())
    print(f"kept train images chained (indirectly) to a test image: {chained}  <- inspect if large")
    pool = df[~te]
    k = max(2, int(round(1 / val_frac)))
    tr_i, va_i = group_folds(pool, k, seed)[0]
    df["split"] = "test"
    df.loc[pool.index[tr_i], "split"], df.loc[pool.index[va_i], "split"] = "train", "val"
    return df, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="splits.csv")
    ap.add_argument("--protocol", default="official", choices=["official", "random"])
    ap.add_argument("--hamming", type=int, default=6, help="pHash distance (<=) used to GROUP near-duplicates; -1 disables")
    ap.add_argument("--drop-hamming", type=int, default=2, help="distance (<=) for DELETING train images that duplicate a test image / another class")
    ap.add_argument("--within-train", default="group", choices=["group", "drop"])
    ap.add_argument("--emb-encoder", default="", help="HF encoder id for embedding-cosine dedup (optional)")
    ap.add_argument("--emb-thr", type=float, default=0.98)
    ap.add_argument("--test-frac", type=float, default=0.2, help="only for --protocol random")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42, help="seed of the FIXED data split (not the training seeds)")
    a = ap.parse_args()

    df = scan_dataset(a.root)
    print("found", len(df), "images;", df.label.value_counts().sort_index().to_dict(),
          "| origin:", df.origin.value_counts().to_dict())
    if a.protocol == "official":
        assert set(df.origin) == {"Training", "Testing"}, "need Training/ and Testing/ folders for the official protocol"

    df["group"] = np.arange(len(df))
    pairs = []
    if a.hamming >= 0:
        H = np.stack([phash_bytes(read_gray(p)) for p in df.path])
        pairs = hamming_pairs(H, max(a.hamming, a.drop_hamming))
        if a.emb_encoder:
            pairs += embedding_pairs(df.path.tolist(), a.emb_encoder, a.emb_thr)
        df["group"] = groups_from_pairs(len(df), [p for p in pairs if p[2] <= a.hamming])
        sizes = df.groupby("group").size()
        print(f"near-duplicate pairs (<= {a.hamming}): {sum(1 for p in pairs if p[2] <= a.hamming)} | "
              f"images in multi-image groups: {int(sizes[sizes > 1].sum())} | largest group: {int(sizes.max())}")

    removed_path = Path(a.out).with_suffix(".removed.csv")
    if a.protocol == "official":
        df, removed = clean_official(df, pairs, a.drop_hamming, a.within_train, a.val_frac, a.seed)
    else:
        removed = df[df.duplicated("group", keep="first")].assign(reason="duplicate")
        nl = df.groupby("group").label.nunique()
        print("groups with conflicting labels:", int((nl > 1).sum()))
        df = df[~df.duplicated("group", keep="first")].reset_index(drop=True)
        tv, te = train_test_split(df.index, test_size=a.test_frac, stratify=df.label, random_state=a.seed)
        tr, va = train_test_split(tv, test_size=a.val_frac, stratify=df.label[tv], random_state=a.seed)
        df["split"] = ""
        df.loc[tr, "split"], df.loc[va, "split"], df.loc[te, "split"] = "train", "val", "test"
    removed.to_csv(removed_path, index=False)

    # 5-fold CV folds over the training POOL only (train+val); independent test rows get fold = -1
    df["fold"] = -1
    if a.folds > 1:
        pool = df[df.split != "test"]
        for f, (_, idx) in enumerate(group_folds(pool, a.folds, a.seed)):
            df.loc[pool.index[idx], "fold"] = f

    df.to_csv(a.out, index=False)
    print(pd.crosstab(df.label.map(dict(enumerate(CLASSES))), df.split, margins=True))
    print("saved", Path(a.out).resolve(), "and", removed_path.resolve())


if __name__ == "__main__":
    main()
