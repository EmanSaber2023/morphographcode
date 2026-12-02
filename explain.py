"""Post-hoc explainability (paper Sec. 'Multi-source Explainability') + validation of morphology relevance.

  python explain.py --run runs/full/seed42 --splits splits.csv --n 8 --out explain
Produces, per image: attention rollout, gradient-based graph-node importance, morphology-aware relevance,
and their equal-weight fusion; plus  explain/proxy_correlation.csv  (Pearson vs. Canny / gradient / local-variance proxies
computed on the ORIGINAL (pre-AMME) image, with random-Top-K and attention-rollout controls).
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from amme import AMME
from data import MRIDataset
from models import FrozenEncoder, MorphoGraphHead
from prep import CLASSES


def norm01(x):
    x = x.astype(np.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def tokens_to_map(values, idx, g, size=224):
    """Scatter token-level values (at token indices idx) on the g x g grid and upsample to image size."""
    m = np.zeros(g * g, np.float32)
    m[idx] = values
    return cv2.resize(m.reshape(g, g), (size, size), interpolation=cv2.INTER_CUBIC)


def attention_rollout(attns, R, discard=0.0):
    """Abnar & Zuidema rollout.  attns: tuple of [1,H,T,T]; returns CLS->patch relevance [M]."""
    T = attns[0].shape[-1]
    roll = torch.eye(T, device=attns[0].device)
    for a in attns:
        a = a.mean(1)[0]
        a = a + torch.eye(T, device=a.device)
        a = a / a.sum(-1, keepdim=True)
        roll = a @ roll
    return roll[0, 1 + R:].cpu().numpy()


def proxies(raw224):
    """Independent structural proxies from the ORIGINAL (pre-AMME) image."""
    im = cv2.GaussianBlur(raw224, (3, 3), 0)
    canny = cv2.Canny(im, 50, 150).astype(np.float32)
    gx, gy = cv2.Sobel(im.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(im.astype(np.float32), cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    f = im.astype(np.float32)
    var = np.maximum(cv2.blur(f * f, (7, 7)) - cv2.blur(f, (7, 7)) ** 2, 0)
    return dict(canny=canny, gradient=grad, local_variance=var)


def pearson(a, b):
    a, b = a.ravel(), b.ravel()
    return np.nan if a.std() < 1e-8 or b.std() < 1e-8 else float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="e.g. runs/full/seed42 (needs config.json + best.pt)")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--n", type=int, default=8, help="number of figures")
    ap.add_argument("--n-corr", type=int, default=200, help="test images for the proxy-correlation study")
    ap.add_argument("--out", default="explain")
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    A = argparse.Namespace(**cfg["args"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    enc = FrozenEncoder(A.encoder, eager=True).to(dev)           # eager attention -> attentions are returned
    head = MorphoGraphHead(enc.dim, 4, A.K, A.k, A.hid, A.layers, tuple(A.weights), A.select, A.graph,
                           not A.no_gate, A.score_temp, dropout=A.dropout).to(dev)
    head.load_state_dict(torch.load(run / "best.pt", map_location=dev)); head.eval()
    g = enc.grid(224)

    amme = AMME(**{**cfg["amme"], "tile": tuple(cfg["amme"]["tile"])}) if cfg["amme"] else None
    df = pd.read_csv(a.splits)
    ds = MRIDataset(df[df.split == "test"], train=False, amme=amme)
    rng = np.random.RandomState(0)
    order = rng.permutation(len(ds))

    rows = []
    for n, i in enumerate(order[:max(a.n, a.n_corr)]):
        x, y, _ = ds[int(i)]
        x = x.unsqueeze(0).to(dev)
        cls, tok, attn = enc(x, return_attn=True)
        with torch.enable_grad():
            o = head(tok, cls, return_aux=True)
            pred = int(o["logits"].argmax(1))
            o["h"].retain_grad()
            o["logits"][0, pred].backward()
        idx = o["idx"][0].cpu().numpy()
        H_att = norm01(tokens_to_map(attention_rollout(attn, enc.R), np.arange(g * g), g))
        H_graph = norm01(tokens_to_map(o["h"].grad[0].norm(dim=-1).cpu().numpy(), idx, g))
        H_morph = norm01(tokens_to_map(o["q"][0].detach().cpu().numpy()[idx], idx, g))
        H_final = (H_att + H_graph + H_morph) / 3.0              # equal weights, Eq. 'fused_explanation'

        raw = cv2.resize(ds.raw(int(i)), (224, 224))
        # random Top-K control with the same geometry (K random tokens, random relevance)
        ridx = rng.choice(g * g, len(idx), replace=False)
        H_rand = norm01(tokens_to_map(rng.rand(len(idx)), ridx, g))
        for pname, P in proxies(raw).items():
            rows.append(dict(image=int(i), proxy=pname, morph=pearson(H_morph, P), random_topk=pearson(H_rand, P),
                             attention=pearson(H_att, P), graph=pearson(H_graph, P)))
        if n < a.n:
            fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
            for axx, (t, im, cm) in zip(ax, [("MRI (input)", raw, "gray"), ("Attention rollout", H_att, "jet"),
                                              ("Graph-node importance", H_graph, "jet"), ("Morphology relevance", H_morph, "jet"),
                                              ("Fused", H_final, "jet")]):
                axx.imshow(raw, cmap="gray")
                if cm == "jet":
                    axx.imshow(im, cmap="jet", alpha=0.45)
                else:
                    axx.imshow(im, cmap="gray")
                axx.set_title(t, fontsize=9); axx.axis("off")
            ax[0].set_title(f"true={CLASSES[y]} pred={CLASSES[pred]}", fontsize=9)
            fig.tight_layout(); fig.savefig(out / f"explain_{n:02d}.png", dpi=170); plt.close(fig)

    df_c = pd.DataFrame(rows)
    df_c.to_csv(out / "proxy_correlation_raw.csv", index=False)
    summ = df_c.groupby("proxy")[["morph", "random_topk", "attention", "graph"]].agg(["mean", "std"])
    summ.to_csv(out / "proxy_correlation.csv")
    print(summ.round(3))


if __name__ == "__main__":
    main()
