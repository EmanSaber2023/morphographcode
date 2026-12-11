"""Train one configuration over several seeds and save logits (val + test) for every seed.

Examples
  # full model
  python train.py --splits splits.csv --model morphograph --tag full --seeds 42 123 2026 3407 7777
  # controlled baseline (same frozen DINOv3, no AMME / selection / graph)
  python train.py --splits splits.csv --model dino_cls --amme 0 --tag dino_cls
  # ablations
  python train.py ... --model morphograph --amme 0 --tag full_noAMME
  python train.py ... --model morphograph --select random --tag randomK
  python train.py ... --model morphograph --graph none --tag nograph
  python train.py ... --model morphograph --lambda-proto 0 --tag noproto
  # end-to-end baselines (with / without AMME)
  python train.py ... --model resnet50 --amme 0 --tag resnet50
  # sensitivity
  python train.py ... --K 48 --k 5 --tag K48_k5
Add --cache-tokens for a fast mode (no augmentation, encoder tokens cached) -- this deviates from the paper protocol.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import get_amme, make_loaders
from models import DINOV3_DEFAULT, DinoClassifier, FrozenEncoder, MorphoGraphHead, build_baseline, n_params
from prep import CLASSES
from sklearn.model_selection import StratifiedGroupKFold

FROZEN = {"morphograph", "dino_cls"}


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--model", default="morphograph", choices=["morphograph", "dino_cls", "resnet50", "efficientnet_b0", "vit_b_16", "swin_t", "vig_ti"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 3407, 7777])
    ap.add_argument("--encoder", default=DINOV3_DEFAULT, help="HF id, or 'dummy' for a smoke test")
    # AMME
    ap.add_argument("--amme", type=int, default=1)
    ap.add_argument("--clahe-clip", type=float, default=2.0)
    ap.add_argument("--eta0", type=float, default=0.20)
    # head
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--hid", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--weights", type=float, nargs=3, default=[1 / 3, 1 / 3, 1 / 3], help="alpha beta gamma")
    ap.add_argument("--select", default="learned", choices=["learned", "random", "norm", "all"])
    ap.add_argument("--graph", default="knn", choices=["knn", "random", "none"])
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--score-temp", type=float, default=1.0, help="softmax temperature on morphology scores (paper: 1.0)")
    ap.add_argument("--lambda-proto", type=float, default=0.20)
    ap.add_argument("--tau-p", type=float, default=0.10)
    ap.add_argument("--dropout", type=float, default=0.1)
    # optimisation (paper Table 3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-tokens", action="store_true")
    ap.add_argument("--fold", type=int, default=-1, help="5-fold CV on the training pool: use this fold as the held-out fold (independent test excluded)")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def apply_fold(df, fold, seed=42):
    """5-fold CV on the TRAINING POOL only: fold k = test, the rest = train/val (80/20).
    The independent test rows are marked 'holdout' and are never loaded."""
    pool = df[df.split.isin(["train", "val"])]
    te = pool.fold == fold
    rest = pool[~te]
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)   # group-aware: no near-duplicate leaks train->val
    tr_i, va_i = next(iter(sg.split(rest, rest.label, rest.group)))
    out = df.copy()
    out["split"] = "holdout"
    out.loc[pool.index[te], "split"] = "test"
    out.loc[rest.index[tr_i], "split"], out.loc[rest.index[va_i], "split"] = "train", "val"
    return out


@torch.no_grad()
def collect(batch_iter, forward):
    logits, ys, ids = [], [], []
    for b in batch_iter:
        logits.append(forward(b).float().cpu())
        ys.append(b["y"].cpu())
        ids.append(b["ids"].cpu())
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), torch.cat(ids).numpy()


def run(a, seed, df, amme, dev):
    rd = Path(a.out) / a.tag / f"seed{seed}"
    if (rd / "preds.npz").exists() and not a.overwrite:
        print("skip (exists)", rd)
        return
    rd.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    frozen = a.model in FROZEN
    ds, ld = make_loaders(df, amme, a.bs, a.workers, cache_dir=Path(a.out) / "_cache", augment=not a.cache_tokens)

    enc, cache = None, None
    if frozen:
        enc = FrozenEncoder(a.encoder).to(dev)
        d = enc.dim
        if a.model == "morphograph":
            model = MorphoGraphHead(d, 4, a.K, a.k, a.hid, a.layers, tuple(a.weights), a.select, a.graph,
                                    not a.no_gate, a.score_temp, dropout=a.dropout)
        else:
            model = DinoClassifier(d, 4, a.hid, a.dropout)
        if a.cache_tokens:
            cache = {}
            for s in ["train", "val", "test"]:
                C, Tk, Y = [], [], []
                with torch.no_grad():
                    for x, y, _ in ld[s]:
                        c, t = enc(x.to(dev))
                        C.append(c.half().cpu()); Tk.append(t.half().cpu()); Y.append(y)
                cache[s] = dict(cls=torch.cat(C), tok=torch.cat(Tk), y=torch.cat(Y))
    else:
        model = build_baseline(a.model)
    model.to(dev)
    print(f"[{a.tag} | seed {seed}] trainable params: {n_params(model) / 1e6:.3f} M "
          f"(+ frozen encoder {n_params(enc, False) / 1e6:.1f} M)" if enc else f"trainable params: {n_params(model) / 1e6:.3f} M")

    def batches(split, shuffle):
        if cache is not None:
            c = cache[split]
            n = len(c["y"])
            order = torch.randperm(n) if shuffle else torch.arange(n)
            for s in range(0, n, a.bs):
                i = order[s:s + a.bs]
                yield dict(cls=c["cls"][i].to(dev).float(), tok=c["tok"][i].to(dev).float(), y=c["y"][i].to(dev), ids=i)
        else:
            for x, y, ids in ld[split]:
                x = x.to(dev)
                if frozen:
                    cls, tok = enc(x)
                    yield dict(cls=cls, tok=tok, y=y.to(dev), ids=ids)
                else:
                    yield dict(x=x, y=y.to(dev), ids=ids)

    def fwd(b, full=False):
        if not frozen:
            return {"logits": model(b["x"])}
        return model(b["tok"], b["cls"])

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    use_proto = a.model == "morphograph" and a.lambda_proto > 0
    best = dict(acc=-1, loss=1e9, ep=-1)
    hist, bad, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        model.train()
        tl, tn = 0.0, 0
        for b in batches("train", True):
            o = fwd(b)
            loss = F.cross_entropy(o["logits"], b["y"])
            if use_proto:
                loss = loss + a.lambda_proto * F.cross_entropy(model.proto_logits(o["z"], a.tau_p), b["y"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(b["y"]); tn += len(b["y"])
        sched.step()
        model.eval()
        lg, y, _ = collect(batches("val", False), lambda b: fwd(b)["logits"])
        vloss = F.cross_entropy(torch.from_numpy(lg), torch.from_numpy(y)).item()
        vacc = float((lg.argmax(1) == y).mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / tn, val_loss=vloss, val_acc=vacc, lr=sched.get_last_lr()[0]))
        print(f"ep {ep + 1:02d} train {tl / tn:.4f} | val loss {vloss:.4f} acc {vacc:.4f}")
        if vacc > best["acc"] + 1e-6 or (abs(vacc - best["acc"]) <= 1e-6 and vloss < best["loss"]):
            best, bad = dict(acc=vacc, loss=vloss, ep=ep + 1), 0
            torch.save(model.state_dict(), rd / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop")
                break
    train_time = time.time() - t0

    model.load_state_dict(torch.load(rd / "best.pt", map_location=dev))
    model.eval()
    lv, yv, _ = collect(batches("val", False), lambda b: fwd(b)["logits"])
    lt, yt, it = collect(batches("test", False), lambda b: fwd(b)["logits"])
    paths = df[df.split == "test"].path.to_numpy()[it]
    np.savez(rd / "preds.npz", logits_val=lv, y_val=yv, logits_test=lt, y_test=yt, paths_test=paths)
    pd.DataFrame(hist).to_csv(rd / "history.csv", index=False)
    json.dump(dict(args=vars(a), seed=seed, best=best, train_seconds=train_time,
                   amme=amme.params() if amme else None, classes=CLASSES,
                   trainable_params=n_params(model)), open(rd / "config.json", "w"), indent=2)
    c = int((lt.argmax(1) == yt).sum())
    print(f"==> TEST acc {c}/{len(yt)} = {100 * c / len(yt):.2f}% | best val ep {best['ep']} | {train_time / 60:.1f} min")


def main():
    a = get_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(a.splits)
    if a.fold >= 0:
        df = apply_fold(df, a.fold)
        a.tag = f"{a.tag}_fold{a.fold}"
    amme = get_amme(Path(a.out) / "_amme", df[df.split == "train"].path.tolist(), a.clahe_clip, a.eta0) if a.amme else None
    for s in a.seeds:
        run(a, s, df, amme, dev)


if __name__ == "__main__":
    main()
