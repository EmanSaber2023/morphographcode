"""Aggregate saved predictions -> paper tables/figures + the statistics the reviewers asked for.

  python evaluate.py --runs runs --models dino_cls full --names "DINOv3+Classifier" "DINOv3-MorphoGraph" \
                     --out results --ref full
Outputs (in --out): per_seed_accuracy.csv (with k/N), summary_metrics.csv, calibration.csv, ci_accuracy.csv,
                    paired_tests.csv, confusion_<model>.png, roc_<model>.png, reliability_<model>.png, boxplot_accuracy.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import (calibration_report, confusion, holm, macro_metrics, mcnemar_exact, paired_bootstrap,
                     paired_wilcoxon, roc_auc_ovr, softmax, t_ci)

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def load(runs, tag):
    out = {}
    for d in sorted(Path(runs, tag).glob("seed*")):
        f = d / "preds.npz"
        if f.exists():
            out[int(d.name[4:])] = np.load(f, allow_pickle=True)
    assert out, f"no predictions for {tag}"
    return out


def plot_cm(cm, title, f):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=30); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(f, dpi=200); plt.close(fig)


def plot_reliability(lt, yt, T, f, bins=15):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for name, t in (("uncalibrated", 1.0), (f"temperature-scaled (T*={T:.2f})", T)):
        p = softmax(lt, t)
        conf, ok = p.max(1), (p.argmax(1) == yt)
        edges = np.linspace(0, 1, bins + 1)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 0:
                xs.append(conf[m].mean()); ys.append(ok[m].mean())
        ax.plot(xs, ys, "o-", label=name)
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(f, dpi=200); plt.close(fig)


def plot_roc(curves, aucs, f):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for c, ((fpr, tpr, _), a) in enumerate(zip(curves, aucs)):
        ax.plot(fpr, tpr, label=f"{CLASSES[c]} (AUC={a:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--models", nargs="+", required=True, help="run tags")
    ap.add_argument("--names", nargs="+", default=None, help="display names (same order)")
    ap.add_argument("--ref", default=None, help="reference tag for paired tests (usually the proposed model)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    names = dict(zip(a.models, a.names or a.models))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    data = {m: load(a.runs, m) for m in a.models}
    per_seed, summ, calib, cis = [], [], [], []
    for m, runs in data.items():
        rows, cal_rows = [], []
        for s, z in runs.items():
            met, cm = macro_metrics(z["y_test"], z["logits_test"].argmax(1))
            rows.append(dict(model=names[m], seed=s, **met))
            cr = calibration_report(z["logits_val"], z["y_val"], z["logits_test"], z["y_test"])
            cal_rows.append(dict(model=names[m], seed=s, T=cr["T"],
                                 **{f"{k}_{n}": v for n in ("before", "after") for k, v in cr[n].items()}))
        df = pd.DataFrame(rows)
        per_seed.append(df)
        calib.append(pd.DataFrame(cal_rows))
        d = {"model": names[m], "runs": len(df)}
        for k in ("acc", "ppv", "se", "sp", "f1"):
            d[k] = f"{df[k].mean():.2f} ± {df[k].std(ddof=1) if len(df) > 1 else 0:.2f}"
        summ.append(d)
        mu, lo, hi = t_ci(df.acc.values)
        cis.append(dict(model=names[m], mean=mu, ci_low=lo, ci_high=hi, note="t-CI over training seeds (NOT sampling uncertainty)"))

        # figures: first seed = representative run
        s0 = sorted(runs)[0]; z = runs[s0]
        _, cm = macro_metrics(z["y_test"], z["logits_test"].argmax(1))
        plot_cm(cm, f"{names[m]} (seed {s0})", out / f"confusion_{m}.png")
        T0 = float(calib[-1].loc[calib[-1].seed == s0, "T"].iloc[0])
        curves, aucs = roc_auc_ovr(softmax(z["logits_test"], T0), z["y_test"])
        plot_roc(curves, aucs, out / f"roc_{m}.png")
        plot_reliability(z["logits_test"], z["y_test"], T0, out / f"reliability_{m}.png")

    ps = pd.concat(per_seed)
    ps["correct/N"] = ps.correct.astype(str) + "/" + ps.n.astype(str)
    ps.to_csv(out / "per_seed_accuracy.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "summary_metrics.csv", index=False)
    cal = pd.concat(calib)
    cal.to_csv(out / "calibration.csv", index=False)
    cal.drop(columns="seed").groupby("model").agg(["mean", "std"]).to_csv(out / "calibration_summary.csv")
    pd.DataFrame(cis).to_csv(out / "ci_accuracy.csv", index=False)

    fig, ax = plt.subplots(figsize=(1.8 * len(a.models) + 2, 4))
    ax.boxplot([ps[ps.model == names[m]].acc.values for m in a.models])
    ax.set_xticklabels([names[m] for m in a.models], rotation=20)   # (kwarg 'labels' was renamed across matplotlib versions)
    ax.set_ylabel("Test accuracy (%)"); fig.tight_layout()
    fig.savefig(out / "boxplot_accuracy.png", dpi=200); plt.close(fig)

    # ---- paired tests against the reference model (same seed = same replicate) -------------------
    if a.ref:
        rows = []
        for m in a.models:
            if m == a.ref:
                continue
            seeds = sorted(set(data[a.ref]) & set(data[m]))
            for s in seeds:
                za, zb = data[a.ref][s], data[m][s]
                assert (za["y_test"] == zb["y_test"]).all() and (za["paths_test"] == zb["paths_test"]).all(), "test sets differ"
                ca = (za["logits_test"].argmax(1) == za["y_test"]).astype(int)
                cb = (zb["logits_test"].argmax(1) == zb["y_test"]).astype(int)
                diff, lo, hi = paired_bootstrap(ca, cb, a.n_boot, seed=s)
                b, c, p = mcnemar_exact(ca, cb)
                rows.append(dict(ref=names[a.ref], cmp=names[m], seed=s, diff_pp=diff, ci_low=lo, ci_high=hi,
                                 ref_right_cmp_wrong=b, ref_wrong_cmp_right=c, mcnemar_p=p))
            accs_a = [macro_metrics(data[a.ref][s]["y_test"], data[a.ref][s]["logits_test"].argmax(1))[0]["acc"] for s in seeds]
            accs_b = [macro_metrics(data[m][s]["y_test"], data[m][s]["logits_test"].argmax(1))[0]["acc"] for s in seeds]
            rows.append(dict(ref=names[a.ref], cmp=names[m], seed="seed-level Wilcoxon", diff_pp=np.mean(accs_a) - np.mean(accs_b),
                             wilcoxon_p=paired_wilcoxon(accs_a, accs_b) if len(seeds) > 1 else np.nan))
        t = pd.DataFrame(rows)
        mask = t.seed != "seed-level Wilcoxon"
        t.loc[mask, "mcnemar_p_holm"] = holm(t.loc[mask, "mcnemar_p"].values)
        t.to_csv(out / "paired_tests.csv", index=False)
        print(t.to_string())
    print(pd.DataFrame(summ).to_string()); print("saved to", out)


if __name__ == "__main__":
    main()
