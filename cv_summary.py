"""Summarise 5-fold CV run on the TRAINING POOL (independent test never involved).

  python cv_summary.py --runs runs --tags cv_dino_cls cv_full --names "DINOv3+Classifier" "DINOv3-MorphoGraph" --ref cv_full
Per model: metrics per fold, mean ± SD over folds, t-CI over folds, metrics on the pooled out-of-fold predictions.
With --ref: exact McNemar + paired bootstrap on the pooled out-of-fold predictions (aligned by image path).
(A fold-level Wilcoxon with 5 folds cannot go below p = 0.0625, so it is not used.)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import macro_metrics, mcnemar_exact, paired_bootstrap, t_ci


def load_oof(runs, tag, folds, seed):
    ys, ps, paths, per = [], [], [], []
    for f in range(folds):
        z = np.load(Path(runs) / f"{tag}_fold{f}" / f"seed{seed}" / "preds.npz", allow_pickle=True)
        pred = z["logits_test"].argmax(1)
        m, _ = macro_metrics(z["y_test"], pred)
        per.append(dict(fold=f, **m))
        ys.append(z["y_test"]); ps.append(pred); paths.append(z["paths_test"])
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(paths), pd.DataFrame(per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="results_cv")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = dict(zip(a.tags, a.names or a.tags))

    oof, rows, summ = {}, [], []
    for t in a.tags:
        y, p, paths, per = load_oof(a.runs, t, a.folds, a.seed)
        order = np.argsort(paths)
        oof[t] = (y[order], p[order], paths[order])
        per.insert(0, "model", names[t]); rows.append(per)
        pooled, _ = macro_metrics(y, p)
        mu, lo, hi = t_ci(per.acc.values)
        d = dict(model=names[t], folds=a.folds, n_oof=len(y))
        for k in ("acc", "ppv", "se", "sp", "f1"):
            d[k] = f"{per[k].mean():.2f} ± {per[k].std(ddof=1):.2f}"
        d.update(acc_ci95_over_folds=f"[{lo:.2f}, {min(hi, 100):.2f}]", pooled_oof_acc=f"{pooled['acc']:.2f}")
        summ.append(d)
    pd.concat(rows).to_csv(out / "cv_per_fold.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "cv_summary.csv", index=False)
    print(pd.DataFrame(summ).to_string())

    if a.ref:
        yr, pr, pathr = oof[a.ref]
        tests = []
        for t in a.tags:
            if t == a.ref:
                continue
            y2, p2, path2 = oof[t]
            assert (pathr == path2).all() and (yr == y2).all(), "out-of-fold sets differ between models"
            ca, cb = (pr == yr).astype(int), (p2 == y2).astype(int)
            b, c, pv = mcnemar_exact(ca, cb)
            d, lo, hi = paired_bootstrap(ca, cb, a.n_boot)
            tests.append(dict(ref=names[a.ref], cmp=names[t], diff_pp=d, ci_low=lo, ci_high=hi,
                              ref_right_cmp_wrong=b, ref_wrong_cmp_right=c, mcnemar_p=pv))
        pd.DataFrame(tests).to_csv(out / "cv_paired_tests.csv", index=False)
        print(pd.DataFrame(tests).to_string())


if __name__ == "__main__":
    main()
