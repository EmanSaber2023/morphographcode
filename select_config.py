"""Choose hyper-parameters (e.g. K, k) on the VALIDATION split only -- never on the independent test set.

  python select_config.py --runs runs --pattern "K*_k*"
Ranks configurations by mean validation accuracy over seeds (ties -> lower validation NLL).
Only AFTER choosing, report the chosen configuration on the independent test set.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import macro_metrics, nll

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--pattern", default="K*_k*")
a = ap.parse_args()
rows = []
for d in sorted(Path(a.runs).glob(a.pattern)):
    acc, nl = [], []
    for f in d.glob("seed*/preds.npz"):
        z = np.load(f, allow_pickle=True)
        acc.append(macro_metrics(z["y_val"], z["logits_val"].argmax(1))[0]["acc"])
        nl.append(nll(z["logits_val"], z["y_val"]))
    if acc:
        rows.append(dict(config=d.name, seeds=len(acc), val_acc_mean=np.mean(acc),
                         val_acc_sd=np.std(acc, ddof=1) if len(acc) > 1 else 0.0, val_nll=np.mean(nl)))
t = pd.DataFrame(rows).sort_values(["val_acc_mean", "val_nll"], ascending=[False, True])
print(t.to_string(index=False))
t.to_csv(Path(a.runs) / "config_selection_validation.csv", index=False)
