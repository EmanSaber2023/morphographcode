"""Numpy/scipy-only metrics: macro one-vs-rest metrics, temperature scaling, ECE/NLL/Brier, ROC, paired tests."""
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def confusion(y, p, C=4):
    m = np.zeros((C, C), dtype=int)
    np.add.at(m, (y, p), 1)
    return m


def macro_metrics(y, p, C=4):
    """Paper Eq. 40-46: accuracy over all samples; PPV/SE/SP/F1 one-vs-rest, then macro-averaged."""
    cm = confusion(y, p, C)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    ppv, se, sp = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1), tn / np.maximum(tn + fp, 1)
    f1 = 2 * ppv * se / np.maximum(ppv + se, 1e-12)
    return dict(acc=100 * tp.sum() / cm.sum(), ppv=100 * ppv.mean(), se=100 * se.mean(), sp=100 * sp.mean(),
                f1=100 * f1.mean(), correct=int(tp.sum()), n=int(cm.sum())), cm


def nll(logits, y, T=1.0):
    return float(-np.log(softmax(logits, T)[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits_val, y_val):
    """T* = argmin_T NLL on the VALIDATION set (Eq. 51).  Optimised over log T."""
    r = minimize_scalar(lambda lt: nll(logits_val, y_val, np.exp(lt)), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(out)


def brier(probs, y):
    oh = np.eye(probs.shape[1])[y]
    return float(((probs - oh) ** 2).sum(1).mean())


def calibration_report(lv, yv, lt, yt, bins=15):
    T = fit_temperature(lv, yv)
    r = {}
    for name, t in (("before", 1.0), ("after", T)):
        p = softmax(lt, t)
        r[name] = dict(ece=ece(p, yt, bins), nll=nll(lt, yt, t), brier=brier(p, yt))
    r["T"] = T
    return r


def roc_auc_ovr(probs, y):
    from sklearn.metrics import roc_auc_score, roc_curve
    C = probs.shape[1]
    curves = [roc_curve((y == c).astype(int), probs[:, c]) for c in range(C)]
    aucs = [roc_auc_score((y == c).astype(int), probs[:, c]) for c in range(C)]
    return curves, aucs


# ---------------- run-level and paired statistics ----------------
def t_ci(x, conf=0.95):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    h = stats.sem(x) * stats.t.ppf((1 + conf) / 2, len(x) - 1)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def paired_bootstrap(ca, cb, n_boot=10000, seed=0):
    """Paired bootstrap over TEST IMAGES for acc(A) - acc(B) in percentage points. ca/cb: 0/1 correctness vectors."""
    rng = np.random.RandomState(seed)
    d = ca.astype(float) - cb.astype(float)
    idx = rng.randint(0, len(d), (n_boot, len(d)))
    boots = 100 * d[idx].mean(1)
    return 100 * d.mean(), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(ca, cb):
    """Exact two-sided McNemar on paired correctness.  b: A right/B wrong, c: A wrong/B right."""
    b, c = int(((ca == 1) & (cb == 0)).sum()), int(((ca == 0) & (cb == 1)).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_wilcoxon(a, b):
    """With n=5 pairs the smallest exact two-sided p is 0.0625 -> cannot reach 0.05 (use CV with >=6 folds)."""
    return float(stats.wilcoxon(a, b, method="exact").pvalue)
