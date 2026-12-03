"""Shared statistics for the revision R1 analyses (reports/PREDECLARED_revision_r1.md, Parts B and E)."""
import numpy as np
from scipy import stats

SPLIT = "reports/revision_r1/threshold_split.npz"
PI = 0.01


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def halves(key):
    s = np.load(SPLIT)
    return s[f"{key}_V"], s[f"{key}_T"]


def threshold_f1(s, y):
    """Rule F: threshold (decision s >= t) maximizing F1 on the calibration records."""
    order = np.argsort(-s, kind="mergesort")
    ss, yy = s[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1]      # end of each group of tied scores
    P = yy.sum()
    f1 = 2 * tp[last] / (2 * tp[last] + fp[last] + (P - tp[last]))
    return float(ss[last[np.argmax(f1)]])


def threshold_fpr(s, y, budget=0.01):
    """Rule P: lowest threshold (decision s >= t) whose FPR on the calibration benign records is <= budget."""
    ben = np.sort(s[y == 0])[::-1]
    cand = np.unique(s)[::-1]                                    # descending
    best = np.inf
    for t in cand:
        if (ben >= t).mean() <= budget:
            best = t
        else:
            break
    return float(best)


def rates(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, recall=rec, fpr=fpr, precision=prec, f1=f1,
                prec_at_1pct=precision_at(rec, fpr, 0.01), prec_at_01pct=precision_at(rec, fpr, 0.001))


def precision_at(tpr, fpr, pi):
    return pi * tpr / (pi * tpr + (1 - pi) * fpr) if tpr + fpr > 0 else 0.0


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    p = float(stats.ttest_rel(a, b).pvalue) if n > 1 and d.std() > 0 else 1.0
    try:
        pw = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        pw = 1.0
    return dict(a=float(a.mean()), b=float(b.mean()), diff=float(d.mean()), ci95=float(h), p=p, p_wilcoxon=pw,
                n=n, d_z=float(d.mean() / d.std(ddof=1)) if n > 1 and d.std() > 0 else 0.0)


class AUCBoot:
    """Weighted AUC for record-resampling bootstrap: precompute tie groups once per score vector."""

    def __init__(self, s, y):
        self.y = y.astype(bool)
        u, self.inv = np.unique(s, return_inverse=True)
        self.G = len(u)

    def auc(self, w):
        pos = np.bincount(self.inv, weights=w * self.y, minlength=self.G)
        neg = np.bincount(self.inv, weights=w * ~self.y, minlength=self.G)
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def weighted_f1(pred, y, w):
    tp = (w * ((pred == 1) & (y == 1))).sum(); fp = (w * ((pred == 1) & (y == 0))).sum()
    fn = (w * ((pred == 0) & (y == 1))).sum()
    return float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def hierarchical_bootstrap(A, B, y, metric="auc", B_reps=2000, seed=2026):
    """95% percentile interval of mean over seeds of (A - B). A, B: lists over seeds of per-record scores
    (metric 'auc') or decisions (metric 'f1'), all on the same test records y. Each replicate resamples seeds
    with replacement and test records with replacement stratified by class (shared by both arms and all seeds)."""
    rng = np.random.default_rng(seed)
    n = len(A)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if metric == "auc":
        fa = [AUCBoot(a, y) for a in A]
        fb = [AUCBoot(b, y) for b in B]
        f = lambda i, w: fa[i].auc(w) - fb[i].auc(w)
    else:
        f = lambda i, w: weighted_f1(A[i], y, w) - weighted_f1(B[i], y, w)
    ones = np.ones(len(y))
    point = float(np.mean([f(i, ones) for i in range(n)]))
    reps = np.empty(B_reps)
    for r in range(B_reps):
        w = np.bincount(np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))], minlength=len(y)).astype(float)
        seeds = rng.integers(0, n, n)
        reps[r] = np.mean([f(i, w) for i in seeds])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return dict(point=point, lo=float(lo), hi=float(hi))
