"""Evaluation metrics with bootstrap intervals over trials."""
import numpy as np


def auroc(score, label):
    """Probability that a random hurt trial scores above a random help trial."""
    s = np.asarray(score, float)
    y = np.asarray(label, bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auroc_ci(score, label, B=1000, seed=0):
    """AUROC with a 95% percentile bootstrap interval over trials."""
    s = np.asarray(score, float)
    y = np.asarray(label, bool)
    rng = np.random.default_rng(seed)
    boot = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, len(s), len(s))
        boot[i] = auroc(s[idx], y[idx])
    lo, hi = np.percentile(boot[np.isfinite(boot)], [2.5, 97.5])
    return auroc(s, y), lo, hi


def sign_accuracy(score, effect):
    """Pooling-effect prediction accuracy: the score's sign matches the measured effect's."""
    return float(np.mean(np.sign(score) == np.sign(effect)))


def mean_ci(vals, B=1000, seed=0):
    """Mean with a 95% percentile bootstrap interval over trials."""
    v = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    boot = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def rate_ci(indicator, B=1000, seed=0):
    """Percentage of trials with the indicator, with a 95% percentile bootstrap interval."""
    ind = np.asarray(indicator, bool)
    idx = np.random.default_rng(seed).integers(0, len(ind), size=(B, len(ind)))
    lo, hi = np.percentile(ind[idx].mean(axis=1) * 100, [2.5, 97.5])
    return float(ind.mean() * 100), float(lo), float(hi)
