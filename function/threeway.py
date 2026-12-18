"""Bootstrap threshold and the three-way decision rule."""
import numpy as np
from models.logistic import fit, fisher
from .score import recipient_message, full_score


def bootstrap_eps(Xf, yf, Xv, yv, gM, m, rng, ridge=None, B=40):
    """Standard deviation of the score over B recipient-only resamples (the
    donor's gradient is held fixed). NaN if too few refits succeed."""
    n1, n2 = len(yf), len(yv)
    fr = 1e-6 if ridge is None else ridge
    vals = []
    for _ in range(B):
        i1 = rng.integers(0, n1, n1)
        i2 = rng.integers(0, n2, n2)
        try:
            tb, bb = fit(Xf[i1], yf[i1], ridge)
        except Exception:
            continue
        Fb = fisher(Xf[i1], tb, bb, fr)
        vals.append(full_score(recipient_message(Xv[i2], yv[i2], tb, bb, Fb), gM, Fb, n1, m))
    return float(np.std(vals)) if len(vals) > 5 else np.nan


def committed(score, eps, k=1.0):
    """Commit to a decision (pool or decline) only when |score| > k * eps; abstain otherwise."""
    return np.isfinite(eps) & (np.abs(score) > k * eps)
