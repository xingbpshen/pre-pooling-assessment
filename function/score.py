"""Pooling-effect score and the measured pooling effect."""
import numpy as np
from models.logistic import fit, grads, fisher, log_loss


def recipient_message(Xv, yv, th, b, F):
    """w_hat: the recipient's validation gradient, scaled by its diagonal Fisher."""
    return grads(Xv, yv, th, b).mean(axis=0) / F


def donor_gradient(Xm, ym, th, b):
    """g_M: the donor's summed gradient at the recipient's parameters."""
    return grads(Xm, ym, th, b).sum(axis=0)


def first_order(w, gM):
    return -float(np.dot(w, gM))


def full_score(w, gM, F, n1, m):
    """Estimated pooling effect: first-order term plus curvature term.
    Positive means pooling is predicted to hurt."""
    alpha = m / (n1 + m)
    fo = (alpha / m) * first_order(w, gM)
    curv = 0.5 * (alpha / m) ** 2 * float(np.sum(gM ** 2 / F))
    return fo + curv


def true_effect(Xf, yf, Xm, ym, Xe, ye, th, b, ridge=None):
    """Loss change on a fresh recipient fold after refitting on the pooled data.
    Positive means pooling hurts."""
    thp, bp = fit(np.vstack([Xf, Xm]), np.concatenate([yf, ym]), ridge)
    return log_loss(Xe, ye, thp, bp) - log_loss(Xe, ye, th, b)


def score_trial(Xf, yf, Xv, yv, Xe, ye, Xm, ym, ridge=None):
    """Everything the protocol computes for one trial."""
    n1, m = len(yf), len(ym)
    fr = 1e-6 if ridge is None else ridge
    th, b = fit(Xf, yf, ridge)
    F = fisher(Xf, th, b, fr)
    w = recipient_message(Xv, yv, th, b, F)
    gM = donor_gradient(Xm, ym, th, b)
    return dict(full=full_score(w, gM, F, n1, m), first_order=first_order(w, gM),
                gM=gM, D=true_effect(Xf, yf, Xm, ym, Xe, ye, th, b, ridge))
