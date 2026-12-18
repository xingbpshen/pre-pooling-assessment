"""EQ2 on Waterbirds: pooling-effect prediction accuracy (pep-acc.) on committed
and abstained trials at fixed donor shortcut strengths s. Accuracy on abstained
trials is counterfactual: it is what following the score's sign would have
scored had the rule been forced to decide."""
import time
import numpy as np
from dataset import Waterbirds
from function import score_trial, bootstrap_eps, committed
from utils.metrics import sign_accuracy
from utils.report import fmt_ci, print_table

S_GRID = [0.55, 0.65, 0.75, 0.85, 0.95]


def trials_at(wb, s, n_trials=1500, seed=0):
    """Trials at a fixed donor strength s. The bootstrap shares the trial generator."""
    rng = np.random.default_rng(seed)
    S, E, D = [], [], []
    for _ in range(n_trials):
        try:
            Xf, yf, Xv, yv, Xe, ye, Xm, ym = wb.draw_trial(s, rng)
        except ValueError:
            continue
        r = score_trial(Xf, yf, Xv, yv, Xe, ye, Xm, ym, wb.ridge)
        eps = bootstrap_eps(Xf, yf, Xv, yv, r["gM"], len(ym), rng, wb.ridge)
        if np.isnan(eps):
            continue
        S.append(r["full"]); E.append(eps); D.append(r["D"])
    return np.array(S), np.array(E), np.array(D)


def pep_acc(S, E, D):
    c = committed(S, E)
    return (sign_accuracy(S[c], D[c]) if c.any() else np.nan,
            sign_accuracy(S[~c], D[~c]) if (~c).any() else np.nan)


def with_ci(S, E, D, B=1000, seed=0):
    """Point estimates and 95% intervals; the committed/abstained split is
    recomputed on every resample."""
    rng = np.random.default_rng(seed)
    boot = np.array([pep_acc(S[i], E[i], D[i])
                     for i in (rng.integers(0, len(D), len(D)) for _ in range(B))])
    out = []
    for j, pt in enumerate(pep_acc(S, E, D)):
        b = boot[:, j][np.isfinite(boot[:, j])]
        out.append((pt, *np.percentile(b, [2.5, 97.5])))
    return out


def run():
    wb = Waterbirds()
    rows = []
    for s in S_GRID:
        t0 = time.time()
        S, E, D = trials_at(wb, s)
        cm, ab = with_ci(S, E, D)
        rows.append([f"{s:.2f}", fmt_ci(cm), fmt_ci(ab)])
        print(f"s={s} done ({time.time() - t0:.0f}s)", flush=True)
    print_table("EQ2 (Waterbirds): pep-acc. [95% CI], k = 1",
                ["s", "Committed", "Abstained"], rows)
