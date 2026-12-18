"""EQ1: help-vs-hurt AUROC of the raw score, the three-way committed subset and
the first-order term, with 95% bootstrap intervals over trials."""
import time
import numpy as np
from dataset import SETUPS
from function import score_trial, bootstrap_eps, committed
from utils.metrics import auroc_ci
from utils.report import fmt_ci, print_table


def collect(setup):
    """Per-trial score S, first-order term FO, bootstrap threshold E and measured effect D."""
    brng = np.random.default_rng(setup.boot_seed)
    S, FO, E, D = [], [], [], []
    for Xf, yf, Xv, yv, Xe, ye, Xm, ym in setup.trials():
        r = score_trial(Xf, yf, Xv, yv, Xe, ye, Xm, ym, setup.ridge)
        S.append(r["full"]); FO.append(r["first_order"]); D.append(r["D"])
        E.append(bootstrap_eps(Xf, yf, Xv, yv, r["gM"], len(ym), brng, setup.ridge))
    return map(np.array, (S, FO, E, D))


def evaluate(setup):
    S, FO, E, D = collect(setup)
    hurt, c = D > 0, committed(S, E)
    return [setup.name, fmt_ci(auroc_ci(S, hurt)), fmt_ci(auroc_ci(S[c], hurt[c])), fmt_ci(auroc_ci(FO, hurt))]


def run(keys=("toy", "mnist", "waterbirds")):
    rows = []
    for k in keys:
        t0 = time.time()
        rows.append(evaluate(SETUPS[k]()))
        print(f"{rows[-1][0]} done ({time.time() - t0:.0f}s)", flush=True)
    print_table("EQ1: help-vs-hurt AUROC [95% CI]",
                ["Setup", "Raw score (ours)", "3-way committed (ours)", "First-order term"], rows)
