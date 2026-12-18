"""EQ3 on Waterbirds: danger and over-caution rates of the three-way rule as the
multiplier k varies, on the EQ1 trials, as percentages of all trials.
  danger       = the rule commits to pooling while pooling truly hurts
  over-caution = the rule commits to declining while pooling truly helps"""
import time
import numpy as np
from dataset import Waterbirds
from experiments.eq1_auroc import collect
from utils.metrics import rate_ci
from utils.report import print_table

K_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]


def fmt_pct(t):
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


def run():
    t0 = time.time()
    S, _, E, D = collect(Waterbirds())
    print(f"Waterbirds done ({time.time() - t0:.0f}s)", flush=True)
    ok = np.isfinite(E)
    rows = []
    for k in K_GRID:
        danger = ok & (S < -k * E) & (D > 0)
        overc = ok & (S > k * E) & (D < 0)
        rows.append([f"{k:.2f}", fmt_pct(rate_ci(danger)), fmt_pct(rate_ci(overc))])
    print_table("EQ3 (Waterbirds): % of all trials [95% CI]",
                ["k", "Danger %", "Over-caution %"], rows)
