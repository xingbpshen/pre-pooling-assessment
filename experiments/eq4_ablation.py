"""EQ4 on Toy: pooling-effect prediction accuracy (pep-acc.) of the full score
and of its first-order term alone, as the recipient's size n1 grows, with 95%
bootstrap intervals over trials."""
import time
import numpy as np
from dataset import Toy
from function import score_trial
from utils.metrics import mean_ci
from utils.report import fmt_ci, print_table

N1_GRID = [25, 50, 100, 200, 400, 800, 1600]


def run(n_trials=1500):
    t0 = time.time()
    hits = {n1: ([], []) for n1 in N1_GRID}
    for n1, trial in Toy().ablation_trials(N1_GRID, n_trials):
        r = score_trial(*trial)
        hits[n1][0].append(np.sign(r["full"]) == np.sign(r["D"]))
        hits[n1][1].append(np.sign(r["first_order"]) == np.sign(r["D"]))
    print(f"Toy ablation done ({time.time() - t0:.0f}s)", flush=True)
    rows = [[n1, fmt_ci(mean_ci(full)), fmt_ci(mean_ci(fo))]
            for n1, (full, fo) in hits.items()]
    print_table("EQ4 (Toy, s = 4): pep-acc. [95% CI]",
                ["n1", "Full score (ours)", "First-order term"], rows)
