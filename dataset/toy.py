"""Toy: the label depends on the causal features x only; the donor adds a
shortcut feature z whose coefficient s is drawn per trial."""
import numpy as np
from utils.rng import skip_draws
from .base import Setup

COEF = np.array([1.5, -1.0, 0.8])
Z_STD_RECIPIENT = 0.4
Z_STD_DONOR = 1.0
ABLATION_EVAL = 20000


def center(n, s, z_std, rng):
    x = rng.normal(0, np.ones(3), size=(n, 3))
    z = rng.normal(0, z_std, size=(n, 1))
    p = 1 / (1 + np.exp(-(x @ COEF + z @ np.array([s]))))
    y = (rng.uniform(size=n) < p).astype(int)
    return np.hstack([x, z]), y


class Toy(Setup):
    name, ridge, boot_seed = "Toy", None, 10000

    def trials(self, n_trials=2000, n1=400, n2=200, n_eval=20000, m=1600, seed=0):
        rng, eval_rng = np.random.default_rng(seed), np.random.default_rng(999)
        for _ in range(n_trials):
            s = rng.uniform(-5.0, 5.0)
            f = center(n1, 0.0, Z_STD_RECIPIENT, rng)
            v = center(n2, 0.0, Z_STD_RECIPIENT, rng)
            d = center(m, s, Z_STD_DONOR, rng)
            e = center(n_eval, 0.0, Z_STD_RECIPIENT, eval_rng)
            skip_draws(rng, (n2, m, n2, m))
            yield (*f, *v, *e, *d)

    def ablation_trials(self, n1_grid, n_trials=1500, s=4.0):
        """EQ4: the donor's shortcut strength is fixed at s and the recipient's
        size n1 varies, with n2 = max(50, n1/2) and m = 4 n1. Yields (n1, trial)."""
        eval_rng = np.random.default_rng(999)            # shared across the whole grid
        for n1 in n1_grid:
            m, n2 = max(50, round(4.0 * n1)), max(50, n1 // 2)
            rng = np.random.default_rng(n1)
            for _ in range(n_trials):
                f = center(n1, 0.0, Z_STD_RECIPIENT, rng)
                v = center(n2, 0.0, Z_STD_RECIPIENT, rng)
                d = center(m, s, Z_STD_DONOR, rng)
                e = center(ABLATION_EVAL, 0.0, Z_STD_RECIPIENT, eval_rng)
                yield n1, (*f, *v, *e, *d)
                # The full experiment also runs a second variant on the same
                # generators; drawing its data keeps these trials identical.
                for n, r in ((n1, rng), (n2, rng), (m, rng), (ABLATION_EVAL, eval_rng)):
                    center(n, 0.0, 1.0, r)
