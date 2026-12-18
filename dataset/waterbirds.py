"""Waterbirds: the label is waterbird vs landbird and the shortcut is a water vs
land background. The recipient is label- and background-balanced; in the donor
a fraction s of the images have the background that agrees with the label."""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from utils.paths import WATERBIRDS_DIR, WATERBIRDS_FEATURES
from utils.rng import skip_draws
from .base import Setup

CELLS = [(0, 0), (0, 1), (1, 0), (1, 1)]            # (background, label)


def load_metadata():
    return pd.read_csv(os.path.join(WATERBIRDS_DIR, "metadata.csv"))


class Waterbirds(Setup):
    name, ridge, boot_seed = "Waterbirds", 0.01, 10005

    def __init__(self):
        if not os.path.exists(WATERBIRDS_FEATURES):
            raise FileNotFoundError(f"{WATERBIRDS_FEATURES} not found; run `python main.py features` first")
        meta = load_metadata()
        d = np.load(WATERBIRDS_FEATURES)
        assert (d["ids"] == meta["img_id"].to_numpy()).all(), "features do not match metadata.csv"
        emb = np.asarray(d["emb"], dtype=np.float32)
        ref = np.random.default_rng(0).choice(len(emb), size=5000, replace=False)
        X = PCA(n_components=8, random_state=0).fit(emb[ref]).transform(emb).astype(np.float32)
        place, y = meta["place"].to_numpy(), meta["y"].to_numpy()
        self.cells = {c: X[(place == c[0]) & (y == c[1])].astype(np.float64) for c in CELLS}

    def draw(self, used, n, s, rng):
        """n label-balanced images, a fraction s with the label-agreeing background."""
        npos = n // 2
        nneg = n - npos
        plan = {(1, 1): int(round(s * npos)), (0, 1): npos - int(round(s * npos)),
                (0, 0): int(round(s * nneg)), (1, 0): nneg - int(round(s * nneg))}
        Xs, ys = [], []
        for c, k in plan.items():
            if k == 0:
                continue
            avail = np.flatnonzero(~used[c])
            if len(avail) < k:
                raise ValueError(f"cell {c}: need {k}, have {len(avail)}")
            idx = rng.choice(avail, size=k, replace=False)
            used[c][idx] = True
            Xs.append(self.cells[c][idx])
            ys.append(np.full(k, c[1]))
        X, y = np.vstack(Xs), np.concatenate(ys)
        order = rng.permutation(len(y))
        return X[order], y[order]

    def draw_trial(self, s, rng, n1=100, n2=50, n_eval=300, m=200):
        used = {c: np.zeros(len(v), bool) for c, v in self.cells.items()}
        f = self.draw(used, n1, 0.5, rng)
        v = self.draw(used, n2, 0.5, rng)
        e = self.draw(used, n_eval, 0.5, rng)
        d = self.draw(used, m, s, rng)
        return (*f, *v, *e, *d)

    def trials(self, n_trials=1500, seed=0):
        """The donor is clean (s = 0.5) with probability 1/2, otherwise s ~ U(0.70, 0.95)."""
        rng = np.random.default_rng(seed)
        for _ in range(n_trials):
            s = 0.5 if rng.uniform() < 0.5 else rng.uniform(0.70, 0.95)
            try:
                t = self.draw_trial(s, rng)
            except ValueError:
                continue
            skip_draws(rng, (50, 200, 50, 200))
            yield t
