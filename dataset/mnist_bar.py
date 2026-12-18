"""MNIST-Bar: the label is digit >= 5. A bar is painted into the top image rows;
its intensity is independent of the label at the recipient and label-correlated
with strength a at the donor."""
import numpy as np
from sklearn.decomposition import PCA
from utils.paths import MNIST_DIR
from utils.rng import skip_draws
from .base import Setup

BAR_PIX = 3 * 28
EVAL_POOL = 20000


def load_mnist():
    from torchvision.datasets import MNIST
    ds = MNIST(root=MNIST_DIR, train=True, download=False)
    flat = ds.data.numpy().astype(np.float64).reshape(len(ds.data), -1) / 255.0
    return flat, (ds.targets.numpy() >= 5).astype(int)


def paint(rows, bar):
    out = rows.copy()
    out[:, :BAR_PIX] = np.clip(bar, 0.0, 1.0)[:, None]
    return out


class MnistBar(Setup):
    name, ridge, boot_seed = "MNIST-Bar", None, 10001

    def __init__(self):
        self.flat, self.y = load_mnist()
        perm = np.random.default_rng(0).permutation(len(self.flat))
        self.trial_pool, self.eval_pool = perm[EVAL_POOL:], perm[:EVAL_POOL]
        r = np.random.default_rng(7)
        idx = r.choice(self.trial_pool, size=5000, replace=False)
        self.proj = PCA(n_components=8, random_state=0).fit(
            paint(self.flat[idx], r.normal(0.5, 0.15, size=5000)))

    def fold(self, pool, n, a, rng, clean=True):
        idx = rng.choice(pool, size=n, replace=False)
        y = self.y[idx]
        bar = rng.normal(0.5, 0.15, size=n) if clean else rng.normal(0.5 + a * (2 * y - 1), 0.10, size=n)
        return self.proj.transform(paint(self.flat[idx], bar)), y

    def trials(self, n_trials=2000, n1=400, n2=200, n_eval=2000, m=1600, seed=0):
        rng, eval_rng = np.random.default_rng(seed), np.random.default_rng(999)
        for _ in range(n_trials):
            a = rng.uniform(0.0, 0.08)
            f = self.fold(self.trial_pool, n1, 0.0, rng)
            v = self.fold(self.trial_pool, n2, 0.0, rng)
            d = self.fold(self.trial_pool, m, a, rng, clean=False)
            e = self.fold(self.eval_pool, n_eval, 0.0, eval_rng)
            skip_draws(rng, (n2, m, n2, m))
            yield (*f, *v, *e, *d)
