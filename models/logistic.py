"""Logistic regression and the quantities the score needs from it."""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression


def fit(X, y, ridge=None):
    """ridge=None is unpenalized; otherwise an L2 penalty `ridge` on the mean log loss."""
    C = np.inf if ridge is None else 1.0 / (len(y) * ridge)
    clf = LogisticRegression(C=C, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X, y)
    return clf.coef_.ravel(), clf.intercept_[0]


def sigmoid(t):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-t))


def grads(X, y, th, b):
    """Per-example gradients of the log loss."""
    return (sigmoid(X @ th + b) - y)[:, None] * X


def fisher(X, th, b, ridge=1e-6):
    """Diagonal empirical Fisher."""
    p = sigmoid(X @ th + b)
    return ((p * (1 - p))[:, None] * X ** 2).mean(axis=0) + ridge


def log_loss(X, y, th, b):
    p = np.clip(sigmoid(X @ th + b), 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
