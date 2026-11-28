"""Models: gradient-boosting baseline on handcrafted features + a small multi-channel CNN.

Both are used for Job A (``is_aircraft``, 2 classes) and Job B (``size_class``, 3 classes);
only ``n_classes`` differs.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def make_gbm(n_classes: int, max_iter: int = 300, seed: int = 0, learning_rate: float = 0.05):
    """HistGradientBoosting (handles NaN features natively). Early stopping is done by the
    trainer on a *scene-grouped* validation split (sklearn's built-in one is a random split)."""
    return HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=15, min_samples_leaf=10,
        l2_regularization=1.0, early_stopping=False, random_state=seed)


def best_gbm_iteration(model, X_val, y_val, n_classes: int) -> int:
    """Iteration count (1-based) minimising validation log-loss via staged predictions."""
    best, best_i = np.inf, model.n_iter_
    eps = 1e-7
    for i, p in enumerate(model.staged_predict_proba(X_val), start=1):
        p = np.clip(p, eps, 1)
        ll = -np.mean(np.log(p[np.arange(len(y_val)), y_val]))
        if ll < best - 1e-6:
            best, best_i = ll, i
    return max(best_i, 10)


try:
    import torch
    import torch.nn as nn

    class SmallSARNet(nn.Module):
        """4 conv blocks (conv3x3-BN-ReLU-maxpool) -> global average pool -> dropout -> linear.

        Input ``(B, C, H, W)`` from ``features.to_tensor`` plus optional ``aux`` scalars (e.g. pixel
        spacing in m, concatenated after pooling so the head can convert pixel extent to metres,
        which matters for size classes). Width (16, 32, 64, 128) gives ~98k parameters for C=8 (kept small for CPU).
        """

        def __init__(self, in_ch: int, n_classes: int, n_aux: int = 0,
                     widths=(16, 32, 64, 128), dropout: float = 0.3):
            super().__init__()
            layers, c = [], in_ch
            for i, w in enumerate(widths):
                layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
                if i < len(widths) - 1:
                    layers.append(nn.MaxPool2d(2))
                c = w
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.n_aux = n_aux
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c + n_aux, n_classes))

        def forward(self, x, aux=None):
            h = self.pool(self.features(x)).flatten(1)
            if self.n_aux:
                h = torch.cat([h, aux], 1)
            return self.head(h)

    def count_params(model) -> int:
        return int(sum(p.numel() for p in model.parameters()))
except ImportError:  # pragma: no cover
    SmallSARNet = None
