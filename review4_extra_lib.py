"""ANOVA helpers of review4_extra.py (copied unchanged so that they can be imported without rerunning it)."""
import numpy as np
rng = np.random.default_rng(np.random.SeedSequence(20261208))


def anova(V):
    a, b = V.shape; g = V.mean()
    rm, cm = V.mean(1), V.mean(0)
    msr = b * ((rm - g) ** 2).sum() / (a - 1); msc = a * ((cm - g) ** 2).sum() / (b - 1)
    res = V - rm[:, None] - cm[None, :] + g
    mse = (res ** 2).sum() / ((a - 1) * (b - 1))
    vr, vc = max((msr - mse) / b, 0), max((msc - mse) / a, 0)
    tot = vr + vc + mse
    return np.array([vr, vc, mse]) / tot if tot > 0 else np.full(3, np.nan)


def boot_ci(V, nb=1000):
    a, b = V.shape; d = []
    for _ in range(nb):
        d.append(anova(V[np.ix_(rng.integers(0, a, a), rng.integers(0, b, b))]))
    return np.nanpercentile(np.array(d), [2.5, 97.5], axis=0)


