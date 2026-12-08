"""Generator of posthoc_simulation.py (copied up to its main loop; seed changed to 73410 for posthoc_11.py)."""
import json
import os
import numpy as np
import analysis as A

rng = np.random.default_rng(np.random.SeedSequence(73410))
df = A.load('runs'); R, fx = A.cube(df)
nA, S0, I = R['auc'].shape
CR = ['auc', 'bacc', 'brier']
BEN = np.array([True, True, False, False])
REF = {'auc': (0.90, 1.00), 'bacc': (0.80, 1.00), 'brier': (0.15, 0.0), 'instab': (0.03, 0.0)}

# variance components by the method of moments
sd = {}
for c in CR:
    X = R[c]
    mu = X.mean((1, 2), keepdims=True)
    u = (X - mu).mean((0, 2), keepdims=True)
    v = X.mean(2, keepdims=True) - mu - u
    e = X - mu - u - v
    se2 = (e ** 2).sum() / (nA * S0 * (I - 1))
    sv2 = max((v ** 2).sum() / ((nA - 1) * (S0 - 1)) - se2 / I, 0.0)
    su2 = max((u ** 2).sum() / (S0 - 1) - sv2 / nA - se2 / (nA * I), 0.0)
    sd[c] = dict(split=float(np.sqrt(su2)), alt_split=float(np.sqrt(sv2)), seed=float(np.sqrt(se2)))
M0 = np.column_stack([R[c].mean((1, 2)) for c in CR])
order = np.argsort(-M0[:, 0]); a_, b_ = int(order[0]), int(order[1])


def scenario_means(name):
    mu = M0.copy()
    if name == 'clear':
        mu[a_] = mu[b_] + np.array([0.010, 0.010, -0.005])
    elif name == 'tie':
        mu[b_] = mu[a_]
    elif name == 'near':
        mu[a_] = mu[b_] + np.array([0.002, 0.0, 0.0])
    return mu


def simulate(mu, K):
    """Run cube per criterion: alternatives x K splits x I seeds."""
    out = {}
    for j, c in enumerate(CR):
        u = rng.normal(0, sd[c]['split'], (1, K, 1))
        v = rng.normal(0, sd[c]['alt_split'], (nA, K, 1))
        e = rng.normal(0, sd[c]['seed'], (nA, K, I))
        out[c] = mu[:, j][:, None, None] + u + v + e
    return out


def matrix(C, si, ii):
    auc = C['auc'][:, si][:, :, ii]
    instab = auc.std(axis=2, ddof=1).mean(1) if len(set(ii)) > 1 else auc.std(axis=2).mean(1)
    return np.column_stack([C[c][:, si][:, :, ii].mean((1, 2)) for c in CR] + [instab])


def mavt(M):
    names = CR + ['instab']
    return np.column_stack([np.clip((M[:, k] - REF[n][0]) / (REF[n][1] - REF[n][0]), 0, 1) for k, n in enumerate(names)])


def winner(M, w, f):
    return int(A.ranks(f(M, w, BEN)).argmin())


