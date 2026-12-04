"""Post hoc simulation with known true performances (posthoc_simulation_plan.txt). Usage: python posthoc_simulation.py"""
import json
import os
import numpy as np
import analysis as A

rng = np.random.default_rng(np.random.SeedSequence(73401))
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


res = dict(variance_components=sd, A=A.ALL[a_], B=A.ALL[b_], scenarios={})
for scen in ('clear', 'tie', 'near'):
    mu = scenario_means(scen)
    # true instability: expected seed SD, approximated by simulation below through the experiments themselves
    res['scenarios'][scen] = {}
    for K in (10, 20, 40):
        truth = {k: np.zeros(nA) for k in A.METHODS}
        for _ in range(4000):
            C = simulate(mu, K)
            M = matrix(C, np.arange(K), np.arange(I))
            w = rng.dirichlet(np.ones(4))
            for k, f in A.METHODS.items():
                truth[k][winner(M, w, f)] += 1
        truth = {k: v / 4000 for k, v in truth.items()}
        nexp = 200 if K == 10 else 50
        est = {k: [] for k in A.METHODS}; vl_est = {k: [] for k in A.METHODS}; vl_true = {k: [] for k in A.METHODS}
        for x in range(nexp):
            C = simulate(mu, K)
            Mfull = matrix(C, np.arange(K), np.arange(I))
            w0 = A.entropy_w(Mfull, BEN)
            win = {k: winner(Mfull, w0, f) for k, f in A.METHODS.items()}
            cnt = {k: 0 for k in A.METHODS}; loss = {k: [] for k in A.METHODS}
            for _ in range(1000):
                Mb = matrix(C, rng.integers(0, K, K), rng.integers(0, I, I))
                w = rng.dirichlet(np.ones(4))
                V = mavt(Mb) @ w
                for k, f in A.METHODS.items():
                    cnt[k] += winner(Mb, w, f) == a_
                    loss[k].append(V.max() - V[win[k]])
            # true value loss with the true means; true instability taken as the expected seed SD
            Mtrue = np.column_stack([mu, np.full(nA, sd['auc']['seed'])])
            W = rng.dirichlet(np.ones(4), 2000)
            Vt = mavt(Mtrue) @ W.T
            for k in A.METHODS:
                est[k].append(cnt[k] / 1000); vl_est[k].append(float(np.mean(loss[k])))
                vl_true[k].append(float(np.mean(Vt.max(0) - Vt[win[k]])))
        res['scenarios'][scen][K] = {k: dict(theta_A=float(truth[k][a_]), theta_B=float(truth[k][b_]),
                                             est_mean=float(np.mean(est[k])), est_p5=float(np.percentile(est[k], 5)),
                                             est_p95=float(np.percentile(est[k], 95)),
                                             bias=float(np.mean(est[k]) - truth[k][a_]),
                                             value_loss_est=float(np.mean(vl_est[k])), value_loss_true=float(np.mean(vl_true[k])),
                                             experiments=nexp) for k in A.METHODS}
        print(scen, K, json.dumps(res['scenarios'][scen][K]), flush=True)
os.makedirs('results_posthoc', exist_ok=True)
json.dump(res, open('results_posthoc/simulation.json', 'w'), indent=1)

# reference-level sensitivity of the main-study value loss
import importlib
REF2 = {'auc': (0.95, 1.00), 'bacc': (0.90, 1.00), 'brier': (0.15, 0.0), 'params': (60, 0), 'twoq': (30, 0),
        'robust_drop': (0.03, 0.0), 'instab': (0.03, 0.0)}
def mavt_main(M, cols, ref):
    return np.column_stack([np.clip((M[:, k] - ref[A.CRIT[c]][0]) / (ref[A.CRIT[c]][1] - ref[A.CRIT[c]][0]), 0, 1)
                            for k, c in enumerate(cols)])
Mm = A.matrix(R, fx, np.arange(S0), np.arange(I))
out = {}
for tag, cols in (('perf', A.PERF), ('all', list(range(7)))):
    ben = A.BENEFIT[cols]; w0 = A.entropy_w(Mm[:, cols], ben)
    win = {k: int(A.ranks(f(Mm[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    loss = {k: [] for k in A.METHODS}
    for _ in range(10000):
        Mb = A.matrix(R, fx, rng.integers(0, S0, S0), rng.integers(0, I, I))[:, cols]
        w = rng.dirichlet(np.ones(len(cols)))
        V = mavt_main(Mb, cols, REF2) @ w
        for k in A.METHODS:
            loss[k].append(V.max() - V[win[k]])
    out[tag] = {k: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)), share_above_001=float(np.mean(np.array(v) > 0.01)))
                for k, v in loss.items()}
json.dump(out, open('results_posthoc/value_loss_reference.json', 'w'), indent=1)
print(json.dumps(out))
