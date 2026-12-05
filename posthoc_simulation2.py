"""Post hoc simulation, part 2 (posthoc_simulation2_plan.txt): correlated criteria and coverage of the
second-level intervals. Usage: python posthoc_simulation2.py"""
import json
import os
import numpy as np
import analysis as A

rng = np.random.default_rng(np.random.SeedSequence(73402))
df = A.load('runs'); R, fx = A.cube(df)
nA, S0, I = R['auc'].shape
CR = ['auc', 'bacc', 'brier']
BEN = np.array([True, True, False, False])
REF = {'auc': (0.90, 1.00), 'bacc': (0.80, 1.00), 'brier': (0.15, 0.0), 'instab': (0.03, 0.0)}
K = 10

sd, comp = {}, {'split': [], 'alt_split': [], 'seed': []}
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
    comp['split'].append(u.ravel()); comp['alt_split'].append(v.ravel()); comp['seed'].append(e.ravel())


def nearest_corr(Cm):
    w, V = np.linalg.eigh(Cm)
    if w.min() > 0:
        return Cm
    Cm = V @ np.diag(np.maximum(w, 1e-6)) @ V.T
    d = np.sqrt(np.diag(Cm))
    return Cm / np.outer(d, d)


CORR = {k: nearest_corr(np.corrcoef(np.vstack(v))) for k, v in comp.items()}
CHOL = {k: np.linalg.cholesky(Cm) for k, Cm in CORR.items()}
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


def draw(shape, comp_name, corr):
    """Normal draws with the last axis over criteria, scaled by the component SDs."""
    z = rng.normal(0, 1, shape + (3,))
    if corr:
        z = z @ CHOL[comp_name].T
    return z * np.array([sd[c][comp_name] for c in CR])


def simulate(mu, corr):
    u = draw((1, K, 1), 'split', corr); v = draw((nA, K, 1), 'alt_split', corr); e = draw((nA, K, I), 'seed', corr)
    return {c: mu[:, j][:, None, None] + u[..., j] + v[..., j] + e[..., j] for j, c in enumerate(CR)}


def matrix(C, si, ii):
    auc = C['auc'][:, si][:, :, ii]
    instab = auc.std(axis=2, ddof=1).mean(1) if len(set(ii)) > 1 else auc.std(axis=2).mean(1)
    return np.column_stack([C[c][:, si][:, :, ii].mean((1, 2)) for c in CR] + [instab])


def mavt(M):
    names = CR + ['instab']
    return np.column_stack([np.clip((M[:, k] - REF[n][0]) / (REF[n][1] - REF[n][0]), 0, 1) for k, n in enumerate(names)])


def winner(M, w, f):
    return int(A.ranks(f(M, w, BEN)).argmin())


def truth(mu, corr, n=4000):
    t = {k: np.zeros(nA) for k in A.METHODS}
    for _ in range(n):
        M = matrix(simulate(mu, corr), np.arange(K), np.arange(I)); w = rng.dirichlet(np.ones(4))
        for k, f in A.METHODS.items():
            t[k][winner(M, w, f)] += 1
    return {k: v / n for k, v in t.items()}


def b1(C, si_pool, ii_pool, n):
    """Protocol estimator on the experiment given by split and seed index pools."""
    cnt = {k: 0 for k in A.METHODS}
    for _ in range(n):
        Mb = matrix(C, si_pool[rng.integers(0, K, K)], ii_pool[rng.integers(0, I, I)]); w = rng.dirichlet(np.ones(4))
        for k, f in A.METHODS.items():
            cnt[k] += winner(Mb, w, f) == a_
    return {k: v / n for k, v in cnt.items()}


res = dict(correlations={k: v.round(4).tolist() for k, v in CORR.items()}, variance_components=sd,
           A=A.ALL[a_], B=A.ALL[b_], part_a={}, part_b={})
print('correlations', json.dumps(res['correlations']), flush=True)
truths = {}
for scen in ('clear', 'tie', 'near'):
    mu = scenario_means(scen)
    # (a) correlated model: truth and estimator
    tr = truth(mu, True); truths[(scen, True)] = tr
    est = {k: [] for k in A.METHODS}; vle = {k: [] for k in A.METHODS}; vlt = {k: [] for k in A.METHODS}
    Mtrue = np.column_stack([mu, np.full(nA, sd['auc']['seed'])])
    for x in range(200):
        C = simulate(mu, True)
        Mf = matrix(C, np.arange(K), np.arange(I)); w0 = A.entropy_w(Mf, BEN)
        win = {k: winner(Mf, w0, f) for k, f in A.METHODS.items()}
        cnt = {k: 0 for k in A.METHODS}; loss = {k: [] for k in A.METHODS}
        for _ in range(1000):
            Mb = matrix(C, rng.integers(0, K, K), rng.integers(0, I, I)); w = rng.dirichlet(np.ones(4))
            V = mavt(Mb) @ w
            for k, f in A.METHODS.items():
                cnt[k] += winner(Mb, w, f) == a_
                loss[k].append(V.max() - V[win[k]])
        W = rng.dirichlet(np.ones(4), 2000); Vt = mavt(Mtrue) @ W.T
        for k in A.METHODS:
            est[k].append(cnt[k] / 1000); vle[k].append(float(np.mean(loss[k])))
            vlt[k].append(float(np.mean(Vt.max(0) - Vt[win[k]])))
    res['part_a'][scen] = {k: dict(theta_A=float(tr[k][a_]), theta_B=float(tr[k][b_]), est_mean=float(np.mean(est[k])),
                                   est_p5=float(np.percentile(est[k], 5)), est_p95=float(np.percentile(est[k], 95)),
                                   bias=float(np.mean(est[k]) - tr[k][a_]), value_loss_est=float(np.mean(vle[k])),
                                   value_loss_true=float(np.mean(vlt[k]))) for k in A.METHODS}
    print('a', scen, json.dumps(res['part_a'][scen]), flush=True)
    # (b) coverage under both models
    res['part_b'][scen] = {}
    for corr in (False, True):
        tr = truths.get((scen, corr)) or truth(mu, corr); truths[(scen, corr)] = tr
        lo = {k: [] for k in A.METHODS}; hi = {k: [] for k in A.METHODS}
        for x in range(100):
            C = simulate(mu, corr)
            outer = {k: [] for k in A.METHODS}
            for _ in range(100):
                si = rng.integers(0, K, K); ii = rng.integers(0, I, I)
                r = b1(C, si, ii, 200)
                for k in A.METHODS:
                    outer[k].append(r[k])
            for k in A.METHODS:
                lo[k].append(np.percentile(outer[k], 5)); hi[k].append(np.percentile(outer[k], 95))
        tag = 'correlated' if corr else 'independent'
        res['part_b'][scen][tag] = {k: dict(theta_A=float(tr[k][a_]),
                                            coverage=float(np.mean((np.array(lo[k]) <= tr[k][a_]) & (tr[k][a_] <= np.array(hi[k])))),
                                            mean_width=float(np.mean(np.array(hi[k]) - np.array(lo[k]))),
                                            share_below=float(np.mean(np.array(hi[k]) < tr[k][a_])),
                                            share_above=float(np.mean(np.array(lo[k]) > tr[k][a_]))) for k in A.METHODS}
        print('b', scen, tag, json.dumps(res['part_b'][scen][tag]), flush=True)
        os.makedirs('results_posthoc', exist_ok=True)
        json.dump(res, open('results_posthoc/simulation2.json', 'w'), indent=1)
json.dump(res, open('results_posthoc/simulation2.json', 'w'), indent=1)
print('done')
