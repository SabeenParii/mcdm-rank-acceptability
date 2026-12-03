"""Post hoc analyses requested in the sixth pre-submission review (JORS). Not part of the protocol or its amendments.
1. Fine cost sweep: total weight c on the two cost criteria from 0 to 0.15 in steps of 0.01 (2,000 draws each).
2. Variance components of test AUC (split, seed, residual = split x seed) for every alternative.
3. Seeds nested within splits: in each draw the splits are resampled and, within every drawn split, three seeds are
   resampled independently; protocol SMAA (uniform weights) and fixed entropy weights, 10,000 draws.
4. Between-split deviations inflated by the Nadeau-Bengio factor sqrt(1 + 171/398) before resampling (crossed design).
5. Training recipe as a third factor: learning rates 0.01, 0.05 and 0.1; 200 resampled matrices per rate crossed with
   200 uniform weight vectors shared by the rates; first-order shares of the recipe, retraining and the weights.
6. Pooled variance shares: 20 replicate 200 x 200 designs for every method, criteria set and outcome.
7. Near-first acceptability for a single retraining (one split, one seed per alternative), fixed entropy and uniform weights.
Random numbers from SeedSequence(20261209)."""
import json
import numpy as np
import pandas as pd
import analysis as A
from review4_extra_lib import anova

rng = np.random.default_rng(np.random.SeedSequence(20261209))
ALL, nQ, BEN, PERF = A.ALL, len(A.QN), A.BENEFIT, A.PERF
allc = list(range(7)); SETS = (('all', allc), ('perf', PERF))
out = {}
df = A.load('runs'); R, fx = A.cube(df)
S, I = R['auc'].shape[1:]
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))
qwin = lambda r: min(r[:nQ]) < min(r[nQ:])

# 1. Fine cost sweep
COST = [3, 4]
rows = []
for c in np.round(np.arange(0, 0.1501, 0.01), 2):
    p = {k: 0 for k in A.METHODS}; top = {k: np.zeros(len(ALL)) for k in A.METHODS}
    for _ in range(2000):
        Mb = A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I))
        w = np.zeros(7); w[PERF] = (1 - c) * rng.dirichlet(np.ones(5)); w[COST] = c * rng.dirichlet(np.ones(2))
        for k, f in A.METHODS.items():
            r = A.ranks(f(Mb, w, BEN)); p[k] += qwin(r); top[k][r.argmin()] += 1
    rows.append(dict(cost_weight=c, **{f'P_QC_{k}': p[k] / 2000 for k in A.METHODS}, **{f'top_{k}': ALL[int(top[k].argmax())] for k in A.METHODS}))
FS = pd.DataFrame(rows); FS.to_csv('results_review/cost_sweep_fine.csv', index=False)
print(FS.round(4).to_string(index=False), flush=True)

# 2. Variance components of test AUC
vc = {}
for i, m in enumerate(ALL):
    Y = R['auc'][i]                     # splits x seeds
    a, b = Y.shape; g = Y.mean(); rm, cm = Y.mean(1), Y.mean(0)
    msr = b * ((rm - g) ** 2).sum() / (a - 1); msc = a * ((cm - g) ** 2).sum() / (b - 1)
    res = Y - rm[:, None] - cm[None, :] + g; mse = (res ** 2).sum() / ((a - 1) * (b - 1))
    vs, vk = max((msr - mse) / b, 0), max((msc - mse) / a, 0)
    tot = vs + vk + mse
    vc[m] = dict(split=vs / tot, seed=vk / tot, split_x_seed=mse / tot, sd_split=np.sqrt(vs), sd_seed=np.sqrt(vk), sd_resid=np.sqrt(mse))
out['auc_variance_components'] = vc
print(pd.DataFrame(vc).T.round(4).to_string(), flush=True)


# 3. Nested seeds
def matrix_nested(Rx, fxx, si, II):
    """II: (len(si), n_seeds) seed indices drawn within each drawn split."""
    sub = {m: np.stack([Rx[m][:, s, II[k]] for k, s in enumerate(si)], 1) for m in Rx}
    auc = sub['auc']
    instab = auc.std(axis=2, ddof=1).mean(1)
    return np.column_stack([sub['auc'].mean((1, 2)), sub['bacc'].mean((1, 2)), sub['brier'].mean((1, 2)),
                            fxx['params'], fxx['twoq'], sub['robust_drop'].mean((1, 2)), instab])


def smaa_run(make, B, tag_cols, wlab):
    cols = tag_cols; ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    first = {k: np.zeros(len(ALL)) for k in A.METHODS}; p = {k: 0 for k in A.METHODS}
    for _ in range(B):
        Mb = make()[:, cols]
        w = w0 if wlab == 'entropy_fixed' else rng.dirichlet(np.ones(len(cols)))
        for k, f in A.METHODS.items():
            r = A.ranks(f(Mb, w, ben)); first[k][r.argmin()] += 1; p[k] += qwin(r)
    return {k: dict(point_winner=ALL[win[k]], point_winner_first=first[k][win[k]] / B, P_QC=p[k] / B,
                    top=ALL[int(first[k].argmax())], top_rank1=first[k].max() / B) for k in A.METHODS}


def nested():
    si = rng.integers(0, S, S); II = rng.integers(0, I, (S, I))
    return matrix_nested(R, fx, si, II)


def crossed():
    return A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I))


FNB = np.sqrt(1 + 171 / 398)
Rnb = {}
for m in R:
    X = R[m]; ms = X.mean(2, keepdims=True); g = X.mean((1, 2), keepdims=True)
    Rnb[m] = X + (FNB - 1) * (ms - g)          # between-split deviations of the split means inflated by FNB


def inflated():
    return A.matrix(Rnb, fx, rng.integers(0, S, S), rng.integers(0, I, I))


out['nested_seeds'] = {}; out['nb_inflated'] = {}
for tag, cols in SETS:
    out['nested_seeds'][tag] = {w: smaa_run(nested, 10000, cols, w) for w in ('uniform', 'entropy_fixed')}
    out['nb_inflated'][tag] = {w: smaa_run(inflated, 10000, cols, w) for w in ('uniform', 'entropy_fixed')}
    print(tag, json.dumps(out['nested_seeds'][tag])[:600], '\n', json.dumps(out['nb_inflated'][tag])[:600], flush=True)
out['nb_factor'] = FNB

# 7. Near-first for a single retraining
out['near_first_single'] = {}
for tag, cols in SETS:
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    res = {}
    for wlab in ('entropy_fixed', 'uniform'):
        first = {k: 0 for k in A.METHODS}; near = {k: 0 for k in A.METHODS}; gmax = {k: -9.0 for k in A.METHODS}
        for _ in range(10000):
            s = rng.integers(0, S); seeds = rng.integers(0, I, len(ALL)); a = np.arange(len(ALL))
            Mf = np.column_stack([R['auc'][a, s, seeds], R['bacc'][a, s, seeds], R['brier'][a, s, seeds], fx['params'], fx['twoq'],
                                  R['robust_drop'][a, s, seeds], M0[:, 6]])
            w = w0 if wlab == 'entropy_fixed' else rng.dirichlet(np.ones(len(cols)))
            for k, f in A.METHODS.items():
                top = int(A.ranks(f(Mf[:, cols], w, ben)).argmin()); d = Mf[top, 0] - Mf[win[k], 0]
                first[k] += top == win[k]; near[k] += (top == win[k]) or d <= 0.005
                if top != win[k]: gmax[k] = max(gmax[k], d)
        res[wlab] = {k: dict(point_winner=ALL[win[k]], first=first[k] / 10000, near_first=near[k] / 10000, max_shortfall=gmax[k]) for k in A.METHODS}
    out['near_first_single'][tag] = res
print(json.dumps(out['near_first_single'])[:1500], flush=True)

# 5. Recipe as a third factor
dfl = A.load('runs_lr')
RL = {0.05: (R, fx)}
for lr in (0.01, 0.1):
    RL[lr] = A.cube(dfl[dfl.lr == lr])
LRS = (0.01, 0.05, 0.1)
rec = []
for tag, cols in SETS:
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    ws = [rng.dirichlet(np.ones(len(cols))) for _ in range(200)]
    mats = {lr: [A.matrix(RL[lr][0], RL[lr][1], rng.integers(0, S, S), rng.integers(0, I, I))[:, cols] for _ in range(200)] for lr in LRS}
    for k, f in A.METHODS.items():
        win = int(A.ranks(f(M0[:, cols], w0, ben)).argmin())
        Y = np.zeros((3, 200, 200)); Z = np.zeros((3, 200, 200))
        for l, lr in enumerate(LRS):
            for i, M in enumerate(mats[lr]):
                for j, w in enumerate(ws):
                    r = A.ranks(f(M, w, ben)); Y[l, i, j] = r[win]; Z[l, i, j] = qwin(r)
        for lab, V in (('rank_of_point_winner', Y), ('P_QC_indicator', Z)):
            tot = V.var()
            recipe = V.mean((1, 2)).var() / tot
            retr = V.mean(2).var(1).mean() / tot          # matrices within a rate
            wts = V.mean((0, 1)).var() / tot
            rec.append(dict(criteria=tag, method=k, outcome=lab, recipe=recipe, retraining=retr, weights=wts,
                            remainder=1 - recipe - retr - wts, mean_by_rate=V.mean((1, 2)).round(4).tolist()))
RC = pd.DataFrame(rec); RC.to_csv('results_review/recipe_factor_shares.csv', index=False)
print(RC.round(3).to_string(index=False), flush=True)

# 6. Pooled variance shares over 20 replicate designs
pool = []
for tag, cols in SETS:
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    for k, f in A.METHODS.items():
        win = int(A.ranks(f(M0[:, cols], w0, ben)).argmin())
        reps = {'rank_of_point_winner': [], 'P_QC_indicator': []}
        for rep in range(20):
            mats = [crossed()[:, cols] for _ in range(200)]; ws = [rng.dirichlet(np.ones(len(cols))) for _ in range(200)]
            Y = np.zeros((200, 200)); Z = np.zeros((200, 200))
            for i, M in enumerate(mats):
                for j, w in enumerate(ws):
                    r = A.ranks(f(M, w, ben)); Y[i, j] = r[win]; Z[i, j] = qwin(r)
            reps['rank_of_point_winner'].append(anova(Y)); reps['P_QC_indicator'].append(anova(Z))
        for lab, v in reps.items():
            v = np.array(v)
            pool.append(dict(criteria=tag, method=k, outcome=lab, retraining=v[:, 0].mean(), retraining_min=v[:, 0].min(), retraining_max=v[:, 0].max(),
                             weights=v[:, 1].mean(), weights_min=v[:, 1].min(), weights_max=v[:, 1].max(),
                             interaction=v[:, 2].mean(), interaction_min=v[:, 2].min(), interaction_max=v[:, 2].max(),
                             n_nan=int(np.isnan(v).any(1).sum())))
        print(tag, k, 'pooled', flush=True)
PL = pd.DataFrame(pool); PL.to_csv('results_review/variance_shares_pooled.csv', index=False)
print(PL.round(3).to_string(index=False), flush=True)
json.dump(out, open('results_review/review6_extra.json', 'w'), indent=1, default=float)
print('done')
