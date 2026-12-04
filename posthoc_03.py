"""Post hoc analyses requested in the third pre-submission review (JORS). Not part of the protocol or its amendments.
1. Rank acceptability with 20 splits (runs/ plus runs_more/, splits 10-19 trained with the same settings).
2. Sweep of the total weight on the cost group (parameters, two-qubit gates): P_QC as a function of that weight.
3. Weight models that do not depend on entropy: rank-order-centroid (ROC) weights of a stakeholder ordering, SMAA with
   that ordering, and a hierarchical model that first splits the weight between the performance and the cost group.
4. Decomposition with the entropy weights held fixed at their point values (retraining only, weights fixed).
5. Variance-based shares of rank uncertainty attributable to retraining and to the weights (first-order, nested MC).
6. MAVT with fixed reference levels (no normalisation relative to the set of alternatives).
7. Finite-shot evaluation of the stored quantum models (1,000 and 10,000 shots).
8. AUC contrast of the best quantum and best classical design, re-selected within each bootstrap draw.
Random numbers from SeedSequence(20261205)."""
import glob, json, os
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score
import analysis as A
import mq

rng = np.random.default_rng(np.random.SeedSequence(20261205))
ALL, QN, nQ, BEN = A.ALL, A.QN, len(A.QN), A.BENEFIT
allc, perf = list(range(7)), A.PERF
out = {}


def load2(folders):
    return pd.concat([A.load(f) for f in folders], ignore_index=True)


def smaa(R, fixed, cols, wdraw, B, methods=A.METHODS, resample=True, M0=None):
    ben = BEN[cols]; S, I = R['auc'].shape[1:]
    acc1 = {k: np.zeros(len(ALL)) for k in methods}; p2 = {k: 0 for k in methods}; mr = {k: np.zeros(len(ALL)) for k in methods}
    for _ in range(B):
        if resample:
            si, ii = rng.integers(0, S, S), rng.integers(0, I, I)
            Mb = A.matrix(R, fixed, si, ii)[:, cols]
        else:
            Mb = M0[:, cols]
        w = wdraw(rng)
        for k, f in methods.items():
            r = A.ranks(f(Mb, w, ben)); acc1[k][r.argmin()] += 1; mr[k] += r
            p2[k] += int(min(r[:nQ]) < min(r[nQ:]))
    return {k: dict(rank1=dict(zip(ALL, (acc1[k] / B).round(4))), P2=p2[k] / B, mean_rank=dict(zip(ALL, (mr[k] / B).round(3)))) for k in methods}


df10 = A.load('runs'); df20 = load2(['runs', 'runs_more'])
R10, fx = A.cube(df10); R20, _ = A.cube(df20)
assert R20['auc'].shape[1] == 20, R20['auc'].shape
M10 = A.matrix(R10, fx, np.arange(10), np.arange(3)); M20 = A.matrix(R20, fx, np.arange(20), np.arange(3))

# 1. 20 splits, protocol SMAA (uniform Dirichlet weights)
out['splits20'] = {}
for tag, cols in (('all', allc), ('perf', perf)):
    w0 = A.entropy_w(M20[:, cols], BEN[cols])
    point = {k: dict(zip(ALL, A.ranks(f(M20[:, cols], w0, BEN[cols])).tolist())) for k, f in A.METHODS.items()}
    out['splits20'][tag] = dict(point=point, entropy_weights=dict(zip([A.CRIT[c] for c in cols], w0.round(4))),
                                smaa=smaa(R20, fx, cols, lambda g, n=len(cols): g.dirichlet(np.ones(n)), 10000))
pd.DataFrame(M20, index=ALL, columns=A.CRIT).to_csv('results_posthoc/decision_matrix_20splits.csv')

# 2. Cost-weight sweep (10 splits, as in the protocol); within each group uniform Dirichlet
COST, PERFG = [3, 4], perf
sweep = []
for c in np.round(np.arange(0, 1.0001, 0.05), 2):
    def wd(g, c=c):
        w = np.zeros(7); w[PERFG] = (1 - c) * g.dirichlet(np.ones(5)); w[COST] = c * g.dirichlet(np.ones(2)); return w
    r = smaa(R10, fx, allc, wd, 2000)
    sweep.append(dict(cost_weight=c, **{f'P2_{k}': v['P2'] for k, v in r.items()},
                      **{f'top_{k}': max(v['rank1'], key=v['rank1'].get) for k, v in r.items()}))
out['cost_sweep'] = sweep
pd.DataFrame(sweep).to_csv('results_posthoc/cost_weight_sweep.csv', index=False)

# 3. Weight models independent of entropy
ORDER = [0, 1, 2, 5, 6, 3, 4]          # AUC >= balanced accuracy >= Brier >= robustness >= instability >= parameters >= gates
roc = np.array([sum(1 / j for j in range(i, 8)) / 7 for i in range(1, 8)])
w_roc = np.empty(7); w_roc[ORDER] = roc


def ordinal(g):
    w = np.sort(g.dirichlet(np.ones(7)))[::-1]; o = np.empty(7); o[ORDER] = w; return o


def hier(g):
    a = g.dirichlet([1, 1]); w = np.zeros(7); w[PERFG] = a[0] * g.dirichlet(np.ones(5)); w[COST] = a[1] * g.dirichlet(np.ones(2)); return w


out['weights_independent'] = dict(
    roc_weights=dict(zip(A.CRIT, w_roc.round(4))),
    roc_point={k: dict(zip(ALL, A.ranks(f(M10, w_roc, BEN)).tolist())) for k, f in A.METHODS.items()},
    roc_retraining=smaa(R10, fx, allc, lambda g: w_roc, 4000),
    ordinal_stakeholder=smaa(R10, fx, allc, ordinal, 4000),
    hierarchical=smaa(R10, fx, allc, hier, 4000))

# 4. Retraining only with entropy weights fixed at their point values
out['retraining_fixed_entropy'] = {}
for tag, cols in (('all', allc), ('perf', perf)):
    w0 = A.entropy_w(M10[:, cols], BEN[cols])
    out['retraining_fixed_entropy'][tag] = smaa(R10, fx, cols, lambda g, w=w0: w, 10000)

# 5. Variance-based first-order shares (rank of the point winner and P_QC indicator), TOPSIS, all criteria
NM, NW = 200, 200
mats = [A.matrix(R10, fx, rng.integers(0, 10, 10), rng.integers(0, 3, 3)) for _ in range(NM)]
ws = [rng.dirichlet(np.ones(7)) for _ in range(NW)]
win = int(A.ranks(A.topsis(M10, A.entropy_w(M10, BEN), BEN)).argmin())
Y = np.zeros((NM, NW)); Z = np.zeros((NM, NW))
for i, M in enumerate(mats):
    for j, w in enumerate(ws):
        r = A.ranks(A.topsis(M, w, BEN)); Y[i, j] = r[win]; Z[i, j] = min(r[:nQ]) < min(r[nQ:])
shares = {}
for lab, V in (('rank_of_point_winner', Y), ('P_QC_indicator', Z)):
    tot = V.var()
    shares[lab] = dict(retraining_first_order=float(V.mean(1).var() / tot) if tot else np.nan,
                       weights_first_order=float(V.mean(0).var() / tot) if tot else np.nan,
                       interaction=float(1 - (V.mean(1).var() + V.mean(0).var()) / tot) if tot else np.nan)
out['variance_shares_topsis_all'] = shares

# 6. MAVT with fixed reference levels (linear value functions, clipped)
REF = {'auc': (0.90, 1.00), 'bacc': (0.80, 1.00), 'brier': (0.15, 0.0), 'params': (60, 0), 'twoq': (30, 0),
       'robust_drop': (0.03, 0.0), 'instab': (0.03, 0.0)}


def mavt(M, w, ben):
    V = np.column_stack([np.clip((M[:, j] - REF[c][0]) / (REF[c][1] - REF[c][0]), 0, 1) for j, c in enumerate(A.CRIT)])
    return V @ w


def mavt_cols(cols):
    def f(M, w, ben):
        V = np.column_stack([np.clip((M[:, k] - REF[A.CRIT[c]][0]) / (REF[A.CRIT[c]][1] - REF[A.CRIT[c]][0]), 0, 1) for k, c in enumerate(cols)])
        return V @ w
    return f


out['mavt'] = dict(reference_levels=REF)
for tag, cols in (('all', allc), ('perf', perf)):
    w0 = A.entropy_w(M10[:, cols], BEN[cols]); f = mavt_cols(cols)
    out['mavt'][tag] = dict(point_entropy=dict(zip(ALL, A.ranks(f(M10[:, cols], w0, None)).tolist())),
                            smaa=smaa(R10, fx, cols, lambda g, n=len(cols): g.dirichlet(np.ones(n)), 4000, methods={'MAVT': f})['MAVT'])
    # rank reversal check: remove Q-ZZ and Q-A1
keep = [i for i, n in enumerate(ALL) if n not in ('Q-ZZ', 'Q-A1')]
w0 = A.entropy_w(M10, BEN)
full_rank = A.ranks(mavt(M10, w0, None)); sub_rank = A.ranks(mavt(M10[keep], w0, None))
out['mavt']['order_kept_without_QZZ_QA1'] = bool((np.argsort(full_rank[keep]) == np.argsort(sub_rank)).all())

# 7. Finite shots: quantum models evaluated with sampled expectation values
orig = mq.zexp
def shot_zexp(n, g):
    def z(psi):
        e = orig(psi); p = np.clip((1 + e) / 2, 0, 1)
        return 2 * g.binomial(n, p) / n - 1
    return z
shots = []
for n in (1000, 10000):
    for m in QN:
        for s in range(10):
            _, _, _, _, Xte, yte = mq.data(s)
            for k in range(3):
                P = [np.array(x) for x in json.load(open(f'runs/{m}_{s}_{k}.json'))['weights']]
                exact = roc_auc_score(yte, mq.forward(m, P, Xte)[0])
                mq.zexp = shot_zexp(n, np.random.default_rng([s, k, n]))
                sh = roc_auc_score(yte, mq.forward(m, P, Xte)[0])
                mq.zexp = orig
                shots.append(dict(shots=n, model=m, split=s, seed=k, auc_exact=exact, auc_shots=sh))
SH = pd.DataFrame(shots); SH.to_csv('results_posthoc/finite_shots.csv', index=False)
g = SH.groupby(['shots', 'model']).agg(auc_exact=('auc_exact', 'mean'), auc_shots=('auc_shots', 'mean')).reset_index()
g['drop'] = g.auc_exact - g.auc_shots
out['finite_shots'] = g.round(5).to_dict('records')
# P_QC with the AUC of the quantum models replaced by their 1,000-shot AUC
R_sh = {kk: v.copy() for kk, v in R10.items()}
for i, m in enumerate(QN):
    sub = SH[(SH.shots == 1000) & (SH.model == m)]
    R_sh['auc'][i] = sub.pivot(index='split', columns='seed', values='auc_shots').values
out['finite_shots_smaa_1000'] = {tag: smaa(R_sh, fx, cols, lambda g, n=len(cols): g.dirichlet(np.ones(n)), 4000)
                                 for tag, cols in (('all', allc), ('perf', perf))}

# 8. Winner's curse: re-select the best quantum and best classical design within each draw
Aauc = R10['auc']; S, I = Aauc.shape[1:]
d = []
for _ in range(10000):
    si, ii = rng.integers(0, S, S), rng.integers(0, I, I)
    mu = Aauc[:, si][:, :, ii].mean((1, 2))
    d.append(mu[:nQ].max() - mu[nQ:].max())
d = np.array(d); est = Aauc[:nQ].mean((1, 2)).max() - Aauc[nQ:].mean((1, 2)).max()
out['best_vs_best_reselected'] = dict(estimate=float(est), ci95=np.percentile(d, [2.5, 97.5]).tolist(),
                                      ci90=np.percentile(d, [5, 95]).tolist(), mean_draws=float(d.mean()))
json.dump(out, open('results_posthoc/posthoc_03.json', 'w'), indent=1, default=float)
print('done')
