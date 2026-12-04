"""Post hoc analyses of 5 December 2026 (not part of the protocol or its amendments; plan written after all
earlier results were known). Random numbers from SeedSequence(20261206).
1. Second-level bootstrap of the acceptability indices: 200 outer resamples of the ten splits and three seeds;
   in each, 1,000 inner draws as in the protocol. Reports the 5th and 95th percentiles of the point-winner
   selection confidence (entropy weights recomputed) and of P_QC (uniform weights).
2. Value loss of deploying the point winner, in MAVT units with the weights of each draw: max_a V(a) - V(winner),
   10,000 draws, uniform weights, matrix resampled. Mean, 95th percentile, share above 0.01.
3. Near-first in the aggregated value: share of draws in which the MAVT value of the point winner is within
   delta = 0.005 or 0.01 of the best.
4. Clinical criterion: sensitivity at a specificity of 0.95 replaces balanced accuracy in the performance set.
"""
import json
import numpy as np
import analysis as A

rng = np.random.default_rng(np.random.SeedSequence(20261206))
ALL, nQ, BEN = A.ALL, len(A.QN), A.BENEFIT
df = A.load('runs'); R, fx = A.cube(df)
S, I = R['auc'].shape[1:]
SETS = (('perf', A.PERF), ('all', list(range(7))))
REF = {'auc': (0.90, 1.00), 'bacc': (0.80, 1.00), 'brier': (0.15, 0.0), 'params': (60, 0), 'twoq': (30, 0),
       'robust_drop': (0.03, 0.0), 'instab': (0.03, 0.0), 'sens95': (0.70, 1.00)}
def mavt_vals(M, cols, names):
    return np.column_stack([np.clip((M[:, k] - REF[names[c]][0]) / (REF[names[c]][1] - REF[names[c]][0]), 0, 1)
                            for k, c in enumerate(cols)])
qwin = lambda r: min(r[:nQ]) < min(r[nQ:])
out = {}
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))
# 1. second-level bootstrap
res1 = {}
for tag, cols in SETS:
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    sc = {k: [] for k in A.METHODS}; pq = {k: [] for k in A.METHODS}
    for o in range(200):
        so, io = rng.integers(0, S, S), rng.integers(0, I, I)
        Ro = {m: R[m][:, so][:, :, io] for m in R}
        c1 = {k: 0 for k in A.METHODS}; c2 = {k: 0 for k in A.METHODS}
        for _ in range(1000):
            Mb = A.matrix(Ro, fx, rng.integers(0, S, S), rng.integers(0, I, I))[:, cols]
            we = A.entropy_w(Mb, ben); wu = rng.dirichlet(np.ones(len(cols)))
            for k, f in A.METHODS.items():
                c1[k] += A.ranks(f(Mb, we, ben)).argmin() == win[k]
                c2[k] += qwin(A.ranks(f(Mb, wu, ben)))
        for k in A.METHODS:
            sc[k].append(c1[k] / 1000); pq[k].append(c2[k] / 1000)
        if o % 20 == 0: print(tag, o, flush=True)
    res1[tag] = {k: dict(point_winner=ALL[win[k]], sel_conf_p5=float(np.percentile(sc[k], 5)),
                         sel_conf_p95=float(np.percentile(sc[k], 95)), sel_conf_median=float(np.median(sc[k])),
                         PQC_p5=float(np.percentile(pq[k], 5)), PQC_p95=float(np.percentile(pq[k], 95)))
                 for k in A.METHODS}
    print(tag, json.dumps(res1[tag]), flush=True)
out['second_level_bootstrap'] = res1
# 2-3. value loss and near-first in MAVT units
res2 = {}
for tag, cols in SETS:
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    loss = {k: [] for k in A.METHODS}
    for _ in range(10000):
        Mb = A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I))[:, cols]
        w = rng.dirichlet(np.ones(len(cols)))
        V = mavt_vals(Mb, cols, A.CRIT) @ w
        for k in A.METHODS:
            loss[k].append(V.max() - V[win[k]])
    res2[tag] = {k: dict(point_winner=ALL[win[k]], mean=float(np.mean(v)), p95=float(np.percentile(v, 95)),
                         share_above_001=float(np.mean(np.array(v) > 0.01)),
                         near_first_0005=float(np.mean(np.array(v) <= 0.005)),
                         near_first_001=float(np.mean(np.array(v) <= 0.01)))
                 for k, v in loss.items()}
    print(tag, json.dumps(res2[tag]), flush=True)
out['value_loss_mavt_uniform'] = res2
# 4. clinical criterion
def sens_at_spec(p, y, spec=0.95):
    p, y = np.asarray(p), np.asarray(y)
    thr = np.quantile(p[y == 0], spec)
    return float(np.mean(p[y == 1] > thr))
import glob, os
rows = {}
for f in glob.glob('runs/*.json'):
    d = json.load(open(f)); rows[(d['model'], d['split'], d['seed'])] = sens_at_spec(d['test_prob'], d['test_y'])
sens = np.array([[[rows[(a, s, i)] for i in range(I)] for s in range(S)] for a in ALL])
R2 = dict(R); R2['bacc'] = sens            # sensitivity at 95% specificity in the slot of balanced accuracy
names = list(A.CRIT); names[1] = 'sens95'
cols = A.PERF; ben = BEN[cols]
M0s = A.matrix(R2, fx, np.arange(S), np.arange(I))
w0 = A.entropy_w(M0s[:, cols], ben)
res4 = {'mean_sens95': dict(zip(ALL, M0s[:, 1].round(4).tolist())), 'entropy_weights': w0.round(4).tolist()}
for k, f in A.METHODS.items():
    win = int(A.ranks(f(M0s[:, cols], w0, ben)).argmin()); c1 = c2 = 0
    for _ in range(4000):
        Mb = A.matrix(R2, fx, rng.integers(0, S, S), rng.integers(0, I, I))[:, cols]
        c1 += A.ranks(f(Mb, A.entropy_w(Mb, ben), ben)).argmin() == win
        c2 += qwin(A.ranks(f(Mb, rng.dirichlet(np.ones(len(cols))), ben)))
    res4[k] = dict(point_winner=ALL[win], selection_confidence=c1 / 4000, PQC_uniform=c2 / 4000)
print(json.dumps(res4), flush=True)
out['clinical_criterion'] = res4
json.dump(out, open('results_review/review9_extra.json', 'w'), indent=1, default=float)
