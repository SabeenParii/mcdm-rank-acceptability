"""Post hoc analyses of 4 December 2026 (not part of the protocol or its amendments).
1. Standard entropy weights in the main case study: retraining only, weights recomputed in every draw and fixed,
   10,000 crossed-bootstrap draws per criteria set and method.
2. Recipe factor with replicate ranges: ten replicate designs as in review6_extra.py, item 5 (three learning rates,
   200 matrices per rate, 200 uniform weight vectors shared by the rates; plug-in shares). In each replicate the
   plug-in shares of the two-factor design at the protocol learning rate (0.05) are also computed, to separate the
   effect of the estimator from that of the third factor.
Random numbers from SeedSequence(20261205)."""
import json
import numpy as np, pandas as pd
import analysis as A
import reanalysis as RA

rng = np.random.default_rng(np.random.SeedSequence(20261205))
ALL, nQ, BEN, PERF = A.ALL, len(A.QN), A.BENEFIT, A.PERF
SETS = (('all', list(range(7))), ('perf', PERF))
df = A.load('runs'); R, fx = A.cube(df)
S, I = R['auc'].shape[1:]
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))
qwin = lambda r: min(r[:nQ]) < min(r[nQ:])
out = {'standard_entropy': {}}
for tag, cols in SETS:
    ben = BEN[cols]; w0 = RA.entropy_std(M0[:, cols]); res = dict(weights=dict(zip([A.CRIT[c] for c in cols], w0.round(4).tolist())))
    for k, f in A.METHODS.items():
        win = int(A.ranks(f(M0[:, cols], w0, ben)).argmin()); rec = fixd = pq = 0
        for _ in range(10000):
            Mb = A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I))[:, cols]
            r1 = A.ranks(f(Mb, RA.entropy_std(Mb), ben)); r2 = A.ranks(f(Mb, w0, ben))
            rec += r1.argmin() == win; fixd += r2.argmin() == win; pq += qwin(r2)
        res[k] = dict(point_winner=ALL[win], first_recomputed=rec / 10000, first_fixed=fixd / 10000, P_QC_fixed=pq / 10000)
    out['standard_entropy'][tag] = res
    print(tag, json.dumps(res), flush=True)

dfl = A.load('runs_lr'); RL = {0.05: (R, fx)}
for lr in (0.01, 0.1):
    RL[lr] = A.cube(dfl[dfl.lr == lr])
LRS = (0.01, 0.05, 0.1); rows = []
for rep in range(10):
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
                if tot == 0:
                    continue
                V1 = V[1]; t1 = V1.var()
                rows.append(dict(rep=rep, criteria=tag, method=k, outcome=lab, recipe=V.mean((1, 2)).var() / tot,
                                 retraining=V.mean(2).var(1).mean() / tot, weights=V.mean((0, 1)).var() / tot,
                                 two_factor_retraining=(V1.mean(1).var() / t1) if t1 > 0 else np.nan,
                                 two_factor_weights=(V1.mean(0).var() / t1) if t1 > 0 else np.nan))
    print('rep', rep, flush=True)
RP = pd.DataFrame(rows); RP.to_csv('results_review/recipe_factor_replicates.csv', index=False)
summ = RP.groupby(['criteria', 'method', 'outcome']).agg(['mean', 'min', 'max']).drop(columns='rep')
summ.to_csv('results_review/recipe_factor_replicates_summary.csv')
json.dump(out, open('results_review/review8_extra.json', 'w'), indent=1, default=float)
print(summ.round(3).to_string())
