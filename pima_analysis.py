"""Post hoc second application (plan: posthoc_pima_plan.txt): analyses (a) to (d)."""
import json
import numpy as np, pandas as pd
import analysis as A
import reanalysis as RA

R0 = pd.read_csv('results_pima/pima_runs.csv')
ALT = ['LR', 'NB', 'KNN', 'DT', 'RF', 'GB', 'SVM', 'MLP']
CR = ['auc', 'bacc', 'brier', 'train_s', 'pred_ms_per_1000']; BEN = np.array([True, True, False, False, False])
SETS = (('perf', [0, 1, 2]), ('all', [0, 1, 2, 3, 4]))
C = np.stack([np.stack([R0[R0.model == m].pivot(index='split', columns='seed', values=c).values for m in ALT]) for c in CR])  # crit x alt x split x seed
S, I = C.shape[2:]
mat = lambda si, ii: C[:, :, si][:, :, :, ii].mean((2, 3)).T
M0 = mat(np.arange(S), np.arange(I))
rng = np.random.default_rng(np.random.SeedSequence(20261204))
B = 4000
out = dict(decision_matrix={a: dict(zip(CR, M0[i].round(6).tolist())) for i, a in enumerate(ALT)},
           sd_over_runs={a: dict(zip(CR, C[:, i].reshape(len(CR), -1).std(1, ddof=1).round(6).tolist())) for i, a in enumerate(ALT)})
for tag, cols in SETS:
    ben = BEN[cols]; w0 = RA.entropy_std(M0[:, cols])
    res = dict(entropy_weights=dict(zip([CR[c] for c in cols], w0.round(4).tolist())))
    for k, f in A.METHODS.items():
        win = int(A.ranks(f(M0[:, cols], w0, ben)).argmin())
        a = np.zeros(len(ALT)); b = np.zeros(len(ALT)); c = np.zeros(len(ALT)); d = np.zeros(len(ALT))
        for _ in range(B):
            Mb = mat(rng.integers(0, S, S), rng.integers(0, I, I))[:, cols]
            a[A.ranks(f(Mb, RA.entropy_std(Mb), ben)).argmin()] += 1
            b[A.ranks(f(Mb, rng.dirichlet(np.ones(len(cols))), ben)).argmin()] += 1
            c[A.ranks(f(M0[:, cols], rng.dirichlet(np.ones(len(cols))), ben)).argmin()] += 1
            M1 = np.stack([C[:, i, rng.integers(0, S), rng.integers(0, I)] for i in range(len(ALT))])[:, cols]
            d[A.ranks(f(M1, w0, ben)).argmin()] += 1
        res[k] = dict(point_winner=ALT[win], point_ranks=dict(zip(ALT, A.ranks(f(M0[:, cols], w0, ben)).tolist())),
                      a_retraining_entropy=dict(zip(ALT, (a / B).round(4).tolist())), b_retraining_uniform=dict(zip(ALT, (b / B).round(4).tolist())),
                      c_weights_only=dict(zip(ALT, (c / B).round(4).tolist())), d_single_retraining=dict(zip(ALT, (d / B).round(4).tolist())))
        print(tag, k, ALT[win], 'a', round(a[win] / B, 3), 'b', ALT[int(b.argmax())], round(b.max() / B, 3), 'b_win', round(b[win] / B, 3),
              'c', ALT[int(c.argmax())], round(c.max() / B, 3), 'd', round(d[win] / B, 3), flush=True)
    out[tag] = res
json.dump(out, open('results_pima/pima_analysis.json', 'w'), indent=1)
