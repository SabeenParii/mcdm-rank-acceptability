"""Post hoc analysis (4 December 2026). Not part of the protocol or its amendments.
Correction of the Nadeau-Bengio inflation in review6_extra.py, item 4. Each resampled decision matrix averages the
split means of J = 10 bootstrap splits, so its between-split variance is about s^2/J. The corrected variance of a mean
over J overlapping splits is (1/J + n_test/n_train) s^2 (Nadeau and Bengio, 2003). The deviations of the split means
are therefore inflated by sqrt(1 + J n_test/n_train) = sqrt(1 + 10 x 171/398), about 2.30, not by sqrt(1 + 171/398),
which is the factor for a single split. Crossed design, 10,000 draws per cell, uniform and fixed entropy weights.
Random numbers from SeedSequence(20261204)."""
import json
import numpy as np
import analysis as A

rng = np.random.default_rng(np.random.SeedSequence(20261204))
ALL, nQ, BEN, PERF = A.ALL, len(A.QN), A.BENEFIT, A.PERF
SETS = (('all', list(range(7))), ('perf', PERF))
df = A.load('runs'); R, fx = A.cube(df)
S, I = R['auc'].shape[1:]
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))
qwin = lambda r: min(r[:nQ]) < min(r[nQ:])
J, NTE, NTR = S, 171, 398
FNB = np.sqrt(1 + J * NTE / NTR)
Rnb = {}
for m in R:
    X = R[m]; ms = X.mean(2, keepdims=True); g = X.mean((1, 2), keepdims=True)
    Rnb[m] = X + (FNB - 1) * (ms - g)


def smaa_run(B, cols, wlab):
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    first = {k: np.zeros(len(ALL)) for k in A.METHODS}; p = {k: 0 for k in A.METHODS}
    for _ in range(B):
        Mb = A.matrix(Rnb, fx, rng.integers(0, S, S), rng.integers(0, I, I))[:, cols]
        w = w0 if wlab == 'entropy_fixed' else rng.dirichlet(np.ones(len(cols)))
        for k, f in A.METHODS.items():
            r = A.ranks(f(Mb, w, ben)); first[k][r.argmin()] += 1; p[k] += qwin(r)
    return {k: dict(point_winner=ALL[win[k]], point_winner_first=first[k][win[k]] / B, P_QC=p[k] / B,
                    top=ALL[int(first[k].argmax())], top_rank1=first[k].max() / B) for k in A.METHODS}


out = {'nb_factor': FNB, 'J': J, 'n_test': NTE, 'n_train': NTR, 'nb_inflated': {}}
for tag, cols in SETS:
    out['nb_inflated'][tag] = {w: smaa_run(10000, cols, w) for w in ('uniform', 'entropy_fixed')}
    print(tag, json.dumps(out['nb_inflated'][tag]), flush=True)
json.dump(out, open('results_review/review7_nb.json', 'w'), indent=1, default=float)
print('factor', FNB, 'done')
