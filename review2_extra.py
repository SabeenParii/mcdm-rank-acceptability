"""Post hoc analyses requested in the second pre-submission review (JORS). Existing runs only.
1. Decomposition of the two sources of uncertainty (2 x 2): matrix fixed or resampled, weights fixed (entropy) or uniform.
2. Sensitivity to dominated alternatives: Q-ZZ removed, and Q-ZZ and Q-A1 removed.
3. Instability computed only from the distinct seeds of a draw.
B = 4,000 draws per cell; random numbers from SeedSequence(20261204)."""
import json

import numpy as np
from scipy.stats import kendalltau

import analysis as A

B = 4000
rng = np.random.default_rng(np.random.SeedSequence(20261204))
df = A.load('runs')
R, fixed = A.cube(df)
S, I = R['auc'].shape[1:]
M0 = A.matrix(R, fixed, np.arange(S), np.arange(I))
out = {}


def matrix_unique(si, ii):
    M = A.matrix(R, fixed, si, ii)
    u = np.unique(ii)
    if len(u) > 1:
        auc = R['auc'][:, si][:, :, u]
        M[:, 6] = auc.std(axis=2, ddof=1).mean(1)
    else:
        M[:, 6] = 0.0
    return M


def run(idx, cols, resample, weights, mat=None):
    ben = A.BENEFIT[cols]
    names = [A.ALL[i] for i in idx]
    nq = sum(n.startswith('Q') for n in names)
    base = M0[np.ix_(idx, cols)]
    w0 = A.entropy_w(base, ben)
    res = {}
    for k, f in A.METHODS.items():
        point = A.ranks(f(base, w0, ben))
        acc1 = np.zeros(len(idx)); mr = np.zeros(len(idx)); p2 = 0
        for _ in range(B):
            if resample:
                si, ii = rng.integers(0, S, S), rng.integers(0, I, I)
                Mb = (mat or A.matrix)(R, fixed, si, ii) if mat is None else mat(si, ii)
                Mb = Mb[np.ix_(idx, cols)]
            else:
                Mb = base
            w = A.entropy_w(Mb, ben) if weights == 'entropy' else rng.dirichlet(np.ones(len(cols)))
            r = A.ranks(f(Mb, w, ben))
            acc1[r.argmin()] += 1; mr += r; p2 += int(min(r[:nq]) < min(r[nq:]))
        acc1 /= B; mr /= B
        win = names[int(point.argmin())]
        res[k] = dict(point_winner=win, point_winner_rank1=float(acc1[names.index(win)]),
                      modal=names[int(acc1.argmax())], modal_share=float(acc1.max()),
                      tau=float(kendalltau(point, mr).statistic), P2=p2 / B,
                      point=dict(zip(names, point.tolist())))
    return res


allc, perf = list(range(7)), A.PERF
full = list(range(len(A.ALL)))
for tag, cols in (('all', allc), ('perf', perf)):
    out[f'decomp_{tag}'] = {
        'retraining only (entropy weights)': run(full, cols, True, 'entropy'),
        'weights only (fixed means, uniform)': run(full, cols, False, 'uniform'),
        'both (protocol SMAA)': run(full, cols, True, 'uniform')}
noZZ = [i for i, n in enumerate(A.ALL) if n != 'Q-ZZ']
noZZA1 = [i for i, n in enumerate(A.ALL) if n not in ('Q-ZZ', 'Q-A1')]
for lab, idx in (('without Q-ZZ', noZZ), ('without Q-ZZ and Q-A1', noZZA1)):
    out[f'dominated_{lab}'] = {tag: run(idx, cols, True, 'uniform') for tag, cols in (('all', allc), ('perf', perf))}
out['unique_seed_instability'] = {tag: run(full, cols, True, 'uniform', mat=matrix_unique) for tag, cols in (('all', allc), ('perf', perf))}
json.dump(out, open('results_review/review2_extra.json', 'w'), indent=1)
for k, v in out.items():
    for kk, vv in v.items():
        print(k, '|', kk, '|', {m: (x['point_winner'], round(x['point_winner_rank1'], 3), x['modal'], round(x['modal_share'], 3),
                                   round(x['tau'], 2), round(x['P2'], 3)) for m, x in vv.items()})
