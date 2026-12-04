"""Post hoc: share of resampled decision matrices in which each alternative is Pareto dominated (seven criteria).

Dominance: another alternative is at least as good on every criterion and strictly better on at least one,
with the benefit directions of the protocol. Resampling as in the protocol: splits and seeds drawn with
replacement. Random numbers: numpy SeedSequence(73402), an arbitrary number.
Output: results_posthoc/dominance.json
"""
import json

import numpy as np

import analysis as A


def dominated(M, ben):
    X = np.where(ben, M, -M)                   # higher is better on every column
    n = len(X)
    out = np.zeros(n, bool)
    for a in range(n):
        for b in range(n):
            if a != b and np.all(X[b] >= X[a]) and np.any(X[b] > X[a]):
                out[a] = True
                break
    return out


def main(B=2000):
    df = A.load('runs')
    R, fixed = A.cube(df)
    S, I = R['auc'].shape[1:]
    rng = np.random.default_rng(np.random.SeedSequence(73402))
    M0 = A.matrix(R, fixed, np.arange(S), np.arange(I))
    res = {'mean_matrix': dict(zip(A.ALL, dominated(M0, A.BENEFIT).tolist())), 'draws': B}
    cnt = np.zeros(len(A.ALL))
    for _ in range(B):
        si, ii = rng.integers(0, S, S), rng.integers(0, I, I)
        cnt += dominated(A.matrix(R, fixed, si, ii), A.BENEFIT)
    res['share_dominated'] = dict(zip(A.ALL, (cnt / B).round(4).tolist()))
    json.dump(res, open('results_posthoc/dominance.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
