"""Post hoc: largest AUC shortfall of the point winner with entropy weights recomputed in every draw
(complements Supplementary Table S3, which uses fixed entropy and uniform weights). Usage: python posthoc_10_shortfall.py"""
import json, numpy as np, analysis as A
rng = np.random.default_rng(np.random.SeedSequence(20261207))
df = A.load('runs'); R, fx = A.cube(df); nA, S0, I = R['auc'].shape
cols = A.PERF; ben = A.BENEFIT[cols]
M = A.matrix(R, fx, np.arange(S0), np.arange(I))[:, cols]; w0 = A.entropy_w(M, ben)
win = {k: int(A.ranks(f(M, w0, ben)).argmin()) for k, f in A.METHODS.items()}
first = {k: 0 for k in A.METHODS}; near = {k: 0 for k in A.METHODS}; short = {k: [] for k in A.METHODS}
N = 4000
for _ in range(N):
    Mb = A.matrix(R, fx, rng.integers(0, S0, S0), rng.integers(0, I, I))[:, cols]; w = A.entropy_w(Mb, ben)
    for k, f in A.METHODS.items():
        top = int(A.ranks(f(Mb, w, ben)).argmin()); d = Mb[top, 0] - Mb[win[k], 0]
        first[k] += top == win[k]
        if top != win[k]:
            short[k].append(d)
        near[k] += (top == win[k]) or d <= 0.005
out = {k: dict(point_winner=A.ALL[win[k]], first=first[k] / N, near_first=near[k] / N,
               largest_shortfall=float(max(short[k])) if short[k] else None) for k in A.METHODS}
json.dump(out, open('results_posthoc/shortfall_recomputed.json', 'w'), indent=1); print(json.dumps(out))
