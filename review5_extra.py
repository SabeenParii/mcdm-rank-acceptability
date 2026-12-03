"""Post hoc analyses requested in the fifth pre-submission review (JORS). Not part of the protocol or its amendments.
1. Near-first acceptability: the share of draws in which the point winner ranks first or, if not, its resampled mean
   test AUC lies within 0.005 (the post hoc equivalence margin) of that of the first-ranked alternative.
   Ten protocol splits, crossed bootstrap, entropy weights fixed and uniform weights, both criteria sets.
2. Dependence on the number of splits: from the 20 splits (seeds 0-19), 100 random subsets of 5, 10 and 15 splits;
   in each subset 1,000 crossed-bootstrap draws with uniform weights and the performance criteria. Mean, standard
   deviation and 5th-95th percentiles over subsets of P_QC and of the rank-1 acceptability of C-MLP, against the values
   of all 20 splits (10,000 draws).
3. Replicate variance-share designs: 20 replicates of the 200 x 200 design for TOPSIS with seven criteria.
4. Training time as a cost criterion that applies to every family: mean training time in seconds over the drawn runs
   (same CPU for all runs; circuits simulated as state vectors), with the five performance criteria, uniform weights,
   and a sweep of its weight.
Random numbers from SeedSequence(20261207)."""
import json
import numpy as np
import pandas as pd
import analysis as A
from review4_extra_lib import anova, boot_ci

rng = np.random.default_rng(np.random.SeedSequence(20261207))
ALL, nQ, BEN, PERF = A.ALL, len(A.QN), A.BENEFIT, A.PERF
allc = list(range(7))
out = {}
df = A.load('runs'); R, fx = A.cube(df)
S, I = R['auc'].shape[1:]
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))
iauc = 0

# 1. Near-first acceptability
B = 10000
out['near_first'] = {}
for tag, cols in (('all', allc), ('perf', PERF)):
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    res = {}
    for wlab in ('entropy_fixed', 'uniform'):
        first = {k: 0 for k in A.METHODS}; near = {k: 0 for k in A.METHODS}; gap = {k: [] for k in A.METHODS}
        for _ in range(B):
            Mf = A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I)); Mb = Mf[:, cols]
            w = w0 if wlab == 'entropy_fixed' else rng.dirichlet(np.ones(len(cols)))
            for k, f in A.METHODS.items():
                top = int(A.ranks(f(Mb, w, ben)).argmin())
                d = Mf[top, iauc] - Mf[win[k], iauc]
                first[k] += top == win[k]; near[k] += (top == win[k]) or d <= 0.005
                if top != win[k]: gap[k].append(d)
        res[wlab] = {k: dict(point_winner=ALL[win[k]], first=first[k] / B, near_first=near[k] / B,
                             auc_gap_when_not_first_median=float(np.median(gap[k])) if gap[k] else None,
                             auc_gap_when_not_first_max=float(np.max(gap[k])) if gap[k] else None) for k in A.METHODS}
    out['near_first'][tag] = res
print(json.dumps(out['near_first'], indent=0), flush=True)

# 2. Number of splits
df20 = pd.concat([A.load('runs'), A.load('runs_more')], ignore_index=True); R20, _ = A.cube(df20)
assert R20['auc'].shape[1] == 20
imlp = ALL.index('C-MLP'); ben = BEN[PERF]
rows = []
for k_ in (5, 10, 15):
    for rep in range(100):
        sub = np.sort(rng.choice(20, k_, replace=False))
        Rs = {m: R20[m][:, sub] for m in R20}
        p = {k: 0 for k in A.METHODS}; a = {k: 0 for k in A.METHODS}
        for _ in range(1000):
            Mb = A.matrix(Rs, fx, rng.integers(0, k_, k_), rng.integers(0, I, I))[:, PERF]
            w = rng.dirichlet(np.ones(len(PERF)))
            for k, f in A.METHODS.items():
                r = A.ranks(f(Mb, w, ben)); p[k] += min(r[:nQ]) < min(r[nQ:]); a[k] += r[imlp] == 1
        for k in A.METHODS:
            rows.append(dict(n_splits=k_, rep=rep, method=k, P_QC=p[k] / 1000, rank1_CMLP=a[k] / 1000))
    print('splits', k_, flush=True)
SP = pd.DataFrame(rows); SP.to_csv('results_review/splits_subsampling.csv', index=False)
summ = SP.groupby(['n_splits', 'method']).agg(P_QC_mean=('P_QC', 'mean'), P_QC_sd=('P_QC', 'std'),
                                              P_QC_p5=('P_QC', lambda x: x.quantile(0.05)), P_QC_p95=('P_QC', lambda x: x.quantile(0.95)),
                                              CMLP_mean=('rank1_CMLP', 'mean'), CMLP_sd=('rank1_CMLP', 'std'))
summ.to_csv('results_review/splits_subsampling_summary.csv')
out['mc_sd_1000_at_0.35'] = float(np.sqrt(0.35 * 0.65 / 1000))
print(summ.round(3).to_string(), flush=True)

# 3. Replicate variance-share designs, TOPSIS, seven criteria
w0 = A.entropy_w(M0, BEN); win = int(A.ranks(A.topsis(M0, w0, BEN)).argmin())
reps = []
for rep in range(20):
    mats = [A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I)) for _ in range(200)]
    ws = [rng.dirichlet(np.ones(7)) for _ in range(200)]
    Y = np.array([[A.ranks(A.topsis(M, w, BEN))[win] for w in ws] for M in mats])
    reps.append(anova(Y))
reps = np.array(reps)
out['replicates_topsis_all'] = dict(retraining=reps[:, 0].round(3).tolist(), weights=reps[:, 1].round(3).tolist(),
                                    interaction=reps[:, 2].round(3).tolist(),
                                    weights_min=float(reps[:, 1].min()), weights_max=float(reps[:, 1].max()),
                                    weights_sd=float(reps[:, 1].std(ddof=1)), retraining_min=float(reps[:, 0].min()),
                                    retraining_max=float(reps[:, 0].max()), retraining_sd=float(reps[:, 0].std(ddof=1)),
                                    weights_outside_first_interval=int(((reps[:, 1] < 0.44) | (reps[:, 1] > 0.71)).sum()))
print(out['replicates_topsis_all'], flush=True)

# 4. Training time as cost criterion
T = np.stack([df[df.model == a].pivot(index='split', columns='seed', values='seconds').values for a in ALL])
ben6 = np.append(BEN[PERF], False)


def mat6(si, ii):
    return np.column_stack([A.matrix(R, fx, si, ii)[:, PERF], T[:, si][:, :, ii].mean((1, 2))])


out['training_time_seconds'] = dict(zip(ALL, T.mean((1, 2)).round(3)))
sweep = []
for c in (None, 0.0, 0.05, 0.1, 0.2, 0.3):
    p = {k: 0 for k in A.METHODS}; acc = {k: np.zeros(len(ALL)) for k in A.METHODS}; n = 2000 if c is not None else 10000
    for _ in range(n):
        Mb = mat6(rng.integers(0, S, S), rng.integers(0, I, I))
        if c is None:
            w = rng.dirichlet(np.ones(6))
        else:
            w = np.append((1 - c) * rng.dirichlet(np.ones(5)), c)
        for k, f in A.METHODS.items():
            r = A.ranks(f(Mb, w, ben6)); p[k] += min(r[:nQ]) < min(r[nQ:]); acc[k][r.argmin()] += 1
    for k in A.METHODS:
        sweep.append(dict(cost_weight='uniform' if c is None else c, method=k, P_QC=p[k] / n,
                          top=ALL[int(acc[k].argmax())], top_rank1=acc[k].max() / n))
TS = pd.DataFrame(sweep); TS.to_csv('results_review/training_time_cost.csv', index=False)
print(TS.to_string(index=False), flush=True)
json.dump(out, open('results_review/review5_extra.json', 'w'), indent=1, default=float)
print('done')
