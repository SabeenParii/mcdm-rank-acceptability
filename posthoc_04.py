"""Post hoc analyses requested in the fourth pre-submission review (JORS). Not part of the protocol or its amendments.
1. Single-retraining acceptability: each draw takes one split and, for every alternative, one initialisation seed of that
   split, so that the decision matrix is that of a single retraining (alternatives paired within the split). Instability
   cannot be computed from one run and is held at its protocol value (a property of the recipe). Uniform Dirichlet
   weights and, separately, the entropy weights fixed at their point values.
2. Variance shares with the ANOVA (random-effects) estimator of the crossed design of 200 bootstrap matrices x 200
   weight vectors, for the rank of the point winner and the P_QC indicator, all three methods and both criteria sets,
   with 95% intervals from a crossed bootstrap of rows and columns (1,000 replicates) and three replicate designs.
3. Corrected resampled t-test with the two test-to-training ratios 171/398 and 171/318.
4. Re-analysis of Saikia et al. (2023): score perturbations correlated across networks (common correlation rho),
   because all networks were tested on the same images.
Random numbers from SeedSequence(20261206)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
import analysis as A
import reanalysis as RA

rng = np.random.default_rng(np.random.SeedSequence(20261206))
ALL, QN, nQ, BEN = A.ALL, A.QN, len(A.QN), A.BENEFIT
allc, perf = list(range(7)), A.PERF
out = {}
df = A.load('runs'); R, fx = A.cube(df)
S, I = R['auc'].shape[1:]
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))

# 1. Single retraining
def single(si, seeds):
    a = np.arange(len(ALL))
    v = {m: R[m][a, si, seeds] for m in ('auc', 'bacc', 'brier', 'robust_drop')}
    return np.column_stack([v['auc'], v['bacc'], v['brier'], fx['params'], fx['twoq'], v['robust_drop'], M0[:, 6]])

B1 = 10000
out['single_run'] = {}
for tag, cols in (('all', allc), ('perf', perf)):
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    point = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    res = {}
    for wlab in ('uniform', 'entropy_fixed'):
        acc1 = {k: np.zeros(len(ALL)) for k in A.METHODS}; p2 = {k: 0 for k in A.METHODS}
        for _ in range(B1):
            Mb = single(rng.integers(0, S), rng.integers(0, I, len(ALL)))[:, cols]
            w = rng.dirichlet(np.ones(len(cols))) if wlab == 'uniform' else w0
            for k, f in A.METHODS.items():
                r = A.ranks(f(Mb, w, ben)); acc1[k][r.argmin()] += 1; p2[k] += int(min(r[:nQ]) < min(r[nQ:]))
        res[wlab] = {k: dict(rank1=dict(zip(ALL, (acc1[k] / B1).round(4))), P_QC=p2[k] / B1,
                             point_winner=ALL[point[k]], point_winner_rank1=acc1[k][point[k]] / B1) for k in A.METHODS}
    out['single_run'][tag] = res

# 2. Variance shares, ANOVA estimator
NM, NW = 200, 200


def design(cols, k):
    ben = BEN[cols]; f = A.METHODS[k]
    w0 = A.entropy_w(M0[:, cols], ben); win = int(A.ranks(f(M0[:, cols], w0, ben)).argmin())
    mats = [A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I))[:, cols] for _ in range(NM)]
    ws = [rng.dirichlet(np.ones(len(cols))) for _ in range(NW)]
    Y = np.zeros((NM, NW)); Z = np.zeros((NM, NW))
    for i, M in enumerate(mats):
        for j, w in enumerate(ws):
            r = A.ranks(f(M, w, ben)); Y[i, j] = r[win]; Z[i, j] = min(r[:nQ]) < min(r[nQ:])
    return Y, Z


def anova(V):
    a, b = V.shape; g = V.mean()
    rm, cm = V.mean(1), V.mean(0)
    msr = b * ((rm - g) ** 2).sum() / (a - 1); msc = a * ((cm - g) ** 2).sum() / (b - 1)
    res = V - rm[:, None] - cm[None, :] + g
    mse = (res ** 2).sum() / ((a - 1) * (b - 1))
    vr, vc = max((msr - mse) / b, 0), max((msc - mse) / a, 0)
    tot = vr + vc + mse
    return np.array([vr, vc, mse]) / tot if tot > 0 else np.full(3, np.nan)


def boot_ci(V, nb=1000):
    a, b = V.shape; d = []
    for _ in range(nb):
        d.append(anova(V[np.ix_(rng.integers(0, a, a), rng.integers(0, b, b))]))
    return np.nanpercentile(np.array(d), [2.5, 97.5], axis=0)


rows = []
for tag, cols in (('all', allc), ('perf', perf)):
    for k in A.METHODS:
        reps = [design(cols, k) for _ in range(3 if (tag, k) == ('all', 'TOPSIS') else 1)]
        for lab, idx in (('rank_of_point_winner', 0), ('P_QC_indicator', 1)):
            V = reps[0][idx]
            est = anova(V); lo, hi = boot_ci(V)
            row = dict(criteria=tag, method=k, outcome=lab, mean=float(V.mean()),
                       retraining=est[0], retraining_lo=lo[0], retraining_hi=hi[0],
                       weights=est[1], weights_lo=lo[1], weights_hi=hi[1],
                       interaction=est[2], interaction_lo=lo[2], interaction_hi=hi[2])
            if len(reps) > 1:
                rr = np.array([anova(x[idx]) for x in reps])
                row.update(replicates_retraining=rr[:, 0].round(3).tolist(), replicates_weights=rr[:, 1].round(3).tolist(),
                           replicates_interaction=rr[:, 2].round(3).tolist())
            rows.append(row)
VS = pd.DataFrame(rows); VS.to_csv('results_posthoc/variance_shares_anova.csv', index=False)

# 3. Corrected resampled t-test with both ratios
Aauc = {m: R['auc'][i] for i, m in enumerate(ALL)}
bq = max(QN, key=lambda m: Aauc[m].mean()); bc = max(A.CN, key=lambda m: Aauc[m].mean())
con = [('Q-R3', 'C-MLP'), ('Q-R3', 'C-TR'), ('Q-R3', 'Q-R3n'), (bq, bc)]
ct = []
for ratio_lab, ratio in (('171/398', 171 / 398), ('171/318', 171 / 318)):
    ps = []
    for a, b in con:
        d = (Aauc[a] - Aauc[b]).mean(1); J = len(d)
        se = np.sqrt((1 / J + ratio) * d.var(ddof=1)); t = d.mean() / se
        q90 = stats.t.ppf(0.95, J - 1)
        ps.append(2 * stats.t.sf(abs(t), J - 1))
        ct.append(dict(ratio=ratio_lab, contrast=f'{a} - {b}', diff=d.mean(), se=se, p=ps[-1],
                       ci90_lo=d.mean() - q90 * se, ci90_hi=d.mean() + q90 * se))
    adj = A_h = None
CT = pd.DataFrame(ct)
for rl in CT.ratio.unique():
    m = CT.ratio == rl; p = CT.loc[m, 'p'].values; o = np.argsort(p); adj = np.empty_like(p); run_ = 0
    for r_, i in enumerate(o):
        run_ = max(run_, min(1, (len(p) - r_) * p[i])); adj[i] = run_
    CT.loc[m, 'p_holm'] = adj
for mg in (0.01, 0.005):
    CT[f'equiv_{mg}'] = (CT.ci90_lo > -mg) & (CT.ci90_hi < mg)
CT.to_csv('results_posthoc/contrasts_corrected_two_ratios.csv', index=False)

# 4. Saikia et al.: correlated perturbations
d = pd.read_csv('published/saikia2023_table4.csv'); names = d.model.tolist()
M = d[RA.C].values.astype(float); SD = d[['sd_' + c for c in RA.C]].values.astype(float)
top = names.index('ResUNet'); n = len(names)
cor = {}
for rho in (0.0, 0.5, 0.8, 0.95):
    L = np.linalg.cholesky(np.full((n, n), rho) + (1 - rho) * np.eye(n))
    acc = np.zeros(n)
    for _ in range(B1):
        z = L @ rng.normal(0, 1, (n, len(RA.C)))           # correlated across networks, criterion by criterion
        noise = z * SD / np.sqrt(20); noise[:, :7] *= 100
        Mb = M + noise
        Mb[:, :7] = np.clip(Mb[:, :7], 1e-9, 100); Mb[:, 7] = np.clip(Mb[:, 7], 1e-9, None)
        acc[A.ranks(A.topsis(Mb, RA.entropy_std(Mb), RA.BEN)).argmin()] += 1
    cor[f'rho={rho}'] = dict(published_rank1_stays_rank1=acc[top] / B1, modal=names[int(acc.argmax())])
out['saikia_correlated'] = cor
out['mc_error_4000'] = float(np.sqrt(0.25 / 4000))
json.dump(out, open('results_posthoc/posthoc_04.json', 'w'), indent=1, default=float)
pd.set_option('display.width', 250)
print(json.dumps(out['single_run'], indent=0)[:4000])
print(VS.round(3).to_string(index=False))
print(CT.round(4).to_string(index=False))
print(cor)
