"""Post hoc analyses of 9 December 2026, third set (not part of the protocol or its amendments; written after all results
were known). Existing runs only. Random numbers from SeedSequence(73430); the simulation part draws from the generator of
posthoc_simulation_lib.py, reseeded with SeedSequence(73431).
1. pcs:    weight-conditional probability of correct selection in the simulation with known truth,
           P[argmax f(M_K, w) = argmax f(mu, w)], ten splits, uniform weights, three scenarios.
2. clr:    paired AUC contrast C-LR - C-MLP, corrected resampled t-test (as for Table 5), 95% and 90% intervals.
3. weights: seven criteria, share of resampled matrices in which the point winner stays first when the weights are
           recomputed in each draw with (a) entropy on a ratio transform (x / max x for benefit criteria,
           (min x + d) / (x + d) for cost criteria, d = 1 for counts and 1e-3 otherwise) and (b) CRITIC weights.
4. vikor:  VIKOR compromise-set conditions (acceptable advantage and acceptable stability) for the point rankings.
5. auc_se: Hanley-McNeil standard error of a single AUC near the observed values with 64 malignant and 107 benign cases."""
import json, os, sys
import numpy as np
from scipy import stats
import analysis as A

part = sys.argv[1]
os.makedirs('results_posthoc', exist_ok=True)
rng = np.random.default_rng(np.random.SeedSequence(73430))
df = A.load('runs'); R, fx = A.cube(df)
nA, S, I = R['auc'].shape
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))
out = {}

if part == 'pcs':
    import posthoc_simulation_lib as L
    L.rng = np.random.default_rng(np.random.SeedSequence(73431))
    res = {}
    for scen in ('clear', 'near', 'tie'):
        mu = L.scenario_means(scen)
        Cmu = {c: mu[:, j][:, None, None] * np.ones((1, 1, I)) for j, c in enumerate(L.CR)}
        Mmu = L.matrix(Cmu, np.arange(1), np.arange(I))
        Mmu[:, 3] = 0.0                      # true instability is the seed SD, equal for all alternatives
        Mmu[:, 3] = L.sd['auc']['seed']
        hit = {k: 0 for k in A.METHODS}; tie_mu = {k: 0 for k in A.METHODS}; n = 4000
        for _ in range(n):
            C = L.simulate(mu, 10); M = L.matrix(C, np.arange(10), np.arange(I)); w = L.rng.dirichlet(np.ones(4))
            for k, f in A.METHODS.items():
                hit[k] += L.winner(M, w, f) == L.winner(Mmu, w, f)
        res[scen] = {k: hit[k] / n for k in A.METHODS}
        print(scen, res[scen], flush=True)
    out = res

if part == 'clr':
    a, b = R['auc'][A.ALL.index('C-LR')], R['auc'][A.ALL.index('C-MLP')]
    d = (a - b).mean(1); J = len(d); m = d.mean(); s2 = d.var(ddof=1)
    se = np.sqrt((1 / J + 171 / 398) * s2); t95, t90 = stats.t.ppf(0.975, J - 1), stats.t.ppf(0.95, J - 1)
    out = dict(diff=float(m), ci95=[float(m - t95 * se), float(m + t95 * se)], ci90=[float(m - t90 * se), float(m + t90 * se)],
               p=float(2 * stats.t.sf(abs(m / se), J - 1)),
               equivalent_0005=bool(m - t90 * se > -0.005 and m + t90 * se < 0.005), equivalent_001=bool(m - t90 * se > -0.01 and m + t90 * se < 0.01))
    print(out)

if part == 'weights':
    cols = list(range(7)); ben = A.BENEFIT[cols]
    def ratio_entropy(M):
        X = M.copy().astype(float)
        for j in range(7):
            dlt = 1.0 if j in (3, 4) else 1e-3
            X[:, j] = X[:, j] / X[:, j].max() if ben[j] else (X[:, j].min() + dlt) / (X[:, j] + dlt)
        P = X / X.sum(0); E = -(P * np.log(P)).sum(0) / np.log(len(P)); dd = 1 - E
        return dd / dd.sum()
    def critic(M):
        X = M.copy().astype(float)
        for j in range(7):
            col = X[:, j]; rg = np.ptp(col) or 1.0
            X[:, j] = (col - col.min()) / rg if ben[j] else (col.max() - col) / rg
        sdv = X.std(0, ddof=1); r = np.corrcoef(X.T); r = np.nan_to_num(r)
        c = sdv * (1 - r).sum(0); return c / c.sum()
    res = {}
    for lab, g in (('ratio_entropy', ratio_entropy), ('critic', critic)):
        w0 = g(M0); win = {k: int(A.ranks(f(M0, w0, ben)).argmin()) for k, f in A.METHODS.items()}
        stay = {k: 0 for k in A.METHODS}; B = 4000
        for _ in range(B):
            Mb = A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I)); w = g(Mb)
            for k, f in A.METHODS.items(): stay[k] += A.ranks(f(Mb, w, ben)).argmin() == win[k]
        res[lab] = dict(weights=dict(zip(A.CRIT, np.round(w0, 4).tolist())), cost_weight=float(w0[3] + w0[4]),
                        **{k: dict(point_winner=A.ALL[win[k]], stays_first=stay[k] / B) for k in A.METHODS})
        print(lab, json.dumps(res[lab]), flush=True)
    out = res

if part == 'vikor':
    res = {}
    for tag, cols in (('perf', A.PERF), ('all', list(range(7)))):
        ben = A.BENEFIT[cols]; M = M0[:, cols]; w = A.entropy_w(M, ben)
        fb = np.where(ben, M.max(0), M.min(0)); fw = np.where(ben, M.min(0), M.max(0)); rgn = np.where(np.abs(fb - fw) < 1e-15, 1, fb - fw)
        D = w * (fb - M) / rgn; Sv, Rv = D.sum(1), D.max(1)
        Q = 0.5 * (Sv - Sv.min()) / np.ptp(Sv) + 0.5 * (Rv - Rv.min()) / np.ptp(Rv)
        o = np.argsort(Q); a1, a2 = o[0], o[1]; m = len(Q)
        adv = bool(Q[a2] - Q[a1] >= 1 / (m - 1)); stab = bool(a1 in (np.argmin(Sv), np.argmin(Rv)))
        k = 1
        while k < m and Q[o[k]] - Q[a1] < 1 / (m - 1): k += 1
        res[tag] = dict(winner=A.ALL[a1], acceptable_advantage=adv, acceptable_stability=stab,
                        compromise_set=[A.ALL[i] for i in o[:k]] if not adv else [A.ALL[a1]] if stab else [A.ALL[a1], A.ALL[a2]])
        print(tag, res[tag])
    out = res

if part == 'auc_se':
    n1, n2 = 64, 107; res = {}
    for a in (0.989, 0.990, 0.991):
        q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
        res[str(a)] = float(np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2)))
    out = res; print(res)

json.dump(out, open(f'results_posthoc/posthoc_13_{part}.json', 'w'), indent=1)
