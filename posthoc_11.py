"""Post hoc analyses of 9 December 2026 (not part of the protocol or its amendments; written after all results
were known, in response to two pre-submission reviews). Existing runs only. Usage: python posthoc_11.py <part>
part sim:    m-out-of-n bootstrap and split budget in the simulation with known truth (same generator as
             posthoc_simulation.py, seed 73410)
part margin: equivalence of the AUC contrasts at margins 0.0025, 0.005, 0.01 (corrected resampled t, 90% CI)
part mavt:   value loss of the point winners over a grid of MAVT reference levels
part prom:   PROMETHEE II with a V-shape preference function with indifference threshold"""
import json, os, sys
import numpy as np, pandas as pd
import analysis as A
part = sys.argv[1]
os.makedirs('results_posthoc', exist_ok=True)
df = A.load('runs'); R, fx = A.cube(df)
nA, S0, I = R['auc'].shape
out = {}

if part == 'sim':
    import posthoc_simulation_lib as L
    rng = L.rng
    res = {}
    for scen in ('near', 'tie', 'clear'):
        mu = L.scenario_means(scen); res[scen] = {}
        for K in (10, 20, 40, 80):
            truth = {k: 0 for k in A.METHODS}
            for _ in range(4000):
                C = L.simulate(mu, K); M = L.matrix(C, np.arange(K), np.arange(I)); w = rng.dirichlet(np.ones(4))
                for k, f in A.METHODS.items(): truth[k] += L.winner(M, w, f) == L.a_
            truth = {k: v / 4000 for k, v in truth.items()}
            nexp = 100 if K <= 20 else 50
            m = K // 2
            est = {k: [] for k in A.METHODS}; estm = {k: [] for k in A.METHODS}
            for x in range(nexp):
                C = L.simulate(mu, K)
                c1 = {k: 0 for k in A.METHODS}; c2 = {k: 0 for k in A.METHODS}
                for _ in range(1000):
                    w = rng.dirichlet(np.ones(4))
                    Mb = L.matrix(C, rng.integers(0, K, K), rng.integers(0, I, I))
                    Mm = L.matrix(C, rng.integers(0, K, m), rng.integers(0, I, I))
                    for k, f in A.METHODS.items():
                        c1[k] += L.winner(Mb, w, f) == L.a_; c2[k] += L.winner(Mm, w, f) == L.a_
                for k in A.METHODS:
                    est[k].append(c1[k] / 1000); estm[k].append(c2[k] / 1000)
            res[scen][K] = {k: dict(theta=float(truth[k]),
                                    n_mean=float(np.mean(est[k])), n_p5=float(np.percentile(est[k], 5)), n_p95=float(np.percentile(est[k], 95)),
                                    n_rmse=float(np.sqrt(np.mean((np.array(est[k]) - truth[k]) ** 2))),
                                    m_mean=float(np.mean(estm[k])), m_p5=float(np.percentile(estm[k], 5)), m_p95=float(np.percentile(estm[k], 95)),
                                    m_rmse=float(np.sqrt(np.mean((np.array(estm[k]) - truth[k]) ** 2))), m=m, experiments=nexp)
                            for k in A.METHODS}
            print(scen, K, json.dumps(res[scen][K]), flush=True)
    json.dump(res, open('results_posthoc/posthoc_11_sim.json', 'w'), indent=1)

if part == 'margin':
    c = pd.read_csv('results_posthoc/contrasts_corrected.csv')
    rows = []
    for _, r in c.iterrows():
        d = {'contrast': r['contrast'], 'diff': r['diff'], 'ci90_lo': r['ci90_lo'], 'ci90_hi': r['ci90_hi']}
        for mg in (0.0025, 0.005, 0.01):
            d[f'equiv_{mg}'] = bool(r['ci90_lo'] > -mg and r['ci90_hi'] < mg)
        rows.append(d)
    t = pd.DataFrame(rows); t.to_csv('results_posthoc/posthoc_11_margin.csv', index=False)
    # pairs in one test split (30% stratified of WDBC: 212 malignant, 357 benign)
    npos, nneg = round(0.3 * 212), round(0.3 * 357)
    out = dict(n_pos=npos, n_neg=nneg, pairs=npos * nneg, pairs_per_0005=0.005 * npos * nneg,
               counts={str(mg): int(t[f'equiv_{mg}'].sum()) for mg in (0.0025, 0.005, 0.01)}, n_contrasts=len(t))
    print(t.to_string()); print(out)
    json.dump(out, open('results_posthoc/posthoc_11_margin.json', 'w'), indent=1)

if part == 'mavt':
    rng = np.random.default_rng(np.random.SeedSequence(73411))
    base = {'auc': (0.90, 1.00), 'bacc': (0.80, 1.00), 'brier': (0.15, 0.0), 'params': (60, 0), 'twoq': (30, 0),
            'robust_drop': (0.03, 0.0), 'instab': (0.03, 0.0)}
    M0 = A.matrix(R, fx, np.arange(S0), np.arange(I)); cols = A.PERF; ben = A.BENEFIT[cols]
    w0 = A.entropy_w(M0[:, cols], ben)
    win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
    draws = []
    for _ in range(3000):
        draws.append((A.matrix(R, fx, rng.integers(0, S0, S0), rng.integers(0, I, I))[:, cols], rng.dirichlet(np.ones(len(cols)))))
    grid = []
    for la in (0.85, 0.90, 0.95):
        for lb in (0.75, 0.80, 0.90):
            for ub in (0.10, 0.15, 0.20):
                for ui in (0.02, 0.03, 0.05):
                    ref = dict(base, auc=(la, 1.0), bacc=(lb, 1.0), brier=(ub, 0.0), instab=(ui, 0.0))
                    loss = {k: [] for k in A.METHODS}
                    for Mb, w in draws:
                        V = np.column_stack([np.clip((Mb[:, j] - ref[A.CRIT[c]][0]) / (ref[A.CRIT[c]][1] - ref[A.CRIT[c]][0]), 0, 1)
                                             for j, c in enumerate(cols)]) @ w
                        for k in A.METHODS: loss[k].append(V.max() - V[win[k]])
                    grid.append(dict(auc_lo=la, bacc_lo=lb, brier_hi=ub, instab_hi=ui,
                                     **{k: float(np.mean(v)) for k, v in loss.items()}))
    g = pd.DataFrame(grid); g.to_csv('results_posthoc/posthoc_11_mavt_grid.csv', index=False)
    out = {k: dict(min=float(g[k].min()), max=float(g[k].max()), median=float(g[k].median())) for k in A.METHODS}
    out['winners'] = {k: A.ALL[v] for k, v in win.items()}; out['grid_points'] = len(g)
    print(json.dumps(out)); json.dump(out, open('results_posthoc/posthoc_11_mavt.json', 'w'), indent=1)

if part == 'prom':
    rng = np.random.default_rng(np.random.SeedSequence(73412))
    def prom_v(M, w, ben, q=0.1, p=0.5):
        n = len(M); phi = np.zeros(n)
        for j in range(M.shape[1]):
            col = M[:, j] if ben[j] else -M[:, j]; rg = np.ptp(col)
            if rg < 1e-15: continue
            d = (col[:, None] - col[None, :]) / rg
            P = np.clip((d - q) / (p - q), 0, 1)
            phi += w[j] * (P.sum(1) - P.sum(0)) / (n - 1)
        return phi
    M0 = A.matrix(R, fx, np.arange(S0), np.arange(I))
    res = {}
    for tag, cols in (('perf', A.PERF), ('all', list(range(7)))):
        ben = A.BENEFIT[cols]; w0 = A.entropy_w(M0[:, cols], ben)
        F = {'PROMETHEE II (linear)': A.promethee, 'PROMETHEE II (V-shape, q=0.1, p=0.5)': prom_v,
             'PROMETHEE II (V-shape, q=0.05, p=0.3)': lambda M, w, b: prom_v(M, w, b, 0.05, 0.3)}
        win = {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in F.items()}
        acc1 = {k: np.zeros(nA) for k in F}; sel = {k: 0 for k in F}; B = 5000
        for _ in range(B):
            Mb = A.matrix(R, fx, rng.integers(0, S0, S0), rng.integers(0, I, I))[:, cols]
            wu = rng.dirichlet(np.ones(len(cols))); we = A.entropy_w(Mb, ben)
            for k, f in F.items():
                acc1[k][A.ranks(f(Mb, wu, ben)).argmin()] += 1
                sel[k] += A.ranks(f(Mb, we, ben)).argmin() == win[k]
        res[tag] = {k: dict(point_winner=A.ALL[win[k]], selection_confidence=sel[k] / B,
                            rank1=dict(zip(A.ALL, (acc1[k] / B).round(4).tolist()))) for k in F}
        print(tag, json.dumps(res[tag]), flush=True)
    json.dump(res, open('results_posthoc/posthoc_11_prom.json', 'w'), indent=1)
