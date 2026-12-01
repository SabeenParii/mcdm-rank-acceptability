"""Post hoc sensitivity analyses requested in the pre-submission review (not part of the protocol or its amendments).
All use the 240 existing runs or the published table; nothing is retrained except the full-feature reference models."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import kendalltau
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analysis as A
import mq
import reanalysis as RA

OUT = 'results_review'
os.makedirs(OUT, exist_ok=True)
ALL, QN = A.ALL, A.QN
nQ = len(QN)
BEN = A.BENEFIT
res = {}


def entropy_std(M):
    return RA.entropy_std(M)


def smaa(R, fixed, cols, wdraw, B, rng, methods=A.METHODS, extra=None):
    """Rank-1 acceptability, P2 and mean rank for each method; wdraw(rng) gives a weight vector."""
    ben = BEN[cols]
    S, I = R['auc'].shape[1:]
    acc1 = {k: np.zeros(len(ALL)) for k in methods}
    p2 = {k: 0 for k in methods}
    ties = 0
    for _ in range(B):
        si, ii = rng.integers(0, S, S), rng.integers(0, I, I)
        Mb = (extra(si, ii) if extra else A.matrix(R, fixed, si, ii))[:, cols]
        w = wdraw(rng)
        for k, f in methods.items():
            sc = f(Mb, w, ben)
            r = A.ranks(sc)
            acc1[k][r.argmin()] += 1
            p2[k] += int(min(r[:nQ]) < min(r[nQ:]))
            if k == 'TOPSIS' and np.sum(np.isclose(sc, sc.max(), rtol=0, atol=1e-12)) > 1:
                ties += 1
    return {k: dict(rank1=dict(zip(ALL, (acc1[k] / B).round(4))), P2=p2[k] / B) for k in methods}, ties / B


def main():
    df = A.load('runs')
    R, fixed = A.cube(df)
    S, I = R['auc'].shape[1:]
    M0 = A.matrix(R, fixed, np.arange(S), np.arange(I))
    rng = np.random.default_rng(np.random.SeedSequence(20261202))
    allc = list(range(7))

    # 1. Both entropy formulations for the point rankings of the main analysis
    w_shift = A.entropy_w(M0, BEN)
    w_std = entropy_std(M0)
    pr = {}
    for tag, w in (('shifted', w_shift), ('standard', w_std)):
        pr[tag] = dict(weights=dict(zip(A.CRIT, w.round(4))),
                       ranks={k: dict(zip(ALL, A.ranks(f(M0, w, BEN)).tolist())) for k, f in A.METHODS.items()})
    res['entropy_formulations'] = pr

    # 2. Cost criteria: single family-neutral cost (parameters only, two-qubit gates removed)
    cols6 = [0, 1, 2, 3, 5, 6]
    w6 = A.entropy_w(M0[:, cols6], BEN[cols6])
    res['params_only_point'] = {k: dict(zip(ALL, A.ranks(f(M0[:, cols6], w6, BEN[cols6])).tolist()))
                                for k, f in A.METHODS.items()}
    res['params_only_weights'] = dict(zip([A.CRIT[c] for c in cols6], w6.round(4)))
    res['params_only_smaa'], _ = smaa(R, fixed, cols6, lambda g: g.dirichlet(np.ones(6)), 10000, rng)

    # 3. Informed weight models centred on the entropy weights (main analysis, all seven criteria and performance only)
    for tag, cols in (('all', allc), ('perf', A.PERF), ('params_only', cols6)):
        w0 = A.entropy_w(M0[:, cols], BEN[cols])
        out = {}
        for alpha in (10, 30, 100, 1000):
            out[f'dirichlet_{alpha}'], _ = smaa(R, fixed, cols, lambda g, a=alpha, w=w0: g.dirichlet(a * w * len(w)), 4000, rng)
        order = np.argsort(-w0)

        def ordinal(g, order=order, n=len(cols)):
            w = np.sort(g.dirichlet(np.ones(n)))[::-1]
            out_ = np.empty(n)
            out_[order] = w
            return out_
        out['ordinal_entropy_order'], _ = smaa(R, fixed, cols, ordinal, 4000, rng)
        res[f'informed_{tag}'] = dict(entropy_weights=dict(zip([A.CRIT[c] for c in cols], w0.round(4))), **out)

    # 4. Ties and Monte Carlo error
    _, tie_share = smaa(R, fixed, allc, lambda g: g.dirichlet(np.ones(7)), 2000, rng)
    res['ties_topsis_share'] = tie_share
    res['mc_se_max'] = float(np.sqrt(0.25 / 10000))

    # 5. Method settings: VIKOR v and PROMETHEE preference threshold
    def vik(v):
        return lambda M, w, b: A.vikor(M, w, b, v)

    def prom(frac):
        def f(M, w, ben):
            n = len(M)
            phi = np.zeros(n)
            for j in range(M.shape[1]):
                col = M[:, j] if ben[j] else -M[:, j]
                p = np.ptp(col) * frac
                if np.ptp(col) < 1e-15:
                    continue
                d = col[:, None] - col[None, :]
                P = (d > 0).astype(float) if frac == 0 else np.clip(d / p, 0, 1)
                phi += w[j] * (P.sum(1) - P.sum(0)) / (n - 1)
            return phi
        return f
    meth = {'VIKOR v=0.25': vik(0.25), 'VIKOR v=0.75': vik(0.75), 'PROMETHEE p=0.5 range': prom(0.5),
            'PROMETHEE usual': prom(0.0)}
    for tag, cols in (('all', allc), ('perf', A.PERF)):
        w0 = A.entropy_w(M0[:, cols], BEN[cols])
        pt = {k: dict(zip(ALL, A.ranks(f(M0[:, cols], w0, BEN[cols])).tolist())) for k, f in meth.items()}
        sm, _ = smaa(R, fixed, cols, lambda g, n=len(cols): g.dirichlet(np.ones(n)), 4000, rng, methods=meth)
        res[f'settings_{tag}'] = dict(point=pt, smaa=sm)

    # 6. Robustness criterion at other input-noise levels (recomputed from the saved weights)
    rob = {}
    for sd in (0.05, 0.2):
        drop = np.zeros((len(ALL), S, I))
        for i, m in enumerate(ALL):
            for s in range(S):
                _, _, _, _, Xte, yte = mq.data(s)
                for k in range(I):
                    r = df[(df.model == m) & (df.split == s) & (df.seed == k)].iloc[0]
                    import glob
                    P = [np.array(x) for x in json.load(open(f'runs/{m}_{s}_{k}.json'))['weights']]
                    auc = r.auc
                    nr = np.random.default_rng([s, k, 99])
                    noisy = [roc_auc_score(yte, mq.forward(m, P, Xte + nr.normal(0, sd, Xte.shape))[0]) for _ in range(5)]
                    drop[i, s, k] = auc - np.mean(noisy)
        R2 = dict(R)
        R2['robust_drop'] = drop
        M2 = A.matrix(R2, fixed, np.arange(S), np.arange(I))
        w2 = A.entropy_w(M2, BEN)
        sm, _ = smaa(R2, fixed, allc, lambda g: g.dirichlet(np.ones(7)), 4000, rng)
        rob[f'sd{sd}'] = dict(mean_drop=dict(zip(ALL, M2[:, 5].round(4))),
                              point_topsis=dict(zip(ALL, A.ranks(A.topsis(M2, w2, BEN)).tolist())), smaa=sm)
    res['robustness_levels'] = rob

    # 7. Corrected resampled t test (Nadeau and Bengio, 2003) for the four AUC contrasts, TOST at 0.01 and 0.005
    Aauc = {m: R['auc'][i] for i, m in enumerate(ALL)}
    bq = max(QN, key=lambda m: Aauc[m].mean())
    bc = max(A.CN, key=lambda m: Aauc[m].mean())
    con = [('Q-R3', 'C-MLP'), ('Q-R3', 'C-TR'), ('Q-R3', 'Q-R3n'), (bq, bc)]
    boot = pd.read_csv('results/contrasts_auc.csv')
    rows = []
    ratio = 171 / 398
    for a, b in con:
        d = (Aauc[a] - Aauc[b]).mean(1)           # per split, averaged over seeds
        J = len(d)
        se = np.sqrt((1 / J + ratio) * d.var(ddof=1))
        t = d.mean() / se
        p = 2 * stats.t.sf(abs(t), J - 1)
        q95, q90 = stats.t.ppf(0.975, J - 1), stats.t.ppf(0.95, J - 1)
        br = boot[boot.contrast == f'{a} - {b}'].iloc[0]
        rows.append(dict(contrast=f'{a} - {b}', diff=d.mean(), se_corrected=se, p_corrected=p,
                         ci95_lo=d.mean() - q95 * se, ci95_hi=d.mean() + q95 * se,
                         ci90_lo=d.mean() - q90 * se, ci90_hi=d.mean() + q90 * se,
                         boot_ci90_lo=br.ci90_lo, boot_ci90_hi=br.ci90_hi))
    C = pd.DataFrame(rows)
    p = C.p_corrected.values
    o = np.argsort(p)
    adj, run_ = np.empty_like(p), 0
    for r_, i in enumerate(o):
        run_ = max(run_, min(1, (len(p) - r_) * p[i]))
        adj[i] = run_
    C['p_holm_corrected'] = adj
    for mg in (0.01, 0.005):
        C[f'equiv_corrected_{mg}'] = (C.ci90_lo > -mg) & (C.ci90_hi < mg)
        C[f'equiv_boot_{mg}'] = (C.boot_ci90_lo > -mg) & (C.boot_ci90_hi < mg)
    C['difference_corrected'] = (C.p_holm_corrected < 0.05) & ((C.ci95_lo > 0) | (C.ci95_hi < 0))
    C.to_csv(f'{OUT}/contrasts_corrected.csv', index=False)
    # between-split SD of AUC per model, for the margin discussion
    res['between_split_sd_auc'] = {m: float(Aauc[m].mean(1).std(ddof=1)) for m in ALL}

    # 8. Reference models on the full feature set and on the four components, tuned by inner cross-validation
    d = load_breast_cancer()
    X, y = d.data, (d.target == 0).astype(float)
    ref = {'LR full 30 features, tuned': [], 'LR 4 PCA components, tuned': []}
    for s in range(S):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=s)
        m1 = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=20, cv=5, scoring='roc_auc', max_iter=5000))
        m1.fit(Xtr, ytr)
        ref['LR full 30 features, tuned'].append(roc_auc_score(yte, m1.predict_proba(Xte)[:, 1]))
        m2 = make_pipeline(StandardScaler(), PCA(4, random_state=0),
                           LogisticRegressionCV(Cs=20, cv=5, scoring='roc_auc', max_iter=5000))
        m2.fit(Xtr, ytr)
        ref['LR 4 PCA components, tuned'].append(roc_auc_score(yte, m2.predict_proba(Xte)[:, 1]))
    res['reference_models'] = {k: dict(mean_auc=float(np.mean(v)), sd=float(np.std(v, ddof=1))) for k, v in ref.items()}

    # 9. Sensitivity at 95% specificity (descriptive, clinically oriented)
    sens = {}
    for m in ALL:
        vals = []
        for r in df[df.model == m].itertuples():
            js = json.load(open(f'runs/{m}_{r.split}_{r.seed}.json'))
            pp, yy = np.array(js['test_prob']), np.array(js['test_y'])
            thr = np.quantile(pp[yy == 0], 0.95)
            vals.append(np.mean(pp[yy == 1] > thr))
        sens[m] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)))
    res['sensitivity_at_spec95'] = sens

    # 10. Decision matrix with four decimals and standard deviations over runs
    sd = {}
    for c in ('auc', 'bacc', 'brier', 'robust_drop'):
        sd[c] = R[c].reshape(len(ALL), -1).std(1, ddof=1)
    inst = R['auc'].std(2, ddof=1)                 # per split
    dm = pd.DataFrame(M0, index=ALL, columns=A.CRIT)
    for c in sd:
        dm[c + '_sd'] = sd[c]
    dm['instab_sd_over_splits'] = inst.std(1, ddof=1)
    dm.to_csv(f'{OUT}/decision_matrix_4dp.csv')

    # 11. Confidence factors of the central weights (TOPSIS, all criteria) over 2,000 bootstrap matrices
    sm = pd.read_csv('results/smaa_all.csv')
    mats = [A.matrix(R, fixed, rng.integers(0, S, S), rng.integers(0, I, I)) for _ in range(2000)]
    cf = {}
    for k, f in A.METHODS.items():
        cf[k] = {}
        sub = sm[sm.method == k]
        for i, m in enumerate(ALL):
            row = sub[sub.model == m].iloc[0]
            w = np.array([row[f'cw_{c}'] for c in A.CRIT])
            if np.any(np.isnan(w)):
                continue
            cf[k][m] = float(np.mean([A.ranks(f(Mb, w, BEN))[i] == 1 for Mb in mats]))
    res['confidence_factors'] = cf

    # 12. Re-analysis: informed weights centred on the published-style entropy weights
    dpub = pd.read_csv('published/saikia2023_table4.csv')
    names = dpub.model.tolist()
    Mp = dpub[RA.C].values.astype(float)
    wp = entropy_std(Mp)
    top, un = names.index('ResUNet'), names.index('U-Net')
    re = {'closeness_ours': dict(zip(names, A.topsis(Mp, wp, RA.BEN).round(4)))}
    for alpha in (10, 30, 100, 1000):
        a1 = np.zeros(len(names))
        for _ in range(10000):
            w = rng.dirichlet(np.maximum(alpha * wp * len(wp), 1e-3))
            a1[A.ranks(A.topsis(Mp, w, RA.BEN)).argmin()] += 1
        re[f'dirichlet_{alpha}'] = dict(ResUNet=a1[top] / 10000, UNet=a1[un] / 10000,
                                        modal=names[int(a1.argmax())], modal_share=a1.max() / 10000)
    res['reanalysis_informed'] = re

    json.dump(res, open(f'{OUT}/review_extra.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:6000])
    print(C.round(4).to_string())


if __name__ == '__main__':
    main()
