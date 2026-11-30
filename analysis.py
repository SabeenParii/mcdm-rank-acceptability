"""Analysis fixed in protocol.txt: point MCDM ranking, SMAA under crossed bootstrap, paired contrasts."""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

B = 10000
ALL = ['Q-A1', 'Q-A3', 'Q-R3', 'Q-R3n', 'Q-ZZ', 'C-LR', 'C-MLP', 'C-TR']
QN = [m for m in ALL if m.startswith('Q')]
CN = [m for m in ALL if m.startswith('C')]
CRIT = ['auc', 'bacc', 'brier', 'params', 'twoq', 'robust_drop', 'instab']
BENEFIT = np.array([True, True, False, False, False, False, False])
PERF = [0, 1, 2, 5, 6]          # S1: without implementation cost (params, twoq)


def load(folder='runs'):
    rows = [{k: v for k, v in json.load(open(f)).items() if not isinstance(v, list)}
            for f in glob.glob(os.path.join(folder, '*.json'))]
    return pd.DataFrame(rows)


def cube(df):
    """Per-run arrays: R[metric] has shape (models, splits, seeds)."""
    R = {}
    for m in ('auc', 'bacc', 'brier', 'robust_drop'):
        R[m] = np.stack([df[df.model == a].pivot(index='split', columns='seed', values=m).values for a in ALL])
    fixed = {c: np.array([df[df.model == a][c].iloc[0] for a in ALL], float) for c in ('params', 'twoq')}
    return R, fixed


def matrix(R, fixed, si, ii):
    """Decision matrix (models x 7 criteria) from the drawn splits si and seeds ii."""
    sub = {m: R[m][:, si][:, :, ii] for m in R}
    auc = sub['auc']
    instab = auc.std(axis=2, ddof=1).mean(1) if len(set(ii)) > 1 else auc.std(axis=2).mean(1)
    return np.column_stack([sub['auc'].mean((1, 2)), sub['bacc'].mean((1, 2)), sub['brier'].mean((1, 2)),
                            fixed['params'], fixed['twoq'], sub['robust_drop'].mean((1, 2)), instab])


def entropy_w(M, ben):
    X = M.copy()
    for j in range(X.shape[1]):     # positive transform so that higher is better
        col = X[:, j]
        X[:, j] = (col - col.min()) if ben[j] else (col.max() - col)
        X[:, j] += 1e-9
    P = X / X.sum(0)
    E = -(P * np.log(P)).sum(0) / np.log(len(P))
    d = 1 - E
    return d / d.sum()


def topsis(M, w, ben):
    N = M / np.sqrt((M ** 2).sum(0) + 1e-300)
    V = N * w
    best = np.where(ben, V.max(0), V.min(0))
    worst = np.where(ben, V.min(0), V.max(0))
    dp = np.sqrt(((V - best) ** 2).sum(1))
    dm = np.sqrt(((V - worst) ** 2).sum(1))
    return dm / (dp + dm + 1e-300)          # higher is better


def vikor(M, w, ben, v=0.5):
    fb = np.where(ben, M.max(0), M.min(0))
    fw = np.where(ben, M.min(0), M.max(0))
    rng = np.where(np.abs(fb - fw) < 1e-15, 1, fb - fw)
    D = w * (fb - M) / rng
    S, Rr = D.sum(1), D.max(1)
    Q = v * (S - S.min()) / (np.ptp(S) + 1e-300) + (1 - v) * (Rr - Rr.min()) / (np.ptp(Rr) + 1e-300)
    return -Q                               # higher is better


def promethee(M, w, ben):
    n = len(M)
    phi = np.zeros(n)
    for j in range(M.shape[1]):
        col = M[:, j] if ben[j] else -M[:, j]
        p = np.ptp(col)
        if p < 1e-15:
            continue
        d = col[:, None] - col[None, :]
        P = np.clip(d / p, 0, 1)
        phi += w[j] * (P.sum(1) - P.sum(0)) / (n - 1)
    return phi                              # net flow, higher is better


METHODS = {'TOPSIS': topsis, 'VIKOR': vikor, 'PROMETHEE II': promethee}


def ranks(score):
    return (-score).argsort().argsort() + 1     # 1 = best


def run(folder='runs', out='results'):
    os.makedirs(out, exist_ok=True)
    df = load(folder)
    assert len(df) == 240, len(df)
    R, fixed = cube(df)
    S, I = R['auc'].shape[1:]
    allS, allI = np.arange(S), np.arange(I)
    M0 = matrix(R, fixed, allS, allI)
    pd.DataFrame(M0, index=ALL, columns=CRIT).to_csv(f'{out}/decision_matrix.csv')
    rng = np.random.default_rng(np.random.SeedSequence(20261201))
    res = {}
    for tag, cols in (('all', list(range(7))), ('perf', PERF)):
        ben = BENEFIT[cols]
        M0c = M0[:, cols]
        w0 = entropy_w(M0c, ben)
        point = {k: ranks(f(M0c, w0, ben)) for k, f in METHODS.items()}
        acc = {k: np.zeros((len(ALL), len(ALL))) for k in METHODS}
        qwin = {k: 0 for k in METHODS}
        meanrank = {k: np.zeros(len(ALL)) for k in METHODS}
        stay = 0
        wsum = {k: np.zeros((len(ALL), len(cols))) for k in METHODS}
        for b in range(B):
            si, ii = rng.integers(0, S, S), rng.integers(0, I, I)
            Mb = matrix(R, fixed, si, ii)[:, cols]
            w = rng.dirichlet(np.ones(len(cols)))
            for k, f in METHODS.items():
                r = ranks(f(Mb, w, ben))
                acc[k][np.arange(len(ALL)), r - 1] += 1
                meanrank[k] += r
                qwin[k] += int(min(r[:len(QN)]) < min(r[len(QN):]))
                wsum[k][r.argmin()] += w
            rb = ranks(topsis(Mb, entropy_w(Mb, ben), ben))          # P3: entropy weights per draw
            stay += int(rb[point['TOPSIS'].argmin()] == 1)
        rows = []
        for k in METHODS:
            a = acc[k] / B
            mr = meanrank[k] / B
            tau = kendalltau(point[k], mr).statistic
            for i, m in enumerate(ALL):
                n1 = acc[k][i, 0]
                rows.append(dict(criteria=tag, method=k, model=m, point_rank=int(point[k][i]), mean_smaa_rank=mr[i],
                                 rank1_acceptability=a[i, 0], **{f'b_r{r + 1}': a[i, r] for r in range(len(ALL))},
                                 **{f'cw_{CRIT[c]}': (wsum[k][i] / n1)[j] if n1 else np.nan for j, c in enumerate(cols)}))
            res[(tag, k)] = dict(P2_best_quantum_above_best_classical=qwin[k] / B, tau_point_vs_smaa=tau)
        res[(tag, 'TOPSIS')]['P3_point_rank1_stays_rank1'] = stay / B
        res[(tag, 'TOPSIS')]['point_rank1'] = ALL[int(point['TOPSIS'].argmin())]
        res[(tag, 'entropy_weights')] = dict(zip([CRIT[c] for c in cols], np.round(w0, 4)))
        pd.DataFrame(rows).to_csv(f'{out}/smaa_{tag}.csv', index=False)
    json.dump({f'{a}|{b}': v for (a, b), v in res.items()}, open(f'{out}/summary.json', 'w'), indent=1, default=float)

    # S2 paired contrasts in test AUC, crossed bootstrap
    A = {m: R['auc'][i] for i, m in enumerate(ALL)}
    bq = max(QN, key=lambda m: A[m].mean())
    bc = max(CN, key=lambda m: A[m].mean())
    con = [('Q-R3', 'C-MLP'), ('Q-R3', 'C-TR'), ('Q-R3', 'Q-R3n'), (bq, bc)]
    rows = []
    for a, b in con:
        D = A[a] - A[b]
        draws = np.array([D[rng.integers(0, S, S)][:, rng.integers(0, I, I)].mean() for _ in range(B)])
        est = D.mean()
        c = draws - draws.mean()
        p = (np.sum(np.abs(c) >= abs(est)) + 1) / (B + 1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        l9, h9 = np.percentile(draws, [5, 95])
        rows.append(dict(contrast=f'{a} - {b}', diff=est, ci_lo=lo, ci_hi=hi, ci90_lo=l9, ci90_hi=h9, p=p))
    C = pd.DataFrame(rows)
    p = C.p.values
    o = np.argsort(p)
    adj, run_ = np.empty_like(p), 0
    for r, i in enumerate(o):
        run_ = max(run_, min(1, (len(p) - r) * p[i]))
        adj[i] = run_
    C['p_holm'] = adj
    C['verdict'] = [', '.join(x for x in (('difference' if (r.ci_lo > 0 or r.ci_hi < 0) else ''),
                                          ('equivalent' if (r.ci90_lo > -0.01 and r.ci90_hi < 0.01) else '')) if x)
                    or 'inconclusive' for r in C.itertuples()]
    C.to_csv(f'{out}/contrasts_auc.csv', index=False)
    lv = df.groupby('model').agg(auc=('auc', 'mean'), auc_sd=('auc', 'std'), bacc=('bacc', 'mean'),
                                 brier=('brier', 'mean'), robust_drop=('robust_drop', 'mean'),
                                 epochs=('epochs', 'mean'), seconds=('seconds', 'mean'),
                                 params=('params', 'first'), twoq=('twoq', 'first'))
    for p_ in ('0.001', '0.01'):
        col = f'auc_gate_noise_{p_}'
        if col in df:
            lv[col] = df.groupby('model')[col].mean()
    lv.loc[ALL].to_csv(f'{out}/levels.csv')
    return res, C, lv


if __name__ == '__main__':
    res, C, lv = run()
    pd.set_option('display.width', 220)
    print(lv.round(4))
    print(C.round(4))
    for k, v in res.items():
        print(k, v)
