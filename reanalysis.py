"""Re-analysis of the published ranking (protocol amendments 1 and 2): R1-R4."""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

import analysis as A

B = 10000
C = ['accuracy', 'precision', 'sensitivity', 'fmeasure', 'specificity', 'gmean', 'dsc', 'fpr']
BEN = np.array([1, 1, 1, 1, 1, 1, 1, 0], bool)
PUB = ['ResUNet', 'U-Net', 'MultiResUNet', 'Attention U-Net', 'Dense UNet', 'RAUNet', 'Inception U-Net', 'U-Net GAN',
       'UNet++', 'V-Net', 'DUNet', 'W-Net', 'DeepLabV3+']


def entropy_std(M):
    P = M / M.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        E = -np.nansum(np.where(P > 0, P * np.log(P), 0), 0) / np.log(len(M))
    d = 1 - E
    return d / d.sum()


def run(out='results_reanalysis'):
    os.makedirs(out, exist_ok=True)
    d = pd.read_csv('published/saikia2023_table4.csv')
    names = d.model.tolist()
    M = d[C].values.astype(float)
    SD = d[['sd_' + c for c in C]].values.astype(float)
    pubrank = np.array([PUB.index(m) + 1 for m in names])
    top = names.index('ResUNet')
    rng = np.random.default_rng(np.random.SeedSequence(20261201 + 1))
    res = {}
    # R1
    w = entropy_std(M)
    r1 = A.ranks(A.topsis(M, w, BEN))
    w_shift = A.entropy_w(M, BEN)
    r1s = A.ranks(A.topsis(M, w_shift, BEN))
    res['R1'] = dict(weights_std=dict(zip(C, w.round(4))), tau_std=kendalltau(r1, pubrank).statistic,
                     tau_shift=kendalltau(r1s, pubrank).statistic, rank_std=dict(zip(names, r1.tolist())),
                     rank_shift=dict(zip(names, r1s.tolist())), our_rank1=names[int(r1.argmin())])
    # R2: weight uncertainty (SMAA)
    rows = []
    for k, f in A.METHODS.items():
        acc = np.zeros((len(names), len(names)))
        for _ in range(B):
            wd = rng.dirichlet(np.ones(len(C)))
            r = A.ranks(f(M, wd, BEN))
            acc[np.arange(len(names)), r - 1] += 1
        acc /= B
        for i, m in enumerate(names):
            rows.append(dict(analysis='R2', method=k, model=m, published_rank=pubrank[i], rank1_acceptability=acc[i, 0],
                             top3_acceptability=acc[i, :3].sum(), mean_rank=(acc[i] * np.arange(1, len(names) + 1)).sum()))
        res[f'R2|{k}'] = dict(published_rank1_stays_rank1=acc[top, 0])
    # R3: score uncertainty, entropy weights recomputed per draw, TOPSIS
    levels = {'sd0.005': 0.005, 'sd0.01': 0.01, 'sd0.02': 0.02, 'published_se': None}
    for tag, s in levels.items():
        acc = np.zeros((len(names), len(names)))
        taus = []
        for _ in range(B):
            if s is None:
                noise = rng.normal(0, 1, M.shape) * SD / np.sqrt(20)
                # SDs are printed as proportions for the percent columns; FPR SDs are on the printed FPR scale
                noise[:, :7] *= 100
                Mb = M + noise
            else:
                Mb = M + rng.normal(0, s * 100, M.shape)
            Mb[:, :7] = np.clip(Mb[:, :7], 1e-9, 100)
            Mb[:, 7] = np.clip(Mb[:, 7], 1e-9, None)
            r = A.ranks(A.topsis(Mb, entropy_std(Mb), BEN))
            acc[np.arange(len(names)), r - 1] += 1
            taus.append(kendalltau(r, pubrank).statistic)
        acc /= B
        for i, m in enumerate(names):
            rows.append(dict(analysis='R3', method=tag, model=m, published_rank=pubrank[i], rank1_acceptability=acc[i, 0],
                             top3_acceptability=acc[i, :3].sum(), mean_rank=(acc[i] * np.arange(1, len(names) + 1)).sum()))
        res[f'R3|{tag}'] = dict(published_rank1_stays_rank1=acc[top, 0], mean_tau=float(np.mean(taus)),
                                modal_rank1=names[int(acc[:, 0].argmax())])
    # R4: redundancy
    R = pd.DataFrame(M, columns=C).corr()
    R.to_csv(f'{out}/criteria_correlation.csv')
    keep = [c for c in C if c != 'fmeasure']          # F-measure equals DSC in every row
    idx = [C.index(c) for c in keep]
    for k, f in A.METHODS.items():
        acc1 = np.zeros(len(names))
        for _ in range(B):
            wd = rng.dirichlet(np.ones(len(keep)))
            acc1[A.ranks(f(M[:, idx], wd, BEN[idx])).argmin()] += 1
        res[f'R4|{k}'] = dict(merged='fmeasure into dsc', published_rank1_stays_rank1=acc1[top] / B,
                              rank1_acceptability=dict(zip(names, (acc1 / B).round(4))))
    res['R4|fmeasure_equals_dsc_all_rows'] = bool(np.allclose(d.fmeasure, d.dsc))
    pd.DataFrame(rows).to_csv(f'{out}/reanalysis_ranks.csv', index=False)
    json.dump(res, open(f'{out}/reanalysis_summary.json', 'w'), indent=1, default=float)
    return res, pd.DataFrame(rows)


if __name__ == '__main__':
    res, rows = run()
    for k, v in res.items():
        print(k, v)
    pd.set_option('display.width', 200)
    print(rows[rows.rank1_acceptability > 0.02].round(3).to_string(index=False))
