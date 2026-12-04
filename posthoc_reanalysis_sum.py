"""Post hoc: the published order is reproduced exactly (Kendall tau 1) by TOPSIS with sum normalization and standard
entropy weights. This repeats R2 (uniform weights), R3 (published standard errors) and informed Dirichlet weights
with that variant of TOPSIS."""
import json
import numpy as np, pandas as pd
from scipy.stats import kendalltau
import reanalysis as RA, analysis as A
d = pd.read_csv('published/saikia2023_table4.csv'); names = d.model.tolist()
M = d[RA.C].values.astype(float); SD = d[['sd_' + c for c in RA.C]].values.astype(float); ben = RA.BEN
PUB = {'ResUNet': 0.9126, 'U-Net': 0.3261, 'MultiResUNet': 0.2896, 'Attention U-Net': 0.2291, 'Dense UNet': 0.1468,
       'RAUNet': 0.1178, 'Inception U-Net': 0.1122, 'U-Net GAN': 0.1108, 'UNet++': 0.1083, 'V-Net': 0.0919,
       'DUNet': 0.0860, 'W-Net': 0.0825, 'DeepLabV3+': 0.0759}
def topsis_sum(M, w, ben):
    V = M / M.sum(0) * w
    b = np.where(ben, V.max(0), V.min(0)); wo = np.where(ben, V.min(0), V.max(0))
    dp = np.sqrt(((V - b) ** 2).sum(1)); dm = np.sqrt(((V - wo) ** 2).sum(1))
    return dm / (dp + dm)
rng = np.random.default_rng(np.random.SeedSequence(20261203))
top, un = names.index('ResUNet'), names.index('U-Net')
w0 = RA.entropy_std(M)
c0 = topsis_sum(M, w0, ben)
out = dict(published_closeness=PUB, closeness_sum=dict(zip(names, c0.round(4))),
           closeness_vector=dict(zip(names, A.topsis(M, w0, ben).round(4))),
           tau_sum=kendalltau(A.ranks(c0), [list(PUB).index(n) + 1 for n in names]).statistic)
B = 10000
def rank1(gen):
    a = np.zeros(len(names))
    for _ in range(B):
        Mb, w = gen()
        a[A.ranks(topsis_sum(Mb, w, ben)).argmin()] += 1
    a /= B
    return dict(ResUNet=a[top], UNet=a[un], modal=names[int(a.argmax())], modal_share=a.max())
out['uniform_weights'] = rank1(lambda: (M, rng.dirichlet(np.ones(8))))
def se_draw():
    noise = rng.normal(0, 1, M.shape) * SD / np.sqrt(20); noise[:, :7] *= 100
    Mb = M + noise; Mb[:, :7] = np.clip(Mb[:, :7], 1e-9, 100); Mb[:, 7] = np.clip(Mb[:, 7], 1e-9, None)
    return Mb, RA.entropy_std(Mb)
out['published_se'] = rank1(se_draw)
for a in (10, 30, 100, 1000):
    out[f'dirichlet_{a}'] = rank1(lambda a=a: (M, rng.dirichlet(np.maximum(a * w0 * 8, 1e-3))))
json.dump(out, open('results_posthoc/reanalysis_sum.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ('published_closeness',)}, indent=1, default=float))
