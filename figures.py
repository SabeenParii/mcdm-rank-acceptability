"""Figures for the MCDM manuscript (descriptive; numbers from results/ and results_reanalysis/)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import analysis as A

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
os.makedirs('figures', exist_ok=True)
QC, CC = '#1b6ca8', '#c0392b'
col = lambda m: QC if m.startswith('Q') else CC

# Fig 1: test AUC of every run
df = A.load('runs')
fig, ax = plt.subplots(figsize=(6.5, 3))
for i, m in enumerate(A.ALL):
    v = df[df.model == m].auc.values
    x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
    ax.plot(x, v, 'o', ms=2.5, alpha=0.5, color=col(m))
    ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color='k', lw=1.4)
ax.set_xticks(range(len(A.ALL)))
ax.set_xticklabels(A.ALL)
ax.set_ylabel('test AUC (30 runs each)')
fig.tight_layout()
fig.savefig('figures/fig1_auc.pdf'); fig.savefig('figures/fig1_auc.png', dpi=200)

# Fig 2: rank acceptability (TOPSIS) for all criteria and performance criteria, with point ranks
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for a, tag, title in zip(axs, ('all', 'perf'), ('seven criteria', 'performance criteria only')):
    d = pd.read_csv(f'results/smaa_{tag}.csv')
    d = d[d.method == 'TOPSIS'].set_index('model').loc[A.ALL]
    B = d[[f'b_r{r}' for r in range(1, 9)]].values
    im = a.imshow(B, cmap='Greys', vmin=0, vmax=1, aspect='auto')
    for i in range(8):
        a.plot(d.point_rank.iloc[i] - 1, i, 'x', color='#e67e22', ms=7, mew=2)
        for r in range(8):
            if B[i, r] >= 0.1:
                a.text(r, i, f'{B[i, r]:.2f}', ha='center', va='center', fontsize=6.5,
                       color='white' if B[i, r] > 0.5 else 'k')
    a.set_xticks(range(8)); a.set_xticklabels(range(1, 9)); a.set_xlabel('rank')
    a.set_yticks(range(8)); a.set_yticklabels(A.ALL)
    a.set_title(f'TOPSIS, {title}')
fig.text(0.5, 0.01, 'grey: SMAA rank acceptability (crossed bootstrap x uniform weights); orange x: conventional point rank '
         '(entropy weights)', ha='center', fontsize=7.5)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig('figures/fig2_rank_acceptability.pdf'); fig.savefig('figures/fig2_rank_acceptability.png', dpi=200)

# Fig 3: re-analysis of the published ranking
r = pd.read_csv('results_reanalysis/reanalysis_ranks.csv')
models = ['ResUNet', 'U-Net', 'RAUNet', 'Dense UNet', 'Attention U-Net']
settings = [('R2', 'TOPSIS'), ('R2', 'VIKOR'), ('R2', 'PROMETHEE II'), ('R3', 'published_se'), ('R3', 'sd0.005'),
            ('R3', 'sd0.01'), ('R3', 'sd0.02')]
lab = ['weights: TOPSIS', 'weights: VIKOR', 'weights: PROMETHEE II', 'scores: published SE', 'scores: SD 0.005',
       'scores: SD 0.01', 'scores: SD 0.02']
fig, ax = plt.subplots(figsize=(7.5, 3.2))
w = 0.16
colors = ['#7d7d7d', '#1b6ca8', '#c0392b', '#e67e22', '#27ae60']
for k, m in enumerate(models):
    vals = [r[(r.analysis == a_) & (r.method == me) & (r.model == m)].rank1_acceptability.values[0] for a_, me in settings]
    ax.bar(np.arange(len(settings)) + (k - 2) * w, vals, w, label=m + (' (published rank 1)' if m == 'ResUNet' else ''),
           color=colors[k])
ax.set_xticks(range(len(settings))); ax.set_xticklabels(lab, rotation=20, ha='right', fontsize=7.5)
ax.set_ylabel('rank-1 acceptability')
ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig('figures/fig3_reanalysis.pdf'); fig.savefig('figures/fig3_reanalysis.png', dpi=200)
print('ok')
