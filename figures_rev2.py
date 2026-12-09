"""Figures 2 and 3 (second revision): Liberation Serif to match the text, colour scale, ITOR widths (at most 134 mm)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import analysis as A
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9.5, 'font.family': 'serif', 'font.serif': ['Liberation Serif'],
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 9.5, 'legend.fontsize': 8.5})
os.makedirs('figures_rev', exist_ok=True)
QC, CC = '#1b6ca8', '#c0392b'; METH = ['TOPSIS', 'VIKOR', 'PROMETHEE II']
def save(fig, name):
    fig.savefig(f'figures_rev/{name}.pdf'); fig.savefig(f'figures_rev/{name}.png', dpi=300); plt.close(fig)
df = A.load('runs')
fig, ax = plt.subplots(figsize=(5.2, 2.6))
for i, m in enumerate(A.ALL):
    v = df[df.model == m].auc.values; x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)); q = m.startswith('Q')
    ax.plot(x, v, 'o' if q else 's', ms=3, alpha=0.55, color=QC if q else CC, mec='none'); ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color='k', lw=1.4)
ax.set_xticks(range(len(A.ALL))); ax.set_xticklabels(A.ALL, fontsize=8.5); ax.set_ylabel('Test AUC (30 runs each)')
fig.tight_layout(); save(fig, 'fig2_auc')
def fig3(rows, name, size, fs=8.5):
    fig, axs = plt.subplots(len(rows), 3, figsize=size, sharey=True, sharex=True, squeeze=False)
    for row, (tag, ttl) in enumerate(rows):
        d0 = pd.read_csv(f'results/smaa_{tag}.csv')
        for c, meth in enumerate(METH):
            a = axs[row, c]; d = d0[d0.method == meth].set_index('model').loc[A.ALL]
            Bm = d[[f'b_r{r}' for r in range(1, 9)]].values
            im = a.imshow(Bm, cmap='Greys', vmin=0, vmax=1, aspect='auto')
            for i in range(8):
                a.add_patch(plt.Rectangle((d.point_rank.iloc[i] - 1.48, i - 0.48), 0.96, 0.96, fill=False, ec='white', lw=3.0))
                a.add_patch(plt.Rectangle((d.point_rank.iloc[i] - 1.48, i - 0.48), 0.96, 0.96, fill=False, ec='black', ls=(0, (3, 1.5)), lw=1.8))
                for r in range(8):
                    if Bm[i, r] >= 0.15 or r == d.point_rank.iloc[i] - 1:
                        v = 100 * Bm[i, r]
                        a.text(r, i, f'{v:.0f}', ha='center', va='center', fontsize=fs, color='white' if Bm[i, r] > 0.5 else 'k')
            a.set_xticks(range(8)); a.set_xticklabels(range(1, 9)); a.set_yticks(range(8)); a.set_yticklabels(A.ALL)
            a.set_title(f'{meth}, {ttl}')
            if row == len(rows) - 1: a.set_xlabel('Rank')
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    cax = fig.add_axes([0.875, 0.2, 0.018, 0.6]); cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(['0%', '50%', '100%']); cb.set_label('Acceptability')
    save(fig, name)
fig3((('all', '7 criteria'), ('perf', '5 criteria')), 'fig3_rank_acceptability', (7.6, 6.6), 8.5)
fig3((('perf', '5 criteria'),), 'fig3_rank_acceptability_perf', (5.25, 3.0), 6.8)
fig3((('all', '7 criteria'),), 'fig3_rank_acceptability_all', (5.25, 3.0), 6.8)
print('ok')
