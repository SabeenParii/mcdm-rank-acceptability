"""Figures for the JORS manuscript. Numbers come from results/, results_reanalysis/ and results_posthoc/."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as A

plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'legend.fontsize': 8})
os.makedirs('figures_jors', exist_ok=True)
QC, CC = '#1b6ca8', '#c0392b'
METH = ['TOPSIS', 'VIKOR', 'PROMETHEE II']


def save(fig, name):
    fig.savefig(f'figures_jors/{name}.pdf')
    fig.savefig(f'figures_jors/{name}.png', dpi=600)
    plt.close(fig)


# Figure 2: test AUC of every run, circles for quantum and squares for classical models
df = A.load('runs')
fig, ax = plt.subplots(figsize=(6.5, 2.8))
for i, m in enumerate(A.ALL):
    v = df[df.model == m].auc.values
    x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
    q = m.startswith('Q')
    ax.plot(x, v, 'o' if q else 's', ms=3, alpha=0.55, color=QC if q else CC, mec='none')
    ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color='k', lw=1.4)
ax.set_xticks(range(len(A.ALL)))
ax.set_xticklabels(A.ALL)
ax.set_ylabel('Test AUC (30 runs each)')
fig.tight_layout()
save(fig, 'fig2_auc')

# Figure 3: rank acceptability for the three methods, all seven criteria (top) and performance criteria (bottom)
fig, axs = plt.subplots(2, 3, figsize=(7.6, 6.6), sharey=True, sharex=True)
for row, tag, ttl in ((0, 'all', '7 criteria'), (1, 'perf', '5 criteria')):
    d0 = pd.read_csv(f'results/smaa_{tag}.csv')
    for c, meth in enumerate(METH):
        a = axs[row, c]
        d = d0[d0.method == meth].set_index('model').loc[A.ALL]
        Bm = d[[f'b_r{r}' for r in range(1, 9)]].values
        a.imshow(Bm, cmap='Greys', vmin=0, vmax=1, aspect='auto')
        for i in range(8):
            # heavy frame: white outline under a black dashed line, visible on light and dark cells in greyscale
            a.add_patch(plt.Rectangle((d.point_rank.iloc[i] - 1.48, i - 0.48), 0.96, 0.96, fill=False, ec='white', lw=3.2))
            a.add_patch(plt.Rectangle((d.point_rank.iloc[i] - 1.48, i - 0.48), 0.96, 0.96, fill=False, ec='black', ls=(0, (3, 1.5)), lw=2.0))
            for r in range(8):
                if Bm[i, r] >= 0.15:
                    a.text(r, i, f'{100 * Bm[i, r]:.0f}', ha='center', va='center', fontsize=8.5,
                           color='white' if Bm[i, r] > 0.5 else 'k')
        a.set_xticks(range(8)); a.set_xticklabels(range(1, 9), fontsize=9.5)
        a.set_yticks(range(8)); a.set_yticklabels(A.ALL, fontsize=9.5)
        a.set_title(f'{meth}, {ttl}', fontsize=10)
        if row == 1:
            a.set_xlabel('Rank')
fig.tight_layout()
save(fig, 'fig3_rank_acceptability')

# Figure 4: probability that the best quantum design ranks above the best classical control, by weight model
R = json.load(open('results_posthoc/posthoc_01.json'))
S = json.load(open('results/summary.json'))
wm = [('uniform', 'U'), ('dirichlet_10', 'D10'), ('dirichlet_30', 'D30'),
      ('dirichlet_100', 'D100'), ('dirichlet_1000', 'D1000'), ('ordinal_entropy_order', 'Ord')]
sets = [('all', 'Seven criteria'), ('params_only', 'Parameters as the only cost'), ('perf', 'Performance only')]
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.7), sharey=True)
mk = {'TOPSIS': 'o', 'VIKOR': 's', 'PROMETHEE II': '^'}
for a, (tag, ttl) in zip(axs, sets):
    for meth in METH:
        ys, ns = [], []
        for k, _ in wm:
            if k == 'uniform':
                ys.append(S[f'{tag}|{meth}']['P2_best_quantum_above_best_classical'] if tag != 'params_only'
                          else R['params_only_smaa'][meth]['P2'])
                ns.append(10000)
            else:
                ys.append(R[f'informed_{tag}'][k][meth]['P2'])
                ns.append(4000)
        ys, ns = np.array(ys), np.array(ns)
        se = 100 * 1.96 * np.sqrt(ys * (1 - ys) / ns)   # Monte Carlo 95% interval of each percentage
        off = {'TOPSIS': -0.15, 'VIKOR': 0.0, 'PROMETHEE II': 0.15}[meth]   # horizontal jitter so that markers do not hide each other
        a.errorbar([x + off for x in range(len(wm))], 100 * ys, yerr=se, fmt=mk[meth], label=meth, ms=4, capsize=2, elinewidth=0.9, mfc='none' if meth == 'VIKOR' else None)
    a.axvline(0.5, color='0.6', lw=0.6, ls=':'); a.axvline(4.5, color='0.6', lw=0.6, ls=':')   # separate categorical groups
    a.set_xticks(range(len(wm))); a.set_xticklabels([l for _, l in wm], fontsize=7.5, rotation=45, ha='right')
    a.set_title(ttl)
    a.set_ylim(-3, 75)
axs[0].set_ylabel('$P_{QC}$ (%)')
axs[0].legend(frameon=False)
fig.tight_layout()
save(fig, 'fig4_weight_models')

# Figure 5: re-analysis of the published ranking, rank-1 acceptability of the published winner and of U-Net
rr = pd.read_csv('results_reanalysis/reanalysis_ranks.csv')
sumj = json.load(open('results_posthoc/reanalysis_sum.json'))
rv = R['reanalysis_informed']


def r_(an, me, m):
    return rr[(rr.analysis == an) & (rr.method == me) & (rr.model == m)].rank1_acceptability.values[0]


rows = [('Uniform weights\nTOPSIS, vector', r_('R2', 'TOPSIS', 'ResUNet'), r_('R2', 'TOPSIS', 'U-Net')),
        ('Uniform weights\nTOPSIS, sum', sumj['uniform_weights']['ResUNet'], sumj['uniform_weights']['UNet']),
        ('Uniform weights\nVIKOR', r_('R2', 'VIKOR', 'ResUNet'), r_('R2', 'VIKOR', 'U-Net')),
        ('Uniform weights\nPROMETHEE II', r_('R2', 'PROMETHEE II', 'ResUNet'), r_('R2', 'PROMETHEE II', 'U-Net')),
        ('Entropy-anchored, $\\alpha=30$\nTOPSIS, vector', rv['dirichlet_30']['ResUNet'], rv['dirichlet_30']['UNet']),
        ('Entropy-anchored, $\\alpha=30$\nTOPSIS, sum', sumj['dirichlet_30']['ResUNet'], sumj['dirichlet_30']['UNet']),
        ('Published SE\nTOPSIS, vector', r_('R3', 'published_se', 'ResUNet'), r_('R3', 'published_se', 'U-Net')),
        ('Published SE\nTOPSIS, sum', sumj['published_se']['ResUNet'], sumj['published_se']['UNet'])]
fig, ax = plt.subplots(figsize=(7.0, 3.6))
y = np.arange(len(rows))[::-1]
ax.barh(y + 0.2, [r[1] for r in rows], 0.38, color='#555555', label='ResUNet (published rank 1)')
ax.barh(y - 0.2, [r[2] for r in rows], 0.38, color='#e67e22', hatch='//', edgecolor='white', label='U-Net (published rank 2)')
ax.set_yticks(y); ax.set_yticklabels([r[0].replace('\n', ', ') for r in rows])
ax.set_xlabel('Rank-1 acceptability')
ax.set_xlim(0, 1.0)
ax.legend(frameon=False, loc='upper right')
fig.tight_layout()
save(fig, 'fig5_reanalysis')
print('ok')


# Figure 6 (post hoc): P_QC against the total weight on the cost group;
# steps of 0.01 from 0 to 0.15 and of 0.05 above
import pandas as _pd
_sw = _pd.read_csv('results_posthoc/cost_weight_sweep.csv'); _sf = _pd.read_csv('results_posthoc/cost_sweep_fine.csv')
_fig, _axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
for _k, _mk in (('TOPSIS', 'o'), ('VIKOR', 's'), ('PROMETHEE II', '^')):
    _axs[0].plot(_sf.cost_weight, 100 * _sf[f'P_QC_{_k}'], marker=_mk, ms=3.5, lw=1.1, label=_k)
    _hi = _sw[_sw.cost_weight >= 0.15]
    _axs[1].plot(_hi.cost_weight, 100 * _hi[f'P2_{_k}'], marker=_mk, ms=3.5, lw=1.1, label=_k)
for _k, _c in zip(('TOPSIS', 'VIKOR', 'PROMETHEE II'), ('C0', 'C1', 'C2')):   # half of the value without cost
    _axs[0].axhline(50 * _sf[f'P_QC_{_k}'].iloc[0], color=_c, lw=0.7, ls=':')
for _a in _axs:
    _a.set_xlabel('total weight on the cost criteria')
_axs[0].set_ylabel('$P_{QC}$ (%)'); _axs[0].set_title('0 to 0.15, steps of 0.01', fontsize=8.5); _axs[1].set_title('0.15 to 1, steps of 0.05\n(y-axis 0 to 6%, enlarged)', fontsize=8.5)
_axs[1].set_ylim(0, 6); _axs[0].legend(frameon=False, fontsize=7.5)
_fig.tight_layout()
_fig.savefig('jors/figures/fig6_cost_sweep.pdf')
