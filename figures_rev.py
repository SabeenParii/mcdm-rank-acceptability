"""Figures for the JORS manuscript. Numbers come from results/, results_reanalysis/ and results_posthoc/."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as A

plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9.5, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'legend.fontsize': 8})
os.makedirs('figures_rev', exist_ok=True)
QC, CC = '#1b6ca8', '#c0392b'
METH = ['TOPSIS', 'VIKOR', 'PROMETHEE II']


def save(fig, name):
    fig.savefig(f'figures_rev/{name}.pdf')
    fig.savefig(f'figures_rev/{name}.png', dpi=600)
    plt.close(fig)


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
                inframe = r == d.point_rank.iloc[i] - 1
                if Bm[i, r] >= 0.15 or inframe:
                    v = 100 * Bm[i, r]
                    a.text(r, i, f'{v:.0f}' if v >= 0.5 else '0', ha='center', va='center', fontsize=8.5,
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
fig, axs = plt.subplots(1, 3, figsize=(6.3, 3.0), sharey=True)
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
    a.axvline(0.5, color='0.6', lw=0.6, ls=':'); a.axvline(4.5, color='0.6', lw=0.6, ls=':')   # dotted lines separate categorical groups
    a.set_xticks(range(len(wm))); a.set_xticklabels(['U', '10', '30', '100', '1k', 'Ord'], fontsize=8.5)
    a.set_title(ttl)
    a.set_ylim(-3, 75)
axs[0].set_ylabel('$P_{QC}$ (%)')
axs[1].set_xlabel('Weight model (U uniform; 10 to 1k entropy-anchored Dirichlet; Ord ordinal)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92))
save(fig, 'fig4_weight_models')

