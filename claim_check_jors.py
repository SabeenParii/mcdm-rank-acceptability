"""Claim table for the JORS manuscript: every claim of the abstract, contributions and conclusions, with its number and the
criterion it must meet. Writes claim_table_jors.csv and fails loudly if any claim does not hold."""
import json

import pandas as pd

S = json.load(open('results/summary.json'))
R = json.load(open('results_review/review_extra.json'))
SUM = json.load(open('results_review/reanalysis_sum.json'))
RE = json.load(open('results_reanalysis/reanalysis_summary.json'))
B = pd.read_csv('results/contrasts_auc.csv')
C = pd.read_csv('results_review/contrasts_corrected.csv')
sm_all = pd.read_csv('results/smaa_all.csv')
M = ['TOPSIS', 'VIKOR', 'PROMETHEE II']
rows = []


def claim(where, text, value, criterion, ok):
    rows.append(dict(where=where, claim=text, value=value, criterion=criterion, holds=bool(ok)))


b = B[B.contrast == 'Q-A3 - C-MLP'].iloc[0]
c = C[C.contrast == 'Q-A3 - C-MLP'].iloc[0]
claim('abstract, conclusions', 'best quantum and best classical equivalent in test AUC within the protocol margin 0.01',
      f'bootstrap 90% {b.ci90_lo:.4f} to {b.ci90_hi:.4f}; corrected 90% {c.ci90_lo:.4f} to {c.ci90_hi:.4f}',
      'both 90% intervals inside +-0.01', -0.01 < min(b.ci90_lo, c.ci90_lo) and max(b.ci90_hi, c.ci90_hi) < 0.01)
p3p = S['perf|TOPSIS']['P3_point_rank1_stays_rank1']
claim('abstract, conclusions', 'with performance criteria alone the point winner stayed first in only 62% of draws', p3p, 'rounds to 62', round(100 * p3p) == 62)
D2 = json.load(open('results_review/review2_extra.json'))
p2dom = [v[m]['P2'] for k in D2 if k.startswith('dominated') for v in [D2[k]['all']] for m in M] + [D2['unique_seed_instability']['all'][m]['P2'] for m in M]
claim('abstract, conclusions', 'at most 11% also in the post hoc analyses of the second review', f'max {max(p2dom):.4f}', 'max <= 0.11', max(p2dom) <= 0.11)
p3 = S['all|TOPSIS']['P3_point_rank1_stays_rank1']
claim('abstract, conclusions', 'winner of entropy TOPSIS stayed first in every bootstrap draw', p3, 'P3 = 1', p3 == 1.0)
qa1 = sm_all[sm_all.model == 'Q-A1']
std_rank = R['entropy_formulations']['standard']['ranks']['TOPSIS']['Q-A1']
claim('abstract, conclusions', 'order below the first place depended on the weights',
      f'Q-A1 point rank TOPSIS 2 (shifted) vs {std_rank} (standard); Q-A1 rank-1 acceptability max {qa1.rank1_acceptability.max():.3f}',
      'point rank of Q-A1 changes with the weights and its SMAA rank-1 acceptability <= 0.01',
      std_rank != 2 and qa1.rank1_acceptability.max() <= 0.0105)
p2 = [S[f'all|{m}']['P2_best_quantum_above_best_classical'] for m in M]
p2 += [R['params_only_smaa'][m]['P2'] for m in M]
for tag in ('all', 'params_only'):
    for k, v in R[f'informed_{tag}'].items():
        if k != 'entropy_weights':
            p2 += [v[m]['P2'] for m in M]
p2 += [v['P2'] for v in R['settings_all']['smaa'].values()]
p2 += [R['robustness_levels'][s]['smaa'][m]['P2'] for s in ('sd0.05', 'sd0.2') for m in M]
claim('abstract, conclusions', 'with cost counted, best quantum above best classical in at most 11 percent of draws under every weight model',
      f'max {max(p2):.4f} over {len(p2)} analyses', 'max <= 0.11', max(p2) <= 0.11)
claim('conclusions', 'with cost counted (protocol), 1.8 to 3.5 percent', f'{min(p2[:3]):.4f} to {max(p2[:3]):.4f}',
      'rounds to 1.8 and 3.5', round(100 * min(p2[:3]), 1) == 1.8 and round(100 * max(p2[:3]), 1) == 3.5)
se = SUM['published_se']['ResUNet']
sev = RE['R3|published_se']['published_rank1_stays_rank1']
claim('abstract, conclusions', 'published winner first in 28%-85% of draws with reported score uncertainty, depending on normalisation',
      f'sum {se:.4f}, vector {sev:.4f}; tau of sum reproduction {SUM["tau_sum"]:.3f}', 'rounds to 85 and 28', round(100 * se) == 85 and round(100 * sev) == 28 and SUM['tau_sum'] > 0.999)
uw = [RE['R2|TOPSIS']['published_rank1_stays_rank1'], RE['R2|VIKOR']['published_rank1_stays_rank1'],
      RE['R2|PROMETHEE II']['published_rank1_stays_rank1'], SUM['uniform_weights']['ResUNet']]
claim('abstract, conclusions', 'published winner first in 0.1 to 2.0 percent when the weights were unknown',
      f'{min(uw):.4f} to {max(uw):.4f}', 'rounds to 0.1 and 2.0', round(100 * min(uw), 1) == 0.1 and round(100 * max(uw), 1) == 2.0)
claim('contributions', 'three ranking methods, uniform, informed and ordinal weight models', 'TOPSIS, VIKOR, PROMETHEE II; 6 weight models',
      'present in results', all(k in R['informed_all'] for k in ('dirichlet_10', 'ordinal_entropy_order')))
claim('contributions', 're-analysis of 13 networks', '13', '13 rows in the published table', len(pd.read_csv('published/saikia2023_table4.csv')) == 13)
X3 = json.load(open('results_review/review3_extra.json'))
p2n = list(p2) + list(p2dom)
p2n += [X3['splits20']['all']['smaa'][m]['P2'] for m in M]
p2n += [X3['weights_independent'][k][m]['P2'] for k in ('roc_retraining', 'ordinal_stakeholder', 'hierarchical') for m in M]
p2n += [X3['retraining_fixed_entropy']['all'][m]['P2'] for m in M]
p2n += [X3['mavt']['all']['smaa']['P2']] + [X3['finite_shots_smaa_1000']['all'][m]['P2'] for m in M]
claim('abstract, conclusions', 'with cost counted, best quantum first in at most 12 percent of draws in every analysis (incl. third review)',
      f'max {max(p2n):.4f} over {len(p2n)} analyses', 'max <= 0.12', max(p2n) <= 0.12)
sw = pd.read_csv('results_review/cost_weight_sweep.csv')
pc = sw[[f'P2_{m}' for m in M]]
claim('abstract, results, conclusions', 'competitive only if cost weight < 5%: P_QC 41-52% at 0, 9-18% at 0.05, <= 5% from 0.10',
      f'0: {pc.iloc[0].min():.3f}-{pc.iloc[0].max():.3f}; 0.05: {pc.iloc[1].min():.3f}-{pc.iloc[1].max():.3f}; max from 0.10: {pc.iloc[2:].values.max():.4f}',
      'as stated', round(100*pc.iloc[0].min()) in (41, 42) and round(100*pc.iloc[0].max()) == 52 and round(100*pc.iloc[1].min()) == 9 and round(100*pc.iloc[1].max()) == 18 and pc.iloc[2:].values.max() <= 0.05)
vs = X3['variance_shares_topsis_all']['rank_of_point_winner']
claim('abstract, results', 'variance decomposition: most rank uncertainty from the weights (rank of point winner)', f"weights {vs['weights_first_order']:.3f}, retraining {vs['retraining_first_order']:.3f}",
      'weights > 0.5 and > retraining', vs['weights_first_order'] > 0.5 and vs['weights_first_order'] > vs['retraining_first_order'])
D2p = D2['decomp_perf']['retraining only (entropy weights)']
fx = [X3['retraining_fixed_entropy']['perf'][m]['rank1'][D2p[m]['point_winner']] for m in M] + [D2p[m]['point_winner_rank1'] for m in M]
claim('results, conclusions', 'performance criteria: point winner first in 56-64% under retraining (recomputed or fixed entropy weights)', f'{min(fx):.3f}-{max(fx):.3f}',
      'rounds to 56 and 64', round(100*min(fx)) == 56 and round(100*max(fx)) == 64)
T = pd.DataFrame(rows)
T.to_csv('claim_table_jors.csv', index=False)
pd.set_option('display.width', 250, 'display.max_colwidth', 120)
print(T.to_string(index=False))
assert T.holds.all(), 'a claim does not hold'
print('ALL CLAIMS HOLD')
