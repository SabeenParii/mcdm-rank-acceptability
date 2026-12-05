"""Claim table for the JORS manuscript: every claim of the abstract, contributions and conclusions, with its number and the
criterion it must meet. Writes claim_table_jors.csv and fails loudly if any claim does not hold."""
import json
import os
import numpy as np

import pandas as pd

S = json.load(open('results/summary.json'))
R = json.load(open('results_posthoc/posthoc_01.json'))
SUM = json.load(open('results_posthoc/reanalysis_sum.json'))
RE = json.load(open('results_reanalysis/reanalysis_summary.json'))
B = pd.read_csv('results/contrasts_auc.csv')
C = pd.read_csv('results_posthoc/contrasts_corrected.csv')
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
claim('results', 'protocol TOPSIS: with performance criteria alone the point winner stayed first in 62% of draws (recomputed entropy weights)', p3p, 'rounds to 62', round(100 * p3p) == 62)
D2 = json.load(open('results_posthoc/posthoc_02.json'))
p2dom = [v[m]['P2'] for k in D2 if k.startswith('dominated') for v in [D2[k]['all']] for m in M] + [D2['unique_seed_instability']['all'][m]['P2'] for m in M]
claim('check (superseded by the 12.1% claim)', 'at most 11% also in the post hoc analyses of set 2', f'max {max(p2dom):.4f}', 'max <= 0.11', max(p2dom) <= 0.11)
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
claim('check (superseded by the 12.1% claim)', 'with cost counted, best quantum above best classical in at most 11 percent of draws under every weight model',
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
X3 = json.load(open('results_posthoc/posthoc_03.json'))
p2n = list(p2) + list(p2dom)
p2n += [X3['splits20']['all']['smaa'][m]['P2'] for m in M]
p2n += [X3['weights_independent'][k][m]['P2'] for k in ('roc_retraining', 'ordinal_stakeholder', 'hierarchical') for m in M]
p2n += [X3['retraining_fixed_entropy']['all'][m]['P2'] for m in M]
p2n += [X3['mavt']['all']['smaa']['P2']] + [X3['finite_shots_smaa_1000']['all'][m]['P2'] for m in M]
claim('check (superseded by the 12.1% claim)', 'with cost counted, best quantum first in at most 12 percent of draws in every analysis (incl. set 3)',
      f'max {max(p2n):.4f} over {len(p2n)} analyses', 'max <= 0.12', max(p2n) <= 0.12)
sw = pd.read_csv('results_posthoc/cost_weight_sweep.csv')
pc = sw[[f'P2_{m}' for m in M]]
claim('abstract, results, conclusions', 'competitive only if cost weight < 5%: P_QC 41-52% at 0, 9-18% at 0.05, <= 5% from 0.10',
      f'0: {pc.iloc[0].min():.3f}-{pc.iloc[0].max():.3f}; 0.05: {pc.iloc[1].min():.3f}-{pc.iloc[1].max():.3f}; max from 0.10: {pc.iloc[2:].values.max():.4f}',
      'as stated', round(100*pc.iloc[0].min()) in (41, 42) and round(100*pc.iloc[0].max()) == 52 and round(100*pc.iloc[1].min()) == 9 and round(100*pc.iloc[1].max()) == 18 and pc.iloc[2:].values.max() <= 0.05)
D2p = D2['decomp_perf']['retraining only (entropy weights)']
fx = [X3['retraining_fixed_entropy']['perf'][m]['rank1'][D2p[m]['point_winner']] for m in M] + [D2p[m]['point_winner_rank1'] for m in M]
claim('results, conclusions', 'performance criteria: point winner first in 56-64% under retraining (recomputed or fixed entropy weights)', f'{min(fx):.3f}-{max(fx):.3f}',
      'rounds to 56 and 64', round(100*min(fx)) == 56 and round(100*max(fx)) == 64)
fr = [D2p[m]['point_winner_rank1'] for m in M]
claim('abstract, conclusions, checklist', 'protocol (entropy weights recomputed): point winner first in 56-63%', f'{min(fr):.3f}-{max(fr):.3f}', 'rounds to 56 and 63', round(100*min(fr)) == 56 and round(100*max(fr)) == 63)
# post hoc set 4
X4 = json.load(open('results_posthoc/posthoc_04.json'))
sr = X4['single_run']
pw = [sr['perf']['entropy_fixed'][m]['point_winner_rank1'] for m in M]
claim('results, discussion, conclusions', 'single retraining, performance criteria, fixed entropy weights: point winner first in 30-45%', f'{min(pw):.4f}-{max(pw):.4f}',
      'rounds to 30 and 45', round(100*min(pw)) == 30 and round(100*max(pw)) == 45)
pq = [sr['perf']['entropy_fixed'][m]['P_QC'] for m in M]
claim('results', 'single retraining, performance criteria, fixed entropy weights: a quantum design first in 48-55%', f'{min(pq):.4f}-{max(pq):.4f}',
      'rounds to 48 and 55', round(100*min(pq)) == 48 and round(100*max(pq)) == 55)
al = [sr['all']['uniform'][m]['point_winner_rank1'] for m in M]; af = [sr['all']['entropy_fixed'][m]['point_winner_rank1'] for m in M]
claim('results', 'single retraining, seven criteria: C-LR first in 67-73% (uniform) and 99.9-100% (fixed entropy)', f'{min(al):.4f}-{max(al):.4f}; {min(af):.4f}-{max(af):.4f}',
      'as stated', round(100*min(al)) == 67 and round(100*max(al)) == 73 and round(100*min(af), 1) >= 99.9)
D2a = D2['decomp_all']
fa = [X3['retraining_fixed_entropy']['all'][m]['rank1']['C-LR'] for m in M]
claim('abstract', 'seven criteria, retraining only: winner first in 99-100% of draws (fixed entropy weights) and 100% (recomputed, TOPSIS protocol)', f'{min(fa):.4f}-{max(fa):.4f}; protocol {p3}',
      'rounds to >= 99 and P3 = 1', round(100*min(fa)) >= 99 and p3 == 1.0)
VS = pd.read_csv('results_posthoc/variance_shares_anova.csv')
w = VS[(VS.criteria == 'all') & (VS.outcome == 'rank_of_point_winner')]
rep = json.loads(VS[(VS.criteria == 'all') & (VS.method == 'TOPSIS') & (VS.outcome == 'rank_of_point_winner')].replicates_weights.iloc[0])
claim('results, discussion', 'seven criteria: weights had the largest share of the rank of the point winner under all three methods (TOPSIS 0.59; PROMETHEE 0.73; VIKOR 0.82)',
      '; '.join(f'{m}: w {a:.3f} r {b:.3f} i {c:.3f}' for m, a, b, c in zip(w.method, w.weights, w.retraining, w.interaction)) + f'; replicates {rep}',
      'weights largest for every method; values round as stated', all((w.weights > w.retraining) & (w.weights > w.interaction)) and round(min(rep), 2) == 0.40 and round(max(rep), 2) == 0.59
      and [round(x, 2) for x in w.weights] == [0.59, 0.82, 0.73])
z = VS[(VS.criteria == 'all') & (VS.outcome == 'P_QC_indicator')]
claim('results', 'P_QC indicator: interaction largest, 0.57-0.81', f'{z.interaction.min():.3f}-{z.interaction.max():.3f}', 'interaction largest; rounds to 0.57 and 0.81',
      all((z.interaction > z.weights) & (z.interaction > z.retraining)) and round(z.interaction.min(), 2) == 0.57 and round(z.interaction.max(), 2) == 0.81)
pp = VS[(VS.criteria == 'perf') & (VS.method == 'TOPSIS') & (VS.outcome == 'rank_of_point_winner')].iloc[0]
claim('results', 'performance criteria, TOPSIS: retraining largest share of the rank of the point winner (0.54)', f'{pp.retraining:.3f}', 'largest and rounds to 0.54',
      pp.retraining > max(pp.weights, pp.interaction) and round(pp.retraining, 2) == 0.54)
p20 = [X3['splits20']['perf']['smaa'][m]['P2'] for m in M]; p10 = [S[f'perf|{m}']['P2_best_quantum_above_best_classical'] for m in M]
claim('results, checklist', '20 splits: performance-only P_QC fell from 42-52% to 31-38%', f'10: {min(p10):.4f}-{max(p10):.4f}; 20: {min(p20):.4f}-{max(p20):.4f}',
      'round as stated', round(100*min(p10)) == 42 and round(100*max(p10)) == 52 and round(100*min(p20)) == 31 and round(100*max(p20)) == 38)
SC = json.load(open('results_posthoc/posthoc_04_saikia_correlated.json'))
cs = [SC[k]['sum'] for k in SC if k != 'rho=0.0']; cv = [SC[k]['vector'] for k in SC if k != 'rho=0.0']
claim('results', 'correlated perturbations (rho 0.5-0.95): ResUNet first in 95-100% (sum) and 13-25% (vector)', f'{min(cs):.4f}-{max(cs):.4f}; {min(cv):.4f}-{max(cv):.4f}',
      'round as stated', round(100*min(cs)) == 95 and round(100*max(cs)) == 100 and round(100*min(cv)) == 13 and round(100*max(cv)) == 25)
CT = pd.read_csv('results_posthoc/contrasts_corrected_two_ratios.csv')
claim('methods', 'corrected t-test: same verdicts with 171/398 and 171/318', 'equivalence 0.01 and 0.005 for every contrast under both ratios',
      'all equivalent at both margins under both ratios', CT['equiv_0.01'].all() and CT['equiv_0.005'].all())

LR = pd.read_csv('results_posthoc/lr_sensitivity.csv')
def _rng(lr, crit, col):
    v = LR[(LR.lr == lr) & (LR.criteria == crit)][col] * 100
    return round(v.min(), 1), round(v.max(), 1)
claim('results, table sens', 'learning rate 0.1: seven criteria C-LR 89.6-93.3 (90-93), P_QC 1.6-3.5; performance P_QC 47.6-48.0, C-LR/Q-A3 37.0-43.0. Learning rate 0.01: C-MLP 51.3-79.1 and 79.0-98.3; P_QC 0.5-11.6 and 1.2-15.0',
      str(LR[['lr', 'criteria', 'method', 'top_alternative', 'top_rank1_acceptability', 'P_QC']].round(4).values.tolist()), 'rounded percentages',
      _rng(0.1, 'all', 'top_rank1_acceptability') == (89.6, 93.3) and set(LR[(LR.lr == 0.1) & (LR.criteria == 'all')].top_alternative) == {'C-LR'}
      and _rng(0.1, 'all', 'P_QC') == (1.6, 3.5) and _rng(0.1, 'perf', 'P_QC') == (47.6, 48.0) and _rng(0.1, 'perf', 'top_rank1_acceptability') == (37.0, 43.0)
      and set(LR[(LR.lr == 0.1) & (LR.criteria == 'perf')].top_alternative) == {'C-LR', 'Q-A3'}
      and set(LR[LR.lr == 0.01].top_alternative) == {'C-MLP'} and _rng(0.01, 'all', 'top_rank1_acceptability') == (51.3, 79.1) and _rng(0.01, 'perf', 'top_rank1_acceptability') == (79.0, 98.3)
      and _rng(0.01, 'all', 'P_QC') == (0.5, 11.6) and _rng(0.01, 'perf', 'P_QC') == (1.2, 15.0))
# post hoc set 5
X5 = json.load(open('results_posthoc/posthoc_05.json'))
sing = [sr['all'][w][m]['P_QC'] for w in ('uniform', 'entropy_fixed') for m in M]
lrall = list(LR[LR.criteria == 'all'].P_QC)
TT = pd.read_csv('results_posthoc/training_time_cost.csv')
allc = p2n + sing + lrall + list(TT[TT.cost_weight == 'uniform'].P_QC)
claim('abstract, results, conclusions, statement', 'with cost included, P_QC at most 12.1% under every weight model and for a single retraining (max attained by single retraining)',
      f'max {max(allc):.4f} over {len(allc)} analyses; single retraining uniform max {max(sing):.4f}', 'max rounds to <= 12.1% and the single-retraining maximum rounds to 12.1%',
      round(100 * max(allc), 1) <= 12.1 and round(100 * max(sing), 1) == 12.1)
claim('abstract, results, checklist, statement', 'P_QC above 12.1% only when cost weight <= 5% (sweep: 41-52% at 0, up to 18% at 0.05, <= 5% from 0.10)',
      f'sweep max at 0.05 {pc.iloc[1].max():.4f}; from 0.10 {pc.iloc[2:].values.max():.4f}', 'sweep from 0.10 <= 0.05 and every cost-included analysis <= 12.1%',
      pc.iloc[2:].values.max() <= 0.05 and round(100 * max(allc), 1) <= 12.1 and round(100 * pc.iloc[1].max()) == 18)
nf = X5['near_first']
gaps = [v['auc_gap_when_not_first_max'] for t in nf for w in nf[t] for v in nf[t][w].values() if v['auc_gap_when_not_first_max'] is not None]
nfall = [v['near_first'] for t in nf for w in nf[t] for v in nf[t][w].values()]
claim('abstract, results, conclusions', 'under the weights examined (fixed entropy, uniform; recomputed below), the AUC shortfall of the point winner was at most 0.0032 (within 0.005)',
      f'max shortfall {max(gaps):.5f}; near-first min {min(nfall)}', 'max rounds to 0.0032 and near-first = 1 everywhere', round(max(gaps), 4) == 0.0032 and min(nfall) == 1.0)
SS = pd.read_csv('results_posthoc/splits_subsampling_summary.csv')
def rr(k, col): v = SS[SS.n_splits == k][col] * 100; return round(v.min()), round(v.max())
claim('results, checklist', 'subsampling: 10 splits mean 37-44%, SD 9-14 points; 5 splits 43-48%; 15 splits 34-40%; MC error 1.5 points',
      f"10: {rr(10, 'P_QC_mean')} sd {rr(10, 'P_QC_sd')}; 5: {rr(5, 'P_QC_mean')}; 15: {rr(15, 'P_QC_mean')}; mc {X5['mc_sd_1000_at_0.35']:.4f}", 'rounded as stated',
      rr(10, 'P_QC_mean') == (37, 44) and rr(10, 'P_QC_sd') == (9, 14) and rr(5, 'P_QC_mean') == (43, 48) and rr(15, 'P_QC_mean') == (34, 40) and round(100 * X5['mc_sd_1000_at_0.35'], 1) == 1.5)
RP = X5['replicates_topsis_all']
claim('results, table vshares', '20 replicate designs: weight share 0.38-0.77, four outside the first interval; retraining 0.05-0.29',
      f"{RP['weights_min']:.3f}-{RP['weights_max']:.3f}, outside {RP['weights_outside_first_interval']}; retraining {RP['retraining_min']:.3f}-{RP['retraining_max']:.3f}", 'rounded as stated',
      round(RP['weights_min'], 2) == 0.38 and round(RP['weights_max'], 2) == 0.77 and RP['weights_outside_first_interval'] == 4 and round(RP['retraining_min'], 2) == 0.05 and round(RP['retraining_max'], 2) == 0.29)
ts = X5['training_time_seconds']
cl = [ts[m] for m in ('C-LR', 'C-MLP', 'C-TR')]; qq = [ts[m] for m in M_ALLQ] if False else [ts[m] for m in ('Q-A1', 'Q-A3', 'Q-R3', 'Q-R3n', 'Q-ZZ')]
from decimal import Decimal, ROUND_HALF_UP
hu = lambda x: float(Decimal(repr(round(100 * float(x), 9))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))
tu = TT[TT.cost_weight == 'uniform'].P_QC; t5 = TT[TT.cost_weight == '0.05'].P_QC
claim('results', 'training time: classical 0.02-0.04 s, circuits 9-91 s; P_QC 3.3-5.2% uniform, 1.9-2.7% at weight 0.05',
      f'{min(cl):.2f}-{max(cl):.2f}; {min(qq):.1f}-{max(qq):.1f}; {hu(tu.min())}-{hu(tu.max())}; {hu(t5.min())}-{hu(t5.max())}', 'rounded half up as stated',
      round(min(cl), 2) == 0.02 and round(max(cl), 2) == 0.04 and round(min(qq)) == 9 and round(max(qq)) == 91
      and (hu(tu.min()), hu(tu.max())) == (3.3, 5.2) and (hu(t5.min()), hu(t5.max())) == (1.9, 2.7))
# post hoc set 6
h2 = lambda x: float(Decimal(repr(round(float(x), 9))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
X6 = json.load(open('results_posthoc/posthoc_06.json'))
FS = pd.read_csv('results_posthoc/cost_sweep_fine.csv'); fc = [c for c in FS.columns if c.startswith('P_QC_')]
hi = FS[FS.cost_weight >= 0.07][fc].values.max(); at6 = FS[FS.cost_weight == 0.06][fc].values.max()
from10 = max(FS[FS.cost_weight >= 0.10][fc].values.max(), pc.iloc[2:].values.max())
claim('abstract, results, conclusions, checklist, statement', 'fine sweep: P_QC <= 12.1% under all methods from cost weight 0.07 (max 8.4%), above 12.1% at 0.06; <= 5.0% from 0.10 in both sweeps; coarse sweep from 0.15 below 12.1%',
      f'max from 0.07: {hi:.4f}; at 0.06: {at6:.4f}; from 0.10: {from10:.4f}', 'as stated',
      round(100 * hi, 1) == 8.4 and at6 > 0.121 and hu(from10) == 5.0 and pc.iloc[3:].values.max() <= 0.121)
D2a = json.load(open('results_posthoc/posthoc_02.json'))
Sx = json.load(open('results/summary.json'))
diffs = []
for tag in ('perf', 'all'):
    smx = pd.read_csv(f'results/smaa_{tag}.csv')
    for m in M:
        pwx = D2a[f'decomp_{tag}']['retraining only (entropy weights)'][m]['point_winner']
        a0 = smx[(smx.method == m) & (smx.model == pwx)].rank1_acceptability.iloc[0]; p0 = Sx[f'{tag}|{m}']['P2_best_quantum_above_best_classical']
        v = X6['nested_seeds'][tag]['uniform'][m]; diffs += [abs(v['point_winner_first'] - a0), abs(v['P_QC'] - p0)]
claim('methods, results', 'nested seeds moved the protocol indices by at most four percentage points', f'max {max(diffs):.4f}', '< 0.04 (rounds to at most 4)', max(diffs) < 0.0405)
vcx = X6['auc_variance_components']
claim('methods', 'seed main effect at most 0.8% of AUC variance, split 51-98%', f"seed max {max(v['seed'] for v in vcx.values()):.4f}; split {min(v['split'] for v in vcx.values()):.4f}-{max(v['split'] for v in vcx.values()):.4f}",
      'rounded', round(100 * max(v['seed'] for v in vcx.values()), 1) <= 0.8 and round(100 * min(v['split'] for v in vcx.values())) == 51 and round(100 * max(v['split'] for v in vcx.values())) == 98)
PLx = pd.read_csv('results_posthoc/variance_shares_pooled.csv')
g = lambda t, m, o, c: PLx[(PLx.criteria == t) & (PLx.method == m) & (PLx.outcome == o)][c].iloc[0]
claim('results', 'pooled: weights share TOPSIS 0.55 (0.38-0.78), PROMETHEE 0.78, VIKOR 0.81; interaction of P_QC 0.63-0.70; perf TOPSIS retraining 0.55 largest',
      f"{g('all','TOPSIS','rank_of_point_winner','weights'):.3f} ({g('all','TOPSIS','rank_of_point_winner','weights_min'):.3f}-{g('all','TOPSIS','rank_of_point_winner','weights_max'):.3f}); {g('all','PROMETHEE II','rank_of_point_winner','weights'):.3f}; {g('all','VIKOR','rank_of_point_winner','weights'):.3f}",
      'rounded half up', h2(g('all','TOPSIS','rank_of_point_winner','weights')) == 0.55 and h2(g('all','TOPSIS','rank_of_point_winner','weights_min')) == 0.38
      and h2(g('all','TOPSIS','rank_of_point_winner','weights_max')) == 0.78 and h2(g('all','PROMETHEE II','rank_of_point_winner','weights')) == 0.78
      and h2(g('all','VIKOR','rank_of_point_winner','weights')) == 0.81
      and (h2(min(g('all', m, 'P_QC_indicator', 'interaction') for m in M)), h2(max(g('all', m, 'P_QC_indicator', 'interaction') for m in M))) == (0.63, 0.70)
      and h2(g('perf','TOPSIS','rank_of_point_winner','retraining')) == 0.55
      and all(g('all', m, 'rank_of_point_winner', 'weights') > max(g('all', m, 'rank_of_point_winner', 'retraining'), g('all', m, 'rank_of_point_winner', 'interaction')) for m in M))
RCx = pd.read_csv('results_posthoc/recipe_factor_shares.csv'); rr_ = lambda t: RCx[(RCx.criteria == t) & (RCx.outcome == 'rank_of_point_winner')].recipe
RPx = pd.read_csv('results_posthoc/recipe_factor_replicates.csv').groupby(['criteria', 'method', 'outcome']).recipe.mean().reset_index(); rr_ = lambda t: RPx[(RPx.criteria == t) & (RPx.outcome == 'rank_of_point_winner')].recipe
claim('discussion, table status', 'recipe share of rank of point winner, means over ten designs: 0.18-0.29 (performance), 0.32-0.49 (seven)', f"{rr_('perf').min():.3f}-{rr_('perf').max():.3f}; {rr_('all').min():.3f}-{rr_('all').max():.3f}",
      'rounded half up', (h2(rr_('perf').min()), h2(rr_('perf').max())) == (0.18, 0.29) and (h2(rr_('all').min()), h2(rr_('all').max())) == (0.32, 0.49))
nfs = X6['near_first_single']['perf']['entropy_fixed']
claim('results', 'one retraining, performance criteria, fixed entropy weights: near-first 99-100%', str([v['near_first'] for v in nfs.values()]), 'rounds to 99-100', round(100 * min(v['near_first'] for v in nfs.values())) == 99)
RA = json.load(open('results_reanalysis/reanalysis_summary.json'))['R1']; rs = RA['rank_std']
pubo = ['ResUNet', 'U-Net', 'MultiResUNet', 'Attention U-Net', 'Dense UNet', 'RAUNet', 'Inception U-Net', 'U-Net GAN', 'UNet++', 'V-Net', 'DUNet', 'W-Net', 'DeepLabV3+']
disc_pairs = [(a, b) for i_, a in enumerate(pubo) for b in pubo[i_ + 1:] if rs[a] > rs[b]]
claim('results', 'Kendall tau 0.95 from two swapped pairs: U-Net/ResUNet and Dense UNet/RAUNet', f'tau {RA["tau_std"]:.4f}; discordant {disc_pairs}', 'two discordant pairs as named',
      round(RA['tau_std'], 2) == 0.95 and sorted(disc_pairs) == sorted([('ResUNet', 'U-Net'), ('Dense UNet', 'RAUNet')]))
gu = [v['auc_gap_when_not_first_max'] for v in X5['near_first']['perf']['uniform'].values()]
claim('results', 'uniform weights: largest AUC shortfall 0.0027', f'{max(gu):.5f}', 'rounds to 0.0027', round(max(gu), 4) == 0.0027)
claim('results', 'perf VIKOR shares 0.32, 0.31, 0.36; PROMETHEE 0.35, 0.26, 0.40 (pooled)',
      str([round(g('perf', m, 'rank_of_point_winner', c), 3) for m in ('VIKOR', 'PROMETHEE II') for c in ('retraining', 'weights', 'interaction')]), 'rounded half up',
      [h2(g('perf', m, 'rank_of_point_winner', c)) for m in ('VIKOR', 'PROMETHEE II') for c in ('retraining', 'weights', 'interaction')] == [0.32, 0.31, 0.36, 0.35, 0.26, 0.40])
f0 = FS[FS.cost_weight == 0][fc].values
claim('checklist', 'fine sweep at cost weight 0: 43-52%', f'{f0.min():.4f}-{f0.max():.4f}', 'rounds to 43 and 52', round(100 * f0.min()) == 43 and round(100 * f0.max()) == 52)
# Additions of 4 December 2026
import numpy as _np
X7 = json.load(open('results_posthoc/posthoc_07.json'))
pr = lambda v: (round(100 * min(v)), round(100 * max(v)))
nbf = [X7['nb_inflated']['perf']['uniform'][m]['point_winner_first'] for m in M]; nbp = [X7['nb_inflated']['perf']['uniform'][m]['P_QC'] for m in M]
win_same = all(X7['nb_inflated'][t]['uniform'][m]['top'] == X7['nb_inflated'][t]['uniform'][m]['point_winner'] for t in ('perf', 'all') for m in M)
claim('methods, results, table decomp', 'NB factor sqrt(1 + 10 x 171/398) = 2.30; performance criteria: winner first 41-46%, P_QC 47-56%; winners unchanged; seven criteria 72-78%, P_QC 5-8%',
      f"factor {X7['nb_factor']:.4f}; {pr(nbf)}; {pr(nbp)}; seven {pr([X7['nb_inflated']['all']['uniform'][m]['point_winner_first'] for m in M])} {pr([X7['nb_inflated']['all']['uniform'][m]['P_QC'] for m in M])}",
      'rounds as stated; top = point winner everywhere',
      round(X7['nb_factor'], 2) == 2.30 and pr(nbf) == (41, 46) and pr(nbp) == (47, 56) and win_same
      and pr([X7['nb_inflated']['all']['uniform'][m]['point_winner_first'] for m in M]) == (72, 78) and pr([X7['nb_inflated']['all']['uniform'][m]['P_QC'] for m in M]) == (5, 8)
      and max(X7['nb_inflated']['all']['uniform'][m]['P_QC'] for m in M) <= 0.121)
SP = pd.read_csv('results_posthoc/splits_subsampling.csv'); s10 = SP[SP.n_splits == 10]
q = s10.groupby('method')[['P_QC', 'rank1_CMLP']].quantile([.05, .95])
pq = (q['P_QC'].min(), q['P_QC'].max()); cm = (q['rank1_CMLP'].min(), q['rank1_CMLP'].max())
sds = s10.groupby('method')[['P_QC', 'rank1_CMLP']].std()
claim('results, abstract', 'sets of ten splits: 5th-95th percentiles of P_QC 19-66%, of C-MLP rank-1 33-80%; SDs up to 14 points (abstract)',
      f'{pq[0]:.3f}-{pq[1]:.3f}; {cm[0]:.3f}-{cm[1]:.3f}; max SD {sds.values.max():.4f}', 'rounds as stated',
      (round(100 * pq[0]), round(100 * pq[1])) == (19, 66) and (round(100 * cm[0]), round(100 * cm[1])) == (33, 80) and round(100 * sds.values.max()) == 14)
import analysis as _A
_df = _A.load('runs'); _R, _ = _A.cube(_df); _i, _j = _A.ALL.index('Q-A3'), _A.ALL.index('C-MLP')
_d = (_R['auc'][_i] - _R['auc'][_j]).mean(1); _s = _d.std(ddof=1)
se10, fl = _s * _np.sqrt(1 / 10 + 171 / 398), _s * _np.sqrt(171 / 398)
claim('methods', 'planning: corrected SE of Q-A3 - C-MLP 0.00096 with ten splits, floor 0.00086, difference 0.00044', f'{se10:.6f}; {fl:.6f}; {abs(_d.mean()):.6f}', 'rounds as stated',
      round(se10, 5) == 0.00096 and round(fl, 5) == 0.00086 and round(abs(_d.mean()), 5) == 0.00044)
_sa = Sx
claim('results', 'seven criteria P_QC 1.8-3.5%', str([Sx[f'all|{m}']['P2_best_quantum_above_best_classical'] for m in M]), 'rounds to 1.8 and 3.5',
      (round(100 * min(Sx[f'all|{m}']['P2_best_quantum_above_best_classical'] for m in M), 1), round(100 * max(Sx[f'all|{m}']['P2_best_quantum_above_best_classical'] for m in M), 1)) == (1.8, 3.5))
# ---- additions of 4 December 2026 (r9)
X8 = json.load(open('results_posthoc/posthoc_08.json'))['standard_entropy']
se = lambda t, k: [X8[t][m][k] for m in M]
claim('results, table 5, status', 'standard entropy: performance C-MLP selection confidence 72-79% (recomputed and fixed), weight 0.85 on instability; seven C-LR 91-100% recomputed, 82-99% fixed, 0.46 on gate count',
      f"perf {se('perf','first_recomputed')} {se('perf','first_fixed')}; all {se('all','first_recomputed')} {se('all','first_fixed')}; w {X8['perf']['weights']['instab']}, {X8['all']['weights']['twoq']}", 'rounds as stated',
      all(X8['perf'][m]['point_winner'] == 'C-MLP' and X8['all'][m]['point_winner'] == 'C-LR' for m in M)
      and (round(100 * min(se('perf','first_recomputed') + se('perf','first_fixed'))), round(100 * max(se('perf','first_recomputed') + se('perf','first_fixed')))) == (72, 79)
      and (round(100 * min(se('all','first_recomputed') + se('all','first_fixed'))), round(100 * max(se('all','first_recomputed') + se('all','first_fixed')))) == (82, 100)
      and (round(100 * min(se('all','first_recomputed'))), round(100 * max(se('all','first_recomputed')))) == (91, 100)
      and (round(100 * min(se('all','first_fixed'))), round(100 * max(se('all','first_fixed')))) == (82, 99)
      and (round(100 * min(se('perf','first_recomputed'))), round(100 * max(se('perf','first_recomputed')))) == (72, 79)
      and round(X8['perf']['weights']['instab'], 2) == 0.85 and round(X8['all']['weights']['twoq'], 2) == 0.46)
FSx = pd.read_csv('results_posthoc/cost_sweep_fine.csv')
hv = {m: float(FSx.cost_weight[(FSx[f'P_QC_{m}'] < FSx[f'P_QC_{m}'].iloc[0] / 2).idxmax()]) for m in M}
claim('results, checklist, status', 'P_QC below half its value without cost once cost weight is 3% (TOPSIS) and 4% (VIKOR, PROMETHEE II)', str(hv), 'first grid point below half',
      hv == {'TOPSIS': 0.03, 'VIKOR': 0.04, 'PROMETHEE II': 0.04})
PA = json.load(open('results_pima/pima_analysis.json'))
pw = {m: PA['perf'][m]['point_winner'] for m in M}
sc = [PA['perf'][m]['a_retraining_entropy'][pw[m]] for m in M]; sr = [PA['perf'][m]['d_single_retraining'][pw[m]] for m in M]
aucs = {k: v['auc'] for k, v in PA['decision_matrix'].items()}
uw = [max(PA['all'][m]['b_retraining_uniform'].values()) for m in M]
claim('abstract, results, conclusions, statement, checklist, status', 'Pima: AUC 0.785 (DT) to 0.829 (LR); performance winner LR/RF/RF, selection confidence 35-38%, single retraining 24-26%; Brier weight 0.93; with times DT first in all draws, time weights > 0.99, LR most frequent under uniform 54-86%',
      f"{aucs}; {pw}; {sc}; {sr}; {PA['perf']['entropy_weights']}; {PA['all']['entropy_weights']}; {uw}", 'rounds as stated',
      min(aucs, key=aucs.get) == 'DT' and max(aucs, key=aucs.get) == 'LR' and (round(min(aucs.values()), 3), round(max(aucs.values()), 3)) == (0.785, 0.829)
      and pw == {'TOPSIS': 'LR', 'VIKOR': 'RF', 'PROMETHEE II': 'RF'} and (round(100 * min(sc)), round(100 * max(sc))) == (35, 38) and (round(100 * min(sr)), round(100 * max(sr))) == (24, 26)
      and round(PA['perf']['entropy_weights']['brier'], 2) == 0.93 and PA['all']['entropy_weights']['train_s'] + PA['all']['entropy_weights']['pred_ms_per_1000'] > 0.99
      and all(PA['all'][m]['point_winner'] == 'DT' and PA['all'][m]['a_retraining_entropy']['DT'] >= 0.995 for m in M)
      and all(max(PA['all'][m]['b_retraining_uniform'], key=PA['all'][m]['b_retraining_uniform'].get) == 'LR' for m in M) and (round(100 * min(uw)), round(100 * max(uw))) == (54, 86))
claim('results', 'seven criteria: weights share of the variance of the rank of the point winner 0.55-0.81', str([round(g('all', m, 'rank_of_point_winner', 'weights'), 3) for m in M]), 'rounded half up',
      (h2(min(g('all', m, 'rank_of_point_winner', 'weights') for m in M)), h2(max(g('all', m, 'rank_of_point_winner', 'weights') for m in M))) == (0.55, 0.81))
claim('status table', 'protocol: entropy-TOPSIS winner stays first, recomputed weights: performance C-MLP 62%, seven C-LR 100%', f"{S['perf|TOPSIS']['P3_point_rank1_stays_rank1']}, {S['all|TOPSIS']['P3_point_rank1_stays_rank1']}", 'rounds as stated',
      round(100 * S['perf|TOPSIS']['P3_point_rank1_stays_rank1']) == 62 and S['all|TOPSIS']['P3_point_rank1_stays_rank1'] == 1.0 and S['perf|TOPSIS']['point_rank1'] == 'C-MLP')

R9 = json.load(open('results_posthoc/posthoc_09.json'))
sb = R9['second_level_bootstrap']['perf']; vl = R9['value_loss_mavt_uniform']; cc = R9['clinical_criterion']
lo = [sb[m]['sel_conf_p5'] for m in M]; hi = [sb[m]['sel_conf_p95'] for m in M]
claim('results, conclusions', 'second-level bootstrap: 90% interval of the selection confidence from 3-5% to 89-98% (performance)', f'{lo} {hi}', 'rounds as stated',
      (round(100*min(lo)), round(100*max(lo)), round(100*min(hi)), round(100*max(hi))) == (3, 5, 89, 98))
wid = [100 * (h - l) for l, h in zip(lo, hi)]
claim('abstract', 'second-level 90% intervals at least 85 percentage points wide', str([round(w, 2) for w in wid]), 'min width >= 85',
      min(wid) >= 85)
SF = json.load(open('results_posthoc/shortfall_recomputed.json'))
sfv = [SF[m]['largest_shortfall'] for m in M]; sff = [SF[m]['first'] for m in M]
claim('results, table S3', 'entropy weights recomputed: shortfall at most 0.0025, near-first 100%, first 55-64%', f'{sfv} {sff}',
      'max shortfall rounds to 0.0025; near-first 1; first rounds to 55-64',
      round(max(sfv), 4) == 0.0025 and all(SF[m]['near_first'] == 1.0 for m in M) and (round(100 * min(sff)), round(100 * max(sff))) == (55, 64))
import analysis as _A
_df = _A.load('runs'); _R, _fx = _A.cube(_df); _auc = np.sort(_R['auc'].mean((1, 2)))[::-1]
_pm = pd.read_csv('results_pima/pima_runs.csv') if os.path.exists('results_pima/pima_runs.csv') else None
_sp = _pm.groupby('model')['auc'].mean() if _pm is not None else None
claim('results', 'Pima AUC spread more than 20 times that of the six leading models of the main study',
      f'Pima {(_sp.max() - _sp.min()):.4f}; main six {(_auc[0] - _auc[5]):.4f}', 'ratio > 20', (_sp.max() - _sp.min()) / (_auc[0] - _auc[5]) > 20)
mn = [vl['perf'][m]['mean'] for m in M]; p95 = [vl['perf'][m]['p95'] for m in M]; w1 = [vl['perf'][m]['near_first_001'] for m in M]
claim('abstract, results, discussion, checklist', 'value loss: mean 0.002-0.004, 95th percentile 0.011-0.016, within 0.01 in 84-94% of draws', f'{mn} {p95} {w1}', 'rounds as stated',
      (round(min(mn), 3), round(max(mn), 3), round(min(p95), 3), round(max(p95), 3), round(100*min(w1)), round(100*max(w1))) == (0.002, 0.004, 0.011, 0.016, 84, 94))
scc = [cc[m]['selection_confidence'] for m in M]
claim('results, status table', 'clinical criterion: winner C-MLP or Q-A3, selection confidence 52-69%', f'{scc}', 'rounds as stated',
      (round(100*min(scc)), round(100*max(scc))) == (52, 69) and {cc[m]['point_winner'] for m in M} <= {'C-MLP', 'Q-A3'})

# ---- additions of 5 December 2026 (simulation, dominance, reference levels)
SIMj = json.load(open('results_posthoc/simulation.json'))['scenarios']
cl = [SIMj['clear'][K][m]['theta_A'] for K in ('10', '20', '40') for m in M]
ti = [SIMj['tie'][K][m][k] for K in ('10', '20', '40') for m in M for k in ('theta_A', 'theta_B')]
b10 = [SIMj[sc]['10'][m]['bias'] for sc in SIMj for m in M]
pp10 = [SIMj[sc]['10'][m][k] for sc in SIMj for m in M for k in ('est_p5', 'est_p95')]
vt_tn = [SIMj[sc][K][m]['value_loss_true'] for sc in ('tie', 'near') for K in ('10', '20', '40') for m in M]
vt_cl = [SIMj['clear'][K][m]['value_loss_true'] for K in ('10', '20', '40') for m in M]
ve_tn = [SIMj[sc][K][m]['value_loss_est'] for sc in ('tie', 'near') for K in ('10', '20', '40') for m in M]
claim('results, conclusions, abstract, statement', 'simulation: clear theta_A 0.51-0.65; tie shares 0.26-0.35; K=10 bias -0.08 to +0.04, percentiles 0.06-0.84; true loss 0.007-0.017 (tie/near) vs 0.028-0.046 (clear); estimates 0.011-0.025 (tie/near), above truth',
      f'{min(cl):.3f}-{max(cl):.3f}; {min(ti):.3f}-{max(ti):.3f}; {min(b10):.3f}..{max(b10):.3f}; {min(pp10):.3f}-{max(pp10):.3f}; {min(vt_tn):.4f}-{max(vt_tn):.4f}; {min(vt_cl):.4f}-{max(vt_cl):.4f}; {min(ve_tn):.4f}-{max(ve_tn):.4f}',
      'rounds as stated; estimated > true for every tie/near cell',
      (round(min(cl), 2), round(max(cl), 2)) == (0.51, 0.65) and (round(min(ti), 2), round(max(ti), 2)) == (0.26, 0.35)
      and (round(min(b10), 2), round(max(b10), 2)) == (-0.08, 0.04) and (round(min(pp10), 2), round(max(pp10), 2)) == (0.06, 0.84)
      and (round(min(vt_tn), 3), round(max(vt_tn), 3)) == (0.007, 0.017) and (round(min(vt_cl), 3), round(max(vt_cl), 3)) == (0.028, 0.046)
      and (round(min(ve_tn), 3), round(max(ve_tn), 3)) == (0.011, 0.025) and min(e - t for e, t in zip(ve_tn, vt_tn)) > 0)
DOMj = json.load(open('results_posthoc/dominance.json'))
claim('results, table S13', 'dominated in 98% (Q-ZZ), 93% (C-TR) and 81% (Q-A1) of 2,000 resampled matrices; Q-ZZ and Q-A1 dominated on the mean matrix',
      str(DOMj['share_dominated']), 'rounds as stated',
      [round(100 * DOMj['share_dominated'][a]) for a in ('Q-ZZ', 'C-TR', 'Q-A1')] == [98, 93, 81] and DOMj['draws'] == 2000
      and DOMj['mean_matrix']['Q-ZZ'] and DOMj['mean_matrix']['Q-A1'])
VRj = json.load(open('results_posthoc/value_loss_reference.json'))
vr = [VRj[t][m]['mean'] for t in ('perf', 'all') for m in M]
claim('results, limitations', 'narrower MAVT reference levels: mean loss 0.003-0.007', str([round(v, 4) for v in vr]), 'rounds as stated',
      (round(min(vr), 3), round(max(vr), 3)) == (0.003, 0.007))


ball = [SIMj[sc][K][m]['bias'] for sc in SIMj for K in SIMj[sc] for m in M]
claim('abstract', 'simulation: average biases within 0.11 over all scenarios, budgets and methods', f'{min(ball):.3f}..{max(ball):.3f}', 'max |bias| rounds to 0.11', round(max(abs(b) for b in ball), 2) == 0.11)
ra = [D2['decomp_all']['retraining only (entropy weights)'][m]['point_winner_rank1'] for m in M]
claim('abstract, statement, conclusions', 'seven criteria, recomputed entropy weights: C-LR first in every draw under all three methods', str(ra), 'all equal 1', all(v == 1.0 for v in ra))

S2 = json.load(open('results_posthoc/simulation2.json')); S1 = json.load(open('results_posthoc/simulation.json'))['scenarios']
dth = max(abs(S2['part_a'][sc][m][t] - S1[sc]['10'][m][t]) for sc in S2['part_a'] for m in M for t in ('theta_A', 'theta_B'))
cov = [S2['part_b'][sc][md][m]['coverage'] for sc in S2['part_b'] for md in S2['part_b'][sc] for m in M]
wd = [S2['part_b'][sc][md][m]['mean_width'] for sc in S2['part_b'] for md in S2['part_b'][sc] for m in M]
bs = [S2['part_a'][sc][m]['bias'] for sc in S2['part_a'] for m in M]
okord = all(S2['part_a']['clear'][m]['value_loss_est'] > S2['part_a']['near'][m]['value_loss_est'] > S2['part_a']['tie'][m]['value_loss_est'] for m in M)
over = all(S2['part_a'][sc][m]['value_loss_est'] > S2['part_a'][sc][m]['value_loss_true'] for sc in ('tie', 'near') for m in M)
claim('results, table S15', 'correlated criteria: true selection confidences changed by at most 0.04; 90% second-level intervals covered the truth in 90-98%, widths 0.50-0.67; bias -0.09 to -0.01; loss order kept within method, ties overstated',
      f'{dth:.3f}; {min(cov)}-{max(cov)}; {min(wd):.3f}-{max(wd):.3f}; {min(bs):.3f}..{max(bs):.3f}', 'rounds as stated',
      dth <= 0.04 and (round(min(cov), 2), round(max(cov), 2)) == (0.90, 0.98) and (round(min(wd), 2), round(max(wd), 2)) == (0.50, 0.67)
      and (round(min(bs), 2), round(max(bs), 2)) == (-0.09, -0.01) and okord and over)
T = pd.DataFrame(rows)
T.to_csv('claim_table_jors.csv', index=False)
pd.set_option('display.width', 250, 'display.max_colwidth', 120)
print(T.to_string(index=False))
assert T.holds.all(), 'a claim does not hold'
print('ALL CLAIMS HOLD')
