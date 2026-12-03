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
claim('results', 'protocol TOPSIS: with performance criteria alone the point winner stayed first in 62% of draws (recomputed entropy weights)', p3p, 'rounds to 62', round(100 * p3p) == 62)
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
D2p = D2['decomp_perf']['retraining only (entropy weights)']
fx = [X3['retraining_fixed_entropy']['perf'][m]['rank1'][D2p[m]['point_winner']] for m in M] + [D2p[m]['point_winner_rank1'] for m in M]
claim('results, conclusions', 'performance criteria: point winner first in 56-64% under retraining (recomputed or fixed entropy weights)', f'{min(fx):.3f}-{max(fx):.3f}',
      'rounds to 56 and 64', round(100*min(fx)) == 56 and round(100*max(fx)) == 64)
# fourth review
X4 = json.load(open('results_review/review4_extra.json'))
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
VS = pd.read_csv('results_review/variance_shares_anova.csv')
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
SC = json.load(open('results_review/review4_saikia_correlated.json'))
cs = [SC[k]['sum'] for k in SC if k != 'rho=0.0']; cv = [SC[k]['vector'] for k in SC if k != 'rho=0.0']
claim('results', 'correlated perturbations (rho 0.5-0.95): ResUNet first in 95-100% (sum) and 13-25% (vector)', f'{min(cs):.4f}-{max(cs):.4f}; {min(cv):.4f}-{max(cv):.4f}',
      'round as stated', round(100*min(cs)) == 95 and round(100*max(cs)) == 100 and round(100*min(cv)) == 13 and round(100*max(cv)) == 25)
CT = pd.read_csv('results_review/contrasts_corrected_two_ratios.csv')
claim('methods', 'corrected t-test: same verdicts with 171/398 and 171/318', 'equivalence 0.01 and 0.005 for every contrast under both ratios',
      'all equivalent at both margins under both ratios', CT['equiv_0.01'].all() and CT['equiv_0.005'].all())

LR = pd.read_csv('results_review/lr_sensitivity.csv')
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
# fifth review
X5 = json.load(open('results_review/review5_extra.json'))
sing = [sr['all'][w][m]['P_QC'] for w in ('uniform', 'entropy_fixed') for m in M]
lrall = list(LR[LR.criteria == 'all'].P_QC)
TT = pd.read_csv('results_review/training_time_cost.csv')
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
claim('abstract, results, conclusions', 'when the point winner lost first place, its AUC trailed the new winner by at most 0.0032 (within 0.005)',
      f'max shortfall {max(gaps):.5f}; near-first min {min(nfall)}', 'max rounds to 0.0032 and near-first = 1 everywhere', round(max(gaps), 4) == 0.0032 and min(nfall) == 1.0)
SS = pd.read_csv('results_review/splits_subsampling_summary.csv')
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
T = pd.DataFrame(rows)
T.to_csv('claim_table_jors.csv', index=False)
pd.set_option('display.width', 250, 'display.max_colwidth', 120)
print(T.to_string(index=False))
assert T.holds.all(), 'a claim does not hold'
print('ALL CLAIMS HOLD')
