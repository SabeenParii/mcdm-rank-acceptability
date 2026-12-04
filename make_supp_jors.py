"""Supplementary material of the JORS article: Tables S1 to S5 and Section S2, from the stored results."""
import json
import pandas as pd

o = []
from decimal import Decimal, ROUND_HALF_UP
f = lambda x, d=1: str(Decimal(repr(float(round(100 * float(x), 9)))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
# S1: sensitivity table (former Table 7), as a longtable
t = open('jors/tab_sens.tex').read()
body = t[t.index(r'\begin{tabular}'):t.index(r'\end{tabular}')]
rows = body[body.index(r'\midrule') + len(r'\midrule'):body.index(r'\bottomrule')]
cap = t[t.index(r'\caption{') + 9:t.index(r'}\label{tab:sens}')]
tr = pd.read_csv('results_posthoc/training_time_cost.csv')
u = tr[tr.cost_weight == 'uniform']
ttrow = (r"Performance and training time & Uniform & " + f"{f(u.P_QC.min())}--{f(u.P_QC.max())}" +
         r" & C-MLP, " + f"{f(u.top_rank1.min())}--{f(u.top_rank1.max())}" + r"\\" + "\n")
o += [r'\section*{S1. Sensitivity analyses}',
      r'Table~S1 lists every post hoc sensitivity analysis of the main text. Entropy-anchored Dirichlet weights kept $P_{QC}$ at or below 1.8\% when cost counted. MAVT with fixed reference levels named C-LR with seven criteria and C-MLP with the performance criteria, and removing Q-ZZ and Q-A1 left its order unchanged. For the three relative methods the set of alternatives mattered: without Q-ZZ, or without Q-ZZ and Q-A1, $P_{QC}$ rose to 3.7--9.5\%, and under VIKOR and PROMETHEE II the most frequent winner changed from C-LR to C-MLP in the second case. Rank-order-centroid weights from the stakeholder order named C-LR (TOPSIS, VIKOR) or C-MLP (PROMETHEE II) in 66--90\% of draws; ordinal stakeholder weights let C-LR and C-MLP share the first place; and the hierarchical model named C-LR in 82--85\%.',
      r'\begin{longtable}{p{3.6cm}p{4.6cm}cp{3.4cm}}',
      r'\caption{' + cap + r' The last row uses the training time in seconds as the only cost criterion (Table~S5).}\label{stab:sens}\\',
      r'\toprule Criteria & Weight model or setting & $P_{QC}$ (\%) & Most frequent winner\\\midrule\endfirsthead',
      r'\multicolumn{4}{l}{Table S1 (continued)}\\\toprule Criteria & Weight model or setting & $P_{QC}$ (\%) & Most frequent winner\\\midrule\endhead',
      rows.strip() + '\n' + ttrow + r'\bottomrule\end{longtable}']
# S2 near-first
r5 = json.load(open('results_posthoc/posthoc_05.json'))
o += [r'\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
      r'\caption{Near-first acceptability (post hoc): the share of crossed-bootstrap draws (10,000, ten splits) in which the point winner ranks first, and in which it ranks first or its resampled mean test AUC is at most 0.005 below that of the first-ranked alternative. Largest AUC shortfall: the largest amount by which the point winner trailed the first-ranked alternative in AUC when it was not first; a negative value means that the first-ranked alternative had the lower AUC. These draws are independent of those of Table 5 of the main text, so values differ by Monte Carlo error.}\label{stab:near}',
      r'\begin{tabular}{llllrrr}\toprule Criteria & Weights & Method & Point winner & First (\%) & Near-first (\%) & Largest AUC shortfall\\\midrule']
for tag, lab in (('all', 'Seven'), ('perf', 'Performance')):
    for w, wl in (('entropy_fixed', 'Entropy, fixed'), ('uniform', 'Uniform')):
        for k, v in r5['near_first'][tag][w].items():
            g = v['auc_gap_when_not_first_max']
            o.append(f"{lab} & {wl} & {k} & {v['point_winner']} & {f(v['first'])} & {f(v['near_first'])} & " + ('--' if g is None else f'{g:.4f}'.replace('-', '$-$')) + r'\\')
o += [r'\bottomrule\end{tabular}\end{table}']
# S3 splits
S = pd.read_csv('results_posthoc/splits_subsampling_summary.csv')
r3 = json.load(open('results_posthoc/posthoc_03.json'))['splits20']['perf']['smaa']
o += [r'\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
      r'\caption{Dependence on the number of splits (post hoc). From the 20 splits, 100 random sets of 5, 10 or 15 splits; in each set 1,000 crossed-bootstrap draws with uniform weights and the five performance criteria. Mean, standard deviation (SD) and 5th to 95th percentiles over the sets, in percent. The sets overlap, so the SDs are lower bounds; the Monte Carlo SD of one set is about 1.5 points. Last rows: all 20 splits, 10,000 draws.}\label{stab:splits}',
      r'\begin{tabular}{rlrrrrr}\toprule Splits & Method & $P_{QC}$ mean & SD & 5th--95th percentile & C-MLP first, mean & SD\\\midrule']
for _, x in S.iterrows():
    o.append(f"{int(x.n_splits)} & {x.method} & {f(x.P_QC_mean)} & {f(x.P_QC_sd)} & {f(x.P_QC_p5)}--{f(x.P_QC_p95)} & {f(x.CMLP_mean)} & {f(x.CMLP_sd)}" + r'\\')
for k, v in r3.items():
    o.append(f"20 & {k} & {f(v['P2'])} & -- & -- & {f(v['rank1']['C-MLP'])} & --" + r'\\')
o += [r'\bottomrule\end{tabular}\end{table}']
# S4 replicates
R = r5['replicates_topsis_all']
o += [r'\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
      r'\caption{Twenty replicate variance-share designs (post hoc): TOPSIS, seven criteria, rank of the point winner, 200 resampled matrices crossed with 200 uniform weight vectors each. A single design with bootstrap intervals gave 0.13 (0.07--0.22) for retraining and 0.59 (0.44--0.71) for the weights. Table~6 of the main text uses a second, independent set of 20 replicates for every method and outcome.}\label{stab:reps}',
      r'\begin{tabular}{lrrrr}\toprule Share & Minimum & Maximum & SD & Outside the interval of the first design\\\midrule',
      f"Retraining & {R['retraining_min']:.2f} & {R['retraining_max']:.2f} & {R['retraining_sd']:.2f} & -- " + r'\\',
      f"Weights & {R['weights_min']:.2f} & {R['weights_max']:.2f} & {R['weights_sd']:.2f} & {R['weights_outside_first_interval']} of 20" + r'\\',
      r'\bottomrule\end{tabular}\end{table}']
# S5 training time
tt = r5['training_time_seconds']
o += [r'\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
      r'\caption{Training time as a cost criterion (post hoc). Mean training time per run in seconds on one processor core (circuits simulated as state vectors): ' + ', '.join(f'{k} {v:.2f}' for k, v in tt.items()) +
      r'. The five performance criteria and the training time, resampled together; uniform weights (10,000 draws) or a fixed weight $c$ on training time with uniform weights within the performance group (2,000 draws). $P_{QC}$ and the rank-1 acceptability of the most frequent winner, in percent.}\label{stab:time}',
      r'\begin{tabular}{llrl}\toprule Weight on training time & Method & $P_{QC}$ & Most frequent winner\\\midrule']
for _, x in tr.iterrows():
    cw = 'Uniform' if x.cost_weight == 'uniform' else f'{float(x.cost_weight):.2f}'
    o.append(f"{cw} & {x.method} & {f(x.P_QC)} & {x.top}, {f(x.top_rank1)}" + r'\\')
o += [r'\bottomrule\end{tabular}\end{table}']
# S6 central weights and confidence factors, S7 variance components, S8 fine sweep
cf = json.load(open('results_posthoc/posthoc_01.json'))['confidence_factors']
sm = pd.read_csv('results/smaa_all.csv')
o += [r'\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
      r'\caption{Central weight vectors (mean weights in the draws in which the alternative ranks first; protocol analysis, seven criteria, uniform weights, 10,000 draws) and confidence factors (share of 2,000 resampled matrices in which the alternative ranks first under its central weights). Alternatives that ranked first in fewer than 0.5\% of draws are omitted.}\label{stab:cw}',
      r'\begin{tabular}{lllrrrrrrrr}\toprule Method & Alternative & Rank 1 (\%) & AUC & Bal.\ acc. & Brier & Params & Gates & Robust. & Instab. & Confidence\\\midrule']
for k in ('TOPSIS', 'VIKOR', 'PROMETHEE II'):
    for m in ('C-LR', 'C-MLP', 'Q-A3', 'Q-R3n'):
        r = sm[(sm.method == k) & (sm.model == m)].iloc[0]
        if r.rank1_acceptability < 0.005 or m not in cf[k]:
            continue
        o.append(f"{k} & {m} & {f(r.rank1_acceptability)} & " + ' & '.join(f'{r[c]:.2f}' for c in ('cw_auc', 'cw_bacc', 'cw_brier', 'cw_params', 'cw_twoq', 'cw_robust_drop', 'cw_instab')) + f" & {cf[k][m]:.2f}" + r'\\')
o += [r'\bottomrule\end{tabular}\end{table}']
vc = json.load(open('results_posthoc/posthoc_06.json'))['auc_variance_components']
o += [r'\begin{table}[!htbp]\centering\footnotesize',
      r'\caption{Variance components of test AUC from the 240 protocol runs (ten splits $\times$ three seeds per alternative; two-way analysis of variance without replication, negative components set to zero): shares of the split, the seed and the residual, which contains the split $\times$ seed interaction, with standard deviations.}\label{stab:vc}',
      r'\begin{tabular}{lrrrrrr}\toprule Alternative & Split (\%) & Seed (\%) & Residual (\%) & SD split & SD seed & SD residual\\\midrule']
for m, v in vc.items():
    o.append(f"{m} & {f(v['split'])} & {f(v['seed'])} & {f(v['split_x_seed'])} & {v['sd_split']:.4f} & {v['sd_seed']:.4f} & {v['sd_resid']:.4f}" + r'\\')
o += [r'\bottomrule\end{tabular}\end{table}']
fs = pd.read_csv('results_posthoc/cost_sweep_fine.csv')
o += [r'\begin{table}[!htbp]\centering\footnotesize',
      r'\caption{Cost sweep in steps of 0.01 (post hoc, sixth review): $P_{QC}$ in percent and the most frequent winner, seven criteria, 2,000 draws per row, weights uniform within the performance and the cost group, matrix resampled.}\label{stab:sweep}',
      r'\begin{tabular}{rrrrlll}\toprule Cost weight & TOPSIS & VIKOR & PROMETHEE II & Winner, TOPSIS & VIKOR & PROMETHEE II\\\midrule']
for _, x in fs.iterrows():
    o.append(f"{x.cost_weight:.2f} & {f(x['P_QC_TOPSIS'])} & {f(x['P_QC_VIKOR'])} & {f(x['P_QC_PROMETHEE II'])} & {x['top_TOPSIS']} & {x['top_VIKOR']} & {x['top_PROMETHEE II']}" + r'\\')
o += [r'\bottomrule\end{tabular}\end{table}']
o += [r'\section*{S3. Method details}',
      r'MAVT used linear value functions between fixed reference levels, clipped to $[0,1]$: AUC 0.90 (worst) to 1.00 (best), balanced accuracy 0.80 to 1.00, Brier score 0.15 to 0, parameters 60 to 0, two-qubit gates 30 to 0, robustness drop 0.03 to 0 and instability 0.03 to 0. The PROMETHEE II threshold, the range of a criterion over the alternatives, was recomputed from the resampled matrix in every draw; a criterion with zero range contributed no preference. In VIKOR, a criterion whose best and worst values coincided was given a range of one, so it contributed zero; when $S^-=S^*$ or $R^-=R^*$ the corresponding term of $Q_i$ was zero. Q-ZZ uses a ring of four qubits for both the $ZZ$ interactions and the CNOT gates of its two variational layers; each $ZZ$ interaction is a CNOT, a $z$ rotation and a CNOT, so the circuit has $2\times4\times2=16$ CNOT gates in the feature map and $2\times4=8$ in the variational layers.']
# S2 section: re-analysis details
rs = json.load(open('results_posthoc/reanalysis_sum.json')); cor = json.load(open('results_posthoc/posthoc_04_saikia_correlated.json'))
o += [r'\clearpage\section*{S2. Re-analysis of the published ranking}',
      r'The perturbations of the main text are independent between criteria and networks, because the published table gives no basis for their dependence. With Dirichlet weights centred on the standard entropy weights, ResUNet stayed first in ' +
      f"{f(rs['dirichlet_10']['ResUNet'],0)}\\%, {f(rs['dirichlet_30']['ResUNet'],0)}\\%, {f(rs['dirichlet_100']['ResUNet'],0)}\\% and {f(rs['dirichlet_1000']['ResUNet'],0)}\\% of draws" +
      r' for $\alpha=10$, 30, 100 and 1,000 (column sums). All networks were tested on the same 20 images, so their errors are likely to be positively correlated. With a common correlation $\rho$ between networks, criterion by criterion, ResUNet stayed first in ' +
      '; '.join(f"{f(v['sum'],1)}\\% (column sums) and {f(v['vector'],1)}\\% (vector) for $\\rho={k.split('=')[1]}$" for k, v in cor.items()) +
      r'. Independent perturbations therefore understate its stability under the computation that reproduced the published order. F-measure and Dice were identical in every row of the published table, so uniform weights give their common value twice the expected weight; merging them left ResUNet first in at most 2\% of draws.']
open('jors/supp_body.tex', 'w').write('\n\n'.join(o) + '\n')
print('ok')
