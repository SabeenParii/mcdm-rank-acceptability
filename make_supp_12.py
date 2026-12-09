"""Writes supp_12.tex (Table S20) from results_posthoc/posthoc_12.json."""
import json, sys
d = json.load(open('results_posthoc/posthoc_12.json')); M = ['TOPSIS', 'VIKOR', 'PROMETHEE II']
f = lambda x: f'{100*x:.1f}'
L = [r'\begin{table}[h]\centering\small',
     r'\caption{Performance-dominant weights, the four criteria without instability and the loss on the scale of each method (post hoc, performance criteria, 4,000 draws each; Monte Carlo standard error of a share at most 0.8 percentage points). Shares in percent.}',
     r'\setlength{\tabcolsep}{4pt}\begin{tabular}{llccc}\toprule', r'Analysis & Quantity & TOPSIS & VIKOR & PROMETHEE II\\\midrule']
pd_ = d['performance_dominant']
L.append(r'Performance-dominant weights & Point winner & ' + ' & '.join(pd_[m]['point_winner'] for m in M) + r'\\')
L.append(r' & Point winner first (\%) & ' + ' & '.join(f(pd_[m]['point_winner_rank1']) for m in M) + r'\\')
L.append(r' & C-MLP first (\%) & ' + ' & '.join(f(pd_[m]['rank1']['C-MLP']) for m in M) + r'\\')
L.append(r' & Q-A3 first (\%) & ' + ' & '.join(f(pd_[m]['rank1']['Q-A3']) for m in M) + r'\\')
L.append(r' & Mean value loss & ' + ' & '.join(f"{pd_[m]['value_loss_mean']:.4f}" for m in M) + r'\\')
L.append(r' & Value loss within 0.01 (\%) & ' + ' & '.join(f(pd_[m]['value_loss_within_001']) for m in M) + r'\\\midrule')
for tag, lab in (('five_criteria', 'Five criteria (reference)'), ('four_criteria', 'Without instability')):
    x = d['instability_dropped'][tag]
    L.append(lab + ' & Point winner & ' + ' & '.join(x[m]['point_winner'] for m in M) + r'\\')
    L.append(r' & Selection confidence (\%) & ' + ' & '.join(f(x[m]['selection_confidence']) for m in M) + r'\\')
    L.append(r' & Single retraining (\%) & ' + ' & '.join(f(x[m]['single_retraining']) for m in M) + r'\\')
    L.append(r' & Mean value loss & ' + ' & '.join(f"{x[m]['value_loss_mean']:.4f}" for m in M) + r'\\')
    L.append(r' & Entropy weights & \multicolumn{3}{l}{' + ', '.join(f'{k.replace("_drop","")} {v:.2f}' for k, v in x['entropy_weights'].items()) + r'}\\\midrule')
o = d['own_scale']
L.append(r'Scale of each method & Mean shortfall of the point winner & ' + ' & '.join(f"{o[m]['raw_mean']:.4f}" for m in M) + r'\\')
L.append(r' & As a share of the score range, mean (\%) & ' + ' & '.join(f(o[m]['share_of_range_mean']) for m in M) + r'\\')
L.append(r' & As a share of the score range, 95th percentile (\%) & ' + ' & '.join(f(o[m]['share_of_range_p95']) for m in M) + r'\\')
L.append(r' & MAVT loss in AUC units & ' + ' & '.join(f"{o[m]['auc_equivalent']:.4f}" for m in M) + r'\\')
L.append(r' & Misordered pairs of 6,848 & ' + ' & '.join(f"{o[m]['pairs_equivalent']:.0f}" for m in M) + r'\\')
L += [r'\bottomrule\end{tabular}', r'\par\smallskip\begin{minipage}{0.95\linewidth}\footnotesize Performance-dominant weights put 0.8 uniformly on AUC, balanced accuracy and the Brier score and 0.2 on robustness and instability. Selection confidence recomputes the entropy weights in each draw; the single retraining uses one split and one seed per alternative with entropy weights fixed, as in Table 6 of the main text. The five-criteria rows repeat the protocol setting with new draws. Shortfall: score of the best alternative minus that of the point winner, with uniform weights (TOPSIS closeness and VIKOR $Q$ range from 0 to 1, the PROMETHEE II net flow from $-1$ to 1). AUC units: mean MAVT loss times the AUC reference range (0.10) divided by the mean AUC weight (0.20). The winners of TOPSIS and PROMETHEE II coincide, so their value losses are equal.\end{minipage}\end{table}']
s = (r'\paragraph{Weights, the instability criterion and the scale of the loss.} These analyses were written on 9 December 2026, after the analyses above, and used the existing runs only (\texttt{posthoc\_12.py}). Table~S20 gives the results.' + '\n\n' + '\n'.join(L) + '\n')
open(sys.argv[1], 'w').write(s); print('ok')
