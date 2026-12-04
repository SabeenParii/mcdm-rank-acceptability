"""Supplementary Tables S12-S14 and Section S7 (post hoc analyses of 5 December 2026) from results_posthoc/."""
import json

V9 = json.load(open('results_posthoc/posthoc_09.json'))['value_loss_mavt_uniform']
VR = json.load(open('results_posthoc/value_loss_reference.json'))
DOM = json.load(open('results_posthoc/dominance.json'))
SIM = json.load(open('results_posthoc/simulation.json'))
METH = ['TOPSIS', 'VIKOR', 'PROMETHEE II']
ALL = ['Q-A1', 'Q-A3', 'Q-R3', 'Q-R3n', 'Q-ZZ', 'C-LR', 'C-MLP', 'C-TR']
f3 = lambda x: f'{x:.3f}'
pc = lambda x: f'{100 * x:.0f}\\%'
L = []
# S12: reference levels
L.append(r"""\begin{table}[h]\centering\footnotesize
\caption{Value loss of the point winner under two sets of MAVT reference levels (post hoc). Main: AUC 0.90 to 1.00 and balanced accuracy 0.80 to 1.00, as in Section S2. Narrower: AUC 0.95 to 1.00 and balanced accuracy 0.90 to 1.00; other levels unchanged. Uniform weights, 10,000 draws. Mean; 95th percentile; share of draws with a loss above 0.01.}\label{stab:ref}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llccc@{}}\toprule
Criteria & Reference levels & TOPSIS & VIKOR & PROMETHEE II\\\midrule""")
for tag, name in (('perf', 'Performance'), ('all', 'Seven criteria')):
    for lab, src in (('Main', V9), ('Narrower', VR)):
        cells = [f"{f3(src[tag][m]['mean'])}; {f3(src[tag][m]['p95'])}; {pc(src[tag][m]['share_above_001'])}" for m in METH]
        L.append(f"{name if lab == 'Main' else ''} & {lab} & " + ' & '.join(cells) + r'\\')
L.append(r"\bottomrule\end{tabular}\end{table}" + '\n')
# S13: dominance
L.append(r"""\begin{table}[h]\centering\scriptsize
\caption{Pareto dominance under resampling, seven criteria (post hoc). An alternative is dominated when another is at least as good on every criterion and better on at least one. Mean matrix: dominated on the protocol decision matrix. Resampled: share of 2,000 matrices from the crossed bootstrap in which it is dominated (script \texttt{posthoc\_dominance.py}; random numbers from \texttt{SeedSequence}(73402), an arbitrary number).}\label{stab:dom}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l""" + 'c' * 8 + r"""@{}}\toprule
 & """ + ' & '.join(ALL) + r"""\\\midrule
Mean matrix & """ + ' & '.join('Yes' if DOM['mean_matrix'][a] else 'No' for a in ALL) + r"""\\
Resampled & """ + ' & '.join(pc(DOM['share_dominated'][a]) for a in ALL) + r"""\\\bottomrule
\end{tabular}\end{table}
""")
# S7: simulation
vc = SIM['variance_components']
L.append(r"""\clearpage\section*{S7. Simulation with known true performances (post hoc)}
{\sloppy The simulation followed a plan written on 5 December 2026, before it was run (\texttt{posthoc\_simulation\_plan.txt}; script \texttt{posthoc\_simulation.py}; random numbers from \texttt{SeedSequence}(73401), an arbitrary number). It uses no new training runs. For AUC, balanced accuracy and Brier score, the value of one run on split $s$ and seed $i$ was $\mu_{a,c}+u_{s,c}+v_{a,s,c}+e_{a,s,i,c}$ with independent normal terms. Their standard deviations were estimated from the 240 runs of the main study by the method of moments: """ +
 '; '.join(f"{n} {vc[k]['split']:.4f}, {vc[k]['alt_split']:.4f} and {vc[k]['seed']:.4f}" for k, n in (('auc', 'AUC'), ('bacc', 'balanced accuracy'), ('brier', 'Brier score'))) +
 r""" for the split, alternative-by-split and seed terms. The instability was computed from the simulated runs as in the protocol. The true means were those of the protocol decision matrix, changed for C-MLP (A) and Q-A3 (B): clear, A better by 0.010 AUC, 0.010 balanced accuracy and 0.005 Brier score; tie, identical means; near, A better by 0.002 AUC only. The criteria were AUC, balanced accuracy, Brier score and instability, with uniform Dirichlet weights; the robustness criterion was not simulated.\par}

The true selection confidence $\theta_K$ is the share of 4,000 independent simulated experiments with $K$ splits and three seeds, each with its own weight draw, in which an alternative ranks first. The estimate is the protocol crossed bootstrap (1,000 draws) applied to one simulated experiment, repeated over 200 experiments for $K=10$ and 50 for $K=20$ and 40. The true value loss uses the true means; the estimated one follows the main text. With uncertain weights, $\theta_K$ does not tend to 1 for the better alternative, because some weight vectors favour other alternatives; it tends to the share of weight vectors under which an alternative is truly best.
""")
L.append(r"""\begin{table}[h]\centering\scriptsize
\caption{Simulation with known truth (post hoc). $\theta_A$, $\theta_B$: true selection confidence of C-MLP and Q-A3. Estimate: mean, with 5th to 95th percentile over experiments, of the bootstrap estimate of $\theta_A$. Value loss: true and mean estimated, MAVT scale 0 to 1.}\label{stab:sim}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrlccccc@{}}\toprule
Scenario & $K$ & Method & $\theta_A$ & $\theta_B$ & Estimate of $\theta_A$ & Value loss, true & Value loss, estimated\\\midrule""")
for sc in ('clear', 'tie', 'near'):
    first = True
    for K in ('10', '20', '40'):
        for m in METH:
            r = SIM['scenarios'][sc][K][m]
            L.append(f"{sc.capitalize() if first else ''} & {K if m == 'TOPSIS' else ''} & {m} & {r['theta_A']:.2f} & {r['theta_B']:.2f} & "
                     f"{r['est_mean']:.2f} ({r['est_p5']:.2f}--{r['est_p95']:.2f}) & {f3(r['value_loss_true'])} & {f3(r['value_loss_est'])}" + r'\\')
            first = False
    L.append(r'\midrule' if sc != 'near' else r'\bottomrule')
L.append(r"\end{tabular}\end{table}")
open('jors/supp_r14.tex', 'w').write('\n'.join(L) + '\n')
print('written')
