"""Writes jors/supp_sim2.tex (Supplementary Table S15) from results_posthoc/simulation2.json."""
import json
r = json.load(open('results_posthoc/simulation2.json')); s1 = json.load(open('results_posthoc/simulation.json'))['scenarios']
M = ['TOPSIS', 'VIKOR', 'PROMETHEE II']; SC = [('clear', 'Clear'), ('tie', 'Tie'), ('near', 'Near')]
dth = max(max(abs(r['part_a'][s][m]['theta_A'] - s1[s]['10'][m]['theta_A']), abs(r['part_a'][s][m]['theta_B'] - s1[s]['10'][m]['theta_B'])) for s, _ in SC for m in M)
L = [r"\begin{table}[h]\centering\scriptsize",
     r"\caption{Simulation with correlated criteria and coverage of the second-level intervals (post hoc, ten splits). Correlated: $\theta_A$, $\theta_B$, estimate (mean, 5th to 95th percentile over 200 experiments) and value losses as in Table~S14, with the criteria correlated as in the main study. Coverage: share of 100 experiments whose 90\% second-level interval (100 outer resamples, 200 inner draws) contained the true $\theta_A$ of the same model; width: mean interval width.}\label{stab:sim2}",
     r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llccccccccc@{}}\toprule",
     r" & & \multicolumn{5}{c}{Correlated criteria} & \multicolumn{2}{c}{Coverage, independent} & \multicolumn{2}{c}{Coverage, correlated}\\\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
     r"Scenario & Method & $\theta_A$ & $\theta_B$ & Estimate of $\theta_A$ & Loss, true & Loss, est. & Coverage & Width & Coverage & Width\\\midrule"]
for s, lab in SC:
    for i, m in enumerate(M):
        a = r['part_a'][s][m]; bi = r['part_b'][s]['independent'][m]; bc = r['part_b'][s]['correlated'][m]
        L.append(f"{lab if i == 0 else ''} & {m} & {a['theta_A']:.2f} & {a['theta_B']:.2f} & {a['est_mean']:.2f} ({a['est_p5']:.2f}--{a['est_p95']:.2f}) & {a['value_loss_true']:.3f} & {a['value_loss_est']:.3f} & {bi['coverage']:.2f} & {bi['mean_width']:.2f} & {bc['coverage']:.2f} & {bc['mean_width']:.2f}\\\\")
    L.append(r"\midrule" if s != 'near' else r"\bottomrule")
L.append(r"\end{tabular}\end{table}")
open('jors/supp_sim2.tex', 'w').write("\n".join(L) + "\n")
print('max theta change', round(dth, 4))
