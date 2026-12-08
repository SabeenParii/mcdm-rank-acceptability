"""Writes supp_11.tex (Supplementary Section S8) from the results of posthoc_11.py. Usage: python make_supp_11.py <outdir>"""
import json, sys
import pandas as pd
out = sys.argv[1]
mg = pd.read_csv('results_posthoc/posthoc_11_margin.csv'); mj = json.load(open('results_posthoc/posthoc_11_margin.json'))
mv = json.load(open('results_posthoc/posthoc_11_mavt.json'))
pr = json.load(open('results_posthoc/posthoc_11_prom.json'))
sm = json.load(open('results_posthoc/posthoc_11_sim.json'))
yn = lambda b: 'yes' if b else 'no'
L = [r"\clearpage\section*{S8. Margins, reference levels, preference functions and the bootstrap of a first place (post hoc)}",
     r"The analyses of this section were written on 9 December 2026, after all earlier results were known (\texttt{posthoc\_11.py}). They used the existing runs only.",
     "",
     r"\begin{table}[h]\centering\small",
     r"\caption{Equivalence of the four AUC contrasts at three margins (post hoc). Difference and 90\% interval from the corrected resampled $t$-test. One test split holds NPOS malignant and NNEG benign cases, or NPAIRS pairs, and a margin of 0.005 corresponds to about NMIS misordered pairs.}".replace('NPOS',str(mj['n_pos'])).replace('NNEG',str(mj['n_neg'])).replace('NPAIRS',f"{mj['pairs']:,}").replace('NMIS',str(round(mj['pairs_per_0005']))),
     r"\begin{tabular}{lrrccc}\toprule",
     r"Contrast & Difference & 90\% interval & $\pm0.0025$ & $\pm0.005$ & $\pm0.01$\\\midrule"]
for _, r in mg.iterrows():
    L.append(f"{r['contrast']} & {r['diff']:+.4f} & {r['ci90_lo']:+.4f} to {r['ci90_hi']:+.4f} & {yn(r['equiv_0.0025'])} & {yn(r['equiv_0.005'])} & {yn(r['equiv_0.01'])}\\\\")
L += [r"\bottomrule\end{tabular}\end{table}", "",
      r"\begin{table}[h]\centering\small",
      r"\caption{Mean value loss of the point winner over a grid of MAVT reference levels, performance criteria (post hoc). The worst levels were varied over AUC 0.85, 0.90, 0.95; balanced accuracy 0.75, 0.80, 0.90; Brier score 0.10, 0.15, 0.20; and instability 0.02, 0.03, 0.05, with the best levels as in Section S2 (NG grid points, 3,000 crossed-bootstrap draws with uniform weights each).}".replace('NG',str(mv['grid_points'])),
      r"\begin{tabular}{llccc}\toprule", r"Method & Point winner & Minimum & Median & Maximum\\\midrule"]
for k in ('TOPSIS', 'VIKOR', 'PROMETHEE II'):
    L.append(f"{k} & {mv['winners'][k]} & {mv[k]['min']:.4f} & {mv[k]['median']:.4f} & {mv[k]['max']:.4f}\\\\")
L += [r"\bottomrule\end{tabular}\end{table}", "",
      r"\begin{table}[h]\centering\small",
      r"\caption{PROMETHEE II with a linear preference function (protocol) and with a V-shape preference function with indifference threshold $q$ and preference threshold $p$, both as shares of the range of the criterion (post hoc). Selection confidence with entropy weights recomputed and rank-1 acceptability under uniform weights, 5,000 crossed-bootstrap draws.}",
      r"\begin{tabular}{llcccc}\toprule", r"Criteria & Preference function & Point winner & Selection confidence & \multicolumn{2}{c}{Rank-1 acceptability}\\", r" & & & & Q-A3 & C-MLP\\\midrule"]
names = {'PROMETHEE II (linear)': 'Linear', 'PROMETHEE II (V-shape, q=0.1, p=0.5)': 'V-shape, $q=0.1$, $p=0.5$', 'PROMETHEE II (V-shape, q=0.05, p=0.3)': 'V-shape, $q=0.05$, $p=0.3$'}
for tag, lab in (('perf', 'Performance'), ('all', 'Seven')):
    for k, v in pr[tag].items():
        L.append(f"{lab} & {names[k]} & {v['point_winner']} & {100*v['selection_confidence']:.1f}\\% & {100*v['rank1']['Q-A3']:.1f}\\% & {100*v['rank1']['C-MLP']:.1f}\\%\\\\")
L += [r"\bottomrule\end{tabular}\end{table}", "",
      r"\begin{table}[h]\centering\footnotesize",
      r"\caption{Bootstrap of a first place in the simulation with known truth (post hoc; generator of Section S7, seed 73410). $\theta$: true selection confidence of C-MLP under uniform weights. For the usual $n$-out-of-$n$ bootstrap and for an $m$-out-of-$n$ bootstrap that resamples $m=K/2$ of the $K$ splits, the mean estimate, its 5th to 95th percentile over experiments and the root mean squared error against $\theta$. 100 experiments for $K\le20$ and 50 above, 1,000 draws each.}",
      r"\begin{tabular}{llrrcccccc}\toprule",
      r"Scenario & Method & $K$ & $\theta$ & \multicolumn{3}{c}{$n$-out-of-$n$} & \multicolumn{3}{c}{$m$-out-of-$n$}\\",
      r" & & & & Mean & 5th--95th & RMSE & Mean & 5th--95th & RMSE\\\midrule"]
for scen, lab in (('clear', 'Clear'), ('near', 'Near-tie'), ('tie', 'Tie')):
    for K in ('10', '20', '40', '80'):
        for k in ('TOPSIS', 'VIKOR', 'PROMETHEE II'):
            v = sm[scen][K][k]
            L.append(f"{lab} & {k} & {K} & {v['theta']:.2f} & {v['n_mean']:.2f} & {v['n_p5']:.2f}--{v['n_p95']:.2f} & {v['n_rmse']:.2f} & {v['m_mean']:.2f} & {v['m_p5']:.2f}--{v['m_p95']:.2f} & {v['m_rmse']:.2f}\\\\")
    L.append(r"\midrule" if scen != 'tie' else "")
L += [r"\bottomrule\end{tabular}\end{table}"]
open(f'{out}/supp_11.tex', 'w').write('\n'.join(L) + '\n')
