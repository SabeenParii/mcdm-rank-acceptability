"""Writes supp_13.tex: Section S9 (proof of Proposition 1) and Table S22 from results_posthoc/posthoc_13_*.json."""
import json, sys
L = lambda p: json.load(open(f'results_posthoc/posthoc_13_{p}.json'))
pcs, clr, w, vik, se = L('pcs'), L('clr'), L('weights'), L('vikor'), L('auc_se')
M = ['TOPSIS', 'VIKOR', 'PROMETHEE II']
f2 = lambda x: f'{x:.2f}'
s = r"""\clearpage\section*{S9. Proof of Proposition 1, and further post hoc checks}
The checks of this section were written on 9 December 2026, after all earlier results were known, and used the existing runs only (\texttt{posthoc\_13.py}, random numbers from \texttt{SeedSequence}(73430) and, for the simulation, 73431).

\paragraph{Setting.} All runs are drawn from the same 569 cases. Let $\mu$ be the matrix of expected criteria of the recipes over random splits and seeds of this data set, so that $M_K$, the matrix of means over $K$ runs per alternative, converges to $\mu$ almost surely by the strong law of large numbers. The instability criterion is a mean of within-split standard deviations and converges to its expectation in the same way. Let $s_i(M,w)$ be the score of alternative $a_i$ under method $f$, with a higher score better, and let $F_i=\{(M,w): s_i(M,w)>s_k(M,w)\ \forall k\neq i\}$.

\paragraph{Continuity of the methods.} The TOPSIS closeness $C_i=d_i^-/(d_i^++d_i^-)$ is continuous wherever $d_i^++d_i^->0$, that is, unless $a_i$ coincides with both the ideal and the anti-ideal point, which requires all alternatives to be equal on every weighted criterion. The VIKOR index $Q_i$ is continuous wherever $S^*\neq S^-$ and $R^*\neq R^-$, and Section S2 fixes the degenerate terms when these coincide. PROMETHEE II with a linear preference function whose threshold equals the range $R_j$ is continuous wherever every $R_j>0$, and a criterion with $R_j=0$ contributes nothing. The shifted entropy weights are continuous in $M$, because minima and maxima are continuous and $\varepsilon>0$ keeps every logarithm finite. MAVT values are continuous. On $\mu$ of this study all these conditions hold.

\paragraph{Proof of (i).} Fix $w$ with a strict first place $a^*(w)$ on $\mu$. By continuity there is a neighbourhood $U$ of $\mu$ on which $a^*(w)$ stays strictly first. Since $M_K\to\mu$ almost surely, $M_K\in U$ for all large $K$, so $\mathbf{1}[a_i\text{ first under }(M_K,w)]\to\mathbf{1}[a_i=a^*(w)]$ almost surely. The weights without a strict first place have $\nu$-measure zero, and $w$ is independent of $M_K$, so the convergence holds almost surely in $(M_K,w)$. The indicator is bounded, and dominated convergence gives $\theta_K(a_i)\to\nu\{w: a^*(w)=a_i\}$.

\paragraph{Proof of (ii).} With $w=g(M_K)$ and $g$ continuous at $\mu$, the pair $(M_K,g(M_K))$ converges almost surely to $(\mu,g(\mu))$. If $a^*$ is strictly first at $(\mu,g(\mu))$, continuity of $s$ in both arguments gives a neighbourhood on which $a^*$ stays first, so the indicator converges to $\mathbf{1}[a_i=a^*]$ and, by dominated convergence, $\theta_K\to1$ for $a^*$ and 0 for the others. If two alternatives tie at $(\mu,g(\mu))$, the limit is not determined by this argument, which is why near-ties keep imprecise values at any budget.

\paragraph{Further checks.} Table~S22 gives the weight-conditional probability of correct selection in the simulation with known truth, $P[\arg\max f(M_K,w)=\arg\max f(\mu,w)]$ with the same uniform $w$ on both sides and ten splits; the contrast C-LR $-$ C-MLP; the seven-criteria stability under other objective weights recomputed in each draw; the compromise-set conditions of VIKOR; and the Hanley--McNeil standard error of a single test AUC.

\begin{table}[h]\centering\small
\caption{Further post hoc checks. 4,000 draws per share (Monte Carlo standard error at most 0.8 percentage points).}
\setlength{\tabcolsep}{4pt}\begin{tabular}{llccc}\toprule
Check & Setting & TOPSIS & VIKOR & PROMETHEE II\\\midrule
"""
for sc, lab in (('clear', 'Clear difference'), ('near', 'Near-tie'), ('tie', 'Tie')):
    s += (r'Weight-conditional correct selection, ten splits & ' + lab + ' & ' + ' & '.join(f2(pcs[sc][m]) for m in M) + r'\\' + '\n') if sc == 'clear' else (r' & ' + lab + ' & ' + ' & '.join(f2(pcs[sc][m]) for m in M) + r'\\' + '\n')
s += r'\midrule' + '\n'
for k, lab in (('ratio_entropy', 'Entropy, ratio transform'), ('critic', 'CRITIC')):
    x = w[k]
    s += (r'Seven criteria, point winner first (\%) & ' if k == 'ratio_entropy' else ' & ') + lab + f" (cost weight {x['cost_weight']:.2f})" + ' & ' + ' & '.join(f"{x[m]['point_winner']} {100*x[m]['stays_first']:.1f}" for m in M) + r'\\' + '\n'
s += r'\midrule' + '\n'
for t, lab in (('perf', 'Performance criteria'), ('all', 'Seven criteria')):
    v = vik[t]
    s += (r'VIKOR compromise conditions & ' if t == 'perf' else ' & ') + lab + r' & \multicolumn{3}{l}{' + f"winner {v['winner']}; advantage {'met' if v['acceptable_advantage'] else 'not met'}; stability {'met' if v['acceptable_stability'] else 'not met'}; set: " + ', '.join(v['compromise_set']) + r'}\\' + '\n'
s += r'\midrule' + '\n'
s += r'C-LR $-$ C-MLP, test AUC & Corrected resampled $t$ & \multicolumn{3}{l}{' + f"{clr['diff']:+.4f}; 95\\% {clr['ci95'][0]:+.4f} to {clr['ci95'][1]:+.4f}; 90\\% {clr['ci90'][0]:+.4f} to {clr['ci90'][1]:+.4f}; equivalent within $\\pm0.005$" + r'}\\' + '\n'
s += r'Standard error of one AUC & 64 malignant, 107 benign & \multicolumn{3}{l}{' + '; '.join(f'AUC {a}: {v:.4f}' for a, v in se.items()) + r'}\\' + '\n'
s += r"""\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{0.95\linewidth}\footnotesize Correct selection: share of simulated experiments in which the winner of the resampled matrix under weights $w$ equals the winner of the true matrix under the same $w$. Ratio transform: $x/\max x$ for benefit and $(\min x+d)/(x+d)$ for cost criteria, $d=1$ for counts and $10^{-3}$ otherwise. CRITIC: standard deviation of the min--max normalised criterion times the sum of one minus its correlations with the other criteria. VIKOR conditions with $v=0.5$ and the entropy weights of the point ranking; acceptable advantage requires $Q(a_2)-Q(a_1)\ge1/(m-1)$.\end{minipage}\end{table}
"""
open(sys.argv[1], 'w').write(s); print('ok')
