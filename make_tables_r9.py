"""Tables 5 and 6 of the JORS manuscript (4 December 2026) from the stored results."""
import json
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
import analysis as A

M = list(A.METHODS)
hu = lambda x, d=0: Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
def rng(v, d=0, pct=True):
    v = [100 * x if pct else x for x in v]; a, b = hu(min(v), d), hu(max(v), d)
    return f'{a}' if a == b else f'{a}--{b}'
D2 = json.load(open('results_review/review2_extra.json')); X3 = json.load(open('results_review/review3_extra.json'))
X4 = json.load(open('results_review/review4_extra.json')); X5 = json.load(open('results_review/review5_extra.json'))
X6 = json.load(open('results_review/review6_extra.json')); X7 = json.load(open('results_review/review7_nb.json')); S = json.load(open('results/summary.json'))
rows = []
for tag, lab in (('perf', 'Performance only'), ('all', 'Seven criteria')):
    dec = D2[f'decomp_{tag}']
    pw = {m: dec['retraining only (entropy weights)'][m]['point_winner'] for m in M}
    sm = pd.read_csv(f'results/smaa_{tag}.csv')
    prot_first = [sm[(sm.method == m) & (sm.model == pw[m])].rank1_acceptability.iloc[0] for m in M]
    prot_p = [S[f'{tag}|{m}']['P2_best_quantum_above_best_classical'] for m in M]
    nf5 = X5['near_first'][tag]; nf6 = X6['near_first_single'][tag]
    r = [('\\multicolumn{4}{@{}l}{\\textit{' + lab + '; mean of 30 runs}}', None),
         ('Retraining only, entropy weights recomputed$^{a}$', ([dec['retraining only (entropy weights)'][m]['point_winner_rank1'] for m in M], None,
                                                              [dec['retraining only (entropy weights)'][m]['P2'] for m in M])),
         ('Retraining only, entropy weights fixed$^\\dagger$', ([X3['retraining_fixed_entropy'][tag][m]['rank1'][pw[m]] for m in M],
                                                              [nf5['entropy_fixed'][m]['near_first'] for m in M], [X3['retraining_fixed_entropy'][tag][m]['P2'] for m in M])),
         ('Weights only, fixed means, uniform weights$^\\dagger$', ([dec['weights only (fixed means, uniform)'][m]['point_winner_rank1'] for m in M], None,
                                                                  [dec['weights only (fixed means, uniform)'][m]['P2'] for m in M])),
         ('Both, uniform weights (protocol)', (prot_first, [nf5['uniform'][m]['near_first'] for m in M], prot_p)),
         ('Both, seeds nested within splits$^\\dagger$', ([X6['nested_seeds'][tag]['uniform'][m]['point_winner_first'] for m in M], None,
                                                         [X6['nested_seeds'][tag]['uniform'][m]['P_QC'] for m in M])),
         ('Both, between-split deviations $\\times2.30$$^\\dagger$', ([X7['nb_inflated'][tag]['uniform'][m]['point_winner_first'] for m in M], None,
                                                                      [X7['nb_inflated'][tag]['uniform'][m]['P_QC'] for m in M])),
         ('\\multicolumn{4}{@{}l}{\\textit{' + lab + '; one retraining}}', None),
         ('Retraining only, entropy weights fixed$^\\dagger$', ([X4['single_run'][tag]['entropy_fixed'][m]['point_winner_rank1'] for m in M],
                                                              [nf6['entropy_fixed'][m]['near_first'] for m in M], [X4['single_run'][tag]['entropy_fixed'][m]['P_QC'] for m in M])),
         ('Both, uniform weights$^\\dagger$', ([X4['single_run'][tag]['uniform'][m]['point_winner_rank1'] for m in M],
                                              [nf6['uniform'][m]['near_first'] for m in M], [X4['single_run'][tag]['uniform'][m]['P_QC'] for m in M]))]
    for name, v in r:
        if v is None:
            rows.append(name + '\\\\'); continue
        a, b, c = v
        rows.append(f"{name} & {rng(a)} & {rng(b) if b else '--'} & {rng(c)}\\\\")
    rows.append('\\midrule')
rows = rows[:-1]
cap = (r"\caption{Stability of the point winner under the two estimands, the mean of 30 runs and one retraining. Point winner first: share of resampled rankings (\%) in which the winner of the point ranking with entropy weights (performance criteria: C-MLP under TOPSIS and PROMETHEE II, Q-A3 under VIKOR; seven criteria: C-LR) ranks first. Near-first: share in which it ranks first or its AUC is at most 0.005 below that of the first-ranked alternative. $P_{QC}$: share in which the best quantum design ranks above the best classical control. Ranges span the three methods. 10,000 draws per cell, 4,000 for the rows with recomputed entropy weights and with fixed means; near-first values come from separate sets of 10,000 draws. $^{a}$Protocol outcome for TOPSIS. $^\dagger$Post hoc.}\label{tab:decomp}")
t = ("\\begin{table}[t]\\centering\\footnotesize\n" + cap + "\n\\begin{tabular}{@{}p{7.4cm}ccc@{}}\\toprule\nAnalysis & Point winner first (\\%) & Near-first (\\%) & $P_{QC}$ (\\%)\\\\\\midrule\n"
     + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open('jors/tab_decomp.tex', 'w').write(t)

# Table 6
PL = pd.read_csv('results_review/variance_shares_pooled.csv'); RP = pd.read_csv('results_review/recipe_factor_replicates.csv')
RC = RP.groupby(['criteria', 'method', 'outcome']).agg(recipe=('recipe', 'mean'), recipe_min=('recipe', 'min'), recipe_max=('recipe', 'max'), retraining=('retraining', 'mean'), weights=('weights', 'mean')).reset_index()
f2 = lambda x: f'{hu(x, 2)}'
out = []
for tag, lab in (('all', 'Seven criteria'), ('perf', 'Performance only')):
    first = True
    for m in M:
        for o, ol in (('rank_of_point_winner', 'Rank of point winner'), ('P_QC_indicator', '$P_{QC}$ indicator')):
            p = PL[(PL.criteria == tag) & (PL.method == m) & (PL.outcome == o)].iloc[0]
            q = RC[(RC.criteria == tag) & (RC.method == m) & (RC.outcome == o)].iloc[0]
            out.append(f"{lab if first else ''} & {m if o == 'rank_of_point_winner' else ''} & {ol} & {f2(p.retraining)} ({f2(p.retraining_min)}--{f2(p.retraining_max)}) & "
                       f"{f2(p.weights)} ({f2(p.weights_min)}--{f2(p.weights_max)}) & {f2(p.interaction)} & {f2(q.recipe)} ({f2(q.recipe_min)}--{f2(q.recipe_max)}) & {f2(q.retraining)} & {f2(q.weights)}\\\\")
            first = False
    out.append('\\midrule')
out = out[:-1]
cap6 = (r"\caption{First-order shares of the variance of two outcomes (post hoc$^\dagger$). Left: retraining and the weights, mean over 20 replicate designs of 200 resampled matrices crossed with 200 uniform weight vectors (analysis-of-variance estimator; minimum to maximum over the replicates in brackets); the interaction is the remainder. Right: the training recipe as a third factor, with learning rates 0.01, 0.05 and 0.1, 200 resampled matrices per rate and 200 weight vectors shared by the rates, mean over ten replicate designs (plug-in estimator; minimum to maximum of the recipe share in brackets); the remaining share is interaction. The right shares are fractions of a larger variance that includes the differences between learning rates, so they are smaller than the left ones; at the protocol rate alone the plug-in shares were close to the left panel (for example 0.15 and 0.57 for TOPSIS, seven criteria, rank of the point winner). The rates are fixed levels, so the recipe share describes this grid only. The outcomes are a rank (1 to 8) and a binary indicator, so the shares describe their variances and not a continuous score.}\label{tab:vshares}")
t6 = ("\\begin{table}[t]\\centering\\scriptsize\n" + cap6 + "\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{@{}lllcccccc@{}}\\toprule\n"
      " & & & \\multicolumn{3}{c}{Retraining and weights} & \\multicolumn{3}{c}{With the recipe}\\\\\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
      "Criteria & Method & Outcome & Retraining & Weights & Interaction & Recipe & Retraining & Weights\\\\\\midrule\n" + "\n".join(out) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open('jors/tab_vshares.tex', 'w').write(t6)
print('ok')
