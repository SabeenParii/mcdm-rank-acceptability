"""Table of the post hoc second application (results_pima/pima_analysis.json)."""
import json
X = json.load(open('results_pima/pima_analysis.json'))
M = ('TOPSIS', 'VIKOR', 'PROMETHEE II')
rows = []
for tag, lab in (('perf', 'Performance'), ('all', 'With times')):
    w = X[tag]['entropy_weights']
    for i, m in enumerate(M):
        r = X[tag][m]; pw = r['point_winner']
        b = r['b_retraining_uniform']; top = max(b, key=b.get); c = r['c_weights_only']; ctop = max(c, key=c.get)
        rows.append(f"{lab if i == 0 else ''} & {m} & {pw} & {100 * r['a_retraining_entropy'][pw]:.0f} & {100 * r['d_single_retraining'][pw]:.0f} & {top}, {100 * b[top]:.0f} & {ctop}, {100 * c[ctop]:.0f}\\\\")
    rows.append('\\midrule')
rows = rows[:-1]
cap = (r"\caption{Second application (post hoc): eight classical models on the Pima Indians diabetes data, 240 runs. "
       r"Point winner: standard entropy weights on the means over 30 runs. Selection confidence: share of 4,000 crossed-bootstrap draws, entropy weights recomputed in each, in which the point winner ranks first. "
       r"Single retraining: share of 4,000 draws of one split and one seed per model, entropy weights fixed. Uniform weights: most frequent winner and its rank-1 acceptability, retraining and weights varying; "
       r"weights only: the same with the means fixed. All values in percent. Standard entropy weights were 0.05, 0.01 and 0.93 on AUC, balanced accuracy and Brier score with the performance criteria, "
       r"and 0.48 and 0.52 on training and prediction time, with less than 0.002 on each performance criterion, with all five.}\label{tab:pima}")
t = ("\\begin{table}[t]\\centering\\footnotesize\n" + cap + "\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}llccccc@{}}\\toprule\n"
     "Criteria & Method & Point winner & Selection confidence & Single retraining & Uniform weights & Weights only\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open('jors/tab_pima.tex', 'w').write(t); print(t)
