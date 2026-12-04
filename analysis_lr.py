"""Post hoc learning-rate sensitivity (posthoc_lr_plan.txt): rank acceptability and P_QC for learning rates 0.01 and 0.1,
with the protocol analysis (crossed bootstrap of splits and seeds, uniform Dirichlet weights) and 4,000 draws.
Writes results_posthoc/lr_sensitivity.csv."""
import numpy as np
import pandas as pd
import analysis as A

D = 4000
df_all = A.load('runs_lr')
assert len(df_all) == 480, len(df_all)
rows = []
for lr, sq in zip((0.01, 0.1), np.random.SeedSequence(20261204).spawn(2)):
    df = df_all[df_all.lr == lr]
    R, fixed = A.cube(df)
    S, I = R['auc'].shape[1:]
    M0 = A.matrix(R, fixed, np.arange(S), np.arange(I))
    rng = np.random.default_rng(sq)
    for tag, cols in (('all', list(range(7))), ('perf', A.PERF)):
        ben = A.BENEFIT[cols]
        w0 = A.entropy_w(M0[:, cols], ben)
        point = {k: A.ranks(f(M0[:, cols], w0, ben)) for k, f in A.METHODS.items()}
        first = {k: np.zeros(len(A.ALL)) for k in A.METHODS}
        qwin = {k: 0 for k in A.METHODS}
        for _ in range(D):
            si, ii = rng.integers(0, S, S), rng.integers(0, I, I)
            Mb = A.matrix(R, fixed, si, ii)[:, cols]
            w = rng.dirichlet(np.ones(len(cols)))
            for k, f in A.METHODS.items():
                r = A.ranks(f(Mb, w, ben))
                first[k][r.argmin()] += 1
                qwin[k] += int(min(r[:len(A.QN)]) < min(r[len(A.QN):]))
        for k in A.METHODS:
            a = first[k] / D
            j = int(a.argmax())
            rows.append(dict(lr=lr, criteria=tag, method=k, point_winner_entropy=A.ALL[int(point[k].argmin())],
                             top_alternative=A.ALL[j], top_rank1_acceptability=a[j], P_QC=qwin[k] / D,
                             mean_auc_best=float(M0[:, 0].max()), mean_auc_best_model=A.ALL[int(M0[:, 0].argmax())],
                             **{f'rank1_{m}': a[i] for i, m in enumerate(A.ALL)}))
T = pd.DataFrame(rows); T.to_csv('results_posthoc/lr_sensitivity.csv', index=False)
pd.set_option('display.width', 220)
print(T[['lr', 'criteria', 'method', 'point_winner_entropy', 'top_alternative', 'top_rank1_acceptability', 'P_QC']].round(3).to_string(index=False))
