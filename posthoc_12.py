"""Post hoc analyses of 9 December 2026, second set (not part of the protocol or its amendments; written after all
results were known). Existing runs only, performance criteria. Random numbers from SeedSequence(73420).
1. Performance-dominant weights: 0.8 of the weight on {AUC, balanced accuracy, Brier score} and 0.2 on {robustness,
   instability}, flat Dirichlet within each group. Rank-1 acceptability, share of draws in which each point winner
   ranks first, and its MAVT value loss with the weights of the draw.
2. Instability dropped: four performance criteria. Entropy point winners, selection confidence (entropy weights
   recomputed in each draw, matrix of means over the drawn splits and seeds), stability under a single retraining
   (one split, one seed per alternative, entropy weights fixed at their point values, as in posthoc_04.py) and MAVT
   value loss under uniform weights. The five-criteria single-retraining values are recomputed for comparison.
3. Loss on the scale of each method: in each draw with uniform weights, the score of the best alternative minus that
   of the point winner (TOPSIS closeness, VIKOR Q, PROMETHEE II net flow), raw and as a share of the score range.
4. MAVT value loss in AUC units: mean loss x (AUC reference range) / (mean AUC weight), and the corresponding number
   of misordered malignant and benign pairs in one test split (64 x 107 = 6,848)."""
import json, os, sys
import numpy as np
import analysis as A

rng = np.random.default_rng(np.random.SeedSequence(73420))
os.makedirs('results_posthoc', exist_ok=True)
ALL, BEN, CRIT = A.ALL, A.BENEFIT, A.CRIT
df = A.load('runs'); R, fx = A.cube(df)
S, I = R['auc'].shape[1:]
M0 = A.matrix(R, fx, np.arange(S), np.arange(I))
REF = {'auc': (0.90, 1.00), 'bacc': (0.80, 1.00), 'brier': (0.15, 0.0), 'robust_drop': (0.03, 0.0), 'instab': (0.03, 0.0)}
def V(M, cols): return np.column_stack([np.clip((M[:, k] - REF[CRIT[c]][0]) / (REF[CRIT[c]][1] - REF[CRIT[c]][0]), 0, 1)
                                        for k, c in enumerate(cols)])
def winners(cols):
    ben = BEN[cols]; w0 = A.entropy_w(M0[:, cols], ben)
    return w0, {k: int(A.ranks(f(M0[:, cols], w0, ben)).argmin()) for k, f in A.METHODS.items()}
def resampled(cols): return A.matrix(R, fx, rng.integers(0, S, S), rng.integers(0, I, I))[:, cols]
def single(cols):
    si, seeds = rng.integers(0, S), rng.integers(0, I, len(ALL)); a = np.arange(len(ALL))
    v = {m: R[m][a, si, seeds] for m in ('auc', 'bacc', 'brier', 'robust_drop')}
    return np.column_stack([v['auc'], v['bacc'], v['brier'], fx['params'], fx['twoq'], v['robust_drop'], M0[:, 6]])[:, cols]
B = 4000; out = {}
P5 = A.PERF; P4 = [0, 1, 2, 5]

# 1. performance-dominant weights
w0, win = winners(P5); ben = BEN[P5]
acc = {k: np.zeros(len(ALL)) for k in A.METHODS}; loss = {k: [] for k in A.METHODS}
for _ in range(B):
    Mb = resampled(P5)
    w = np.concatenate([0.8 * rng.dirichlet(np.ones(3)), 0.2 * rng.dirichlet(np.ones(2))])
    v = V(Mb, P5) @ w
    for k, f in A.METHODS.items():
        acc[k][A.ranks(f(Mb, w, ben)).argmin()] += 1; loss[k].append(v.max() - v[win[k]])
out['performance_dominant'] = {k: dict(point_winner=ALL[win[k]], point_winner_rank1=acc[k][win[k]] / B,
                                       rank1=dict(zip(ALL, (acc[k] / B).round(4).tolist())),
                                       value_loss_mean=float(np.mean(loss[k])),
                                       value_loss_within_001=float(np.mean(np.array(loss[k]) <= 0.01))) for k in A.METHODS}

# 2. instability dropped
res = {}
for tag, cols in (('four_criteria', P4), ('five_criteria', P5)):
    w0, win = winners(cols); ben = BEN[cols]
    sel = {k: 0 for k in A.METHODS}; one = {k: 0 for k in A.METHODS}; loss = {k: [] for k in A.METHODS}
    for _ in range(B):
        Mb = resampled(cols); we = A.entropy_w(Mb, ben); wu = rng.dirichlet(np.ones(len(cols)))
        Ms = single(cols); v = V(Mb, cols) @ wu
        for k, f in A.METHODS.items():
            sel[k] += A.ranks(f(Mb, we, ben)).argmin() == win[k]
            one[k] += A.ranks(f(Ms, w0, ben)).argmin() == win[k]
            loss[k].append(v.max() - v[win[k]])
    res[tag] = dict(entropy_weights=dict(zip([CRIT[c] for c in cols], np.round(w0, 4).tolist())),
                    **{k: dict(point_winner=ALL[win[k]], selection_confidence=sel[k] / B, single_retraining=one[k] / B,
                               value_loss_mean=float(np.mean(loss[k]))) for k in A.METHODS})
out['instability_dropped'] = res

# 3. own scale and 4. AUC units
w0, win = winners(P5); ben = BEN[P5]
raw = {k: [] for k in A.METHODS}; rel = {k: [] for k in A.METHODS}; vl = {k: [] for k in A.METHODS}; wa = []
for _ in range(B):
    Mb = resampled(P5); w = rng.dirichlet(np.ones(5)); wa.append(w[0]); v = V(Mb, P5) @ w
    for k, f in A.METHODS.items():
        s = f(Mb, w, ben)
        raw[k].append(s.max() - s[win[k]]); rel[k].append((s.max() - s[win[k]]) / (np.ptp(s) + 1e-300))
        vl[k].append(v.max() - v[win[k]])
auc_range = REF['auc'][1] - REF['auc'][0]
out['own_scale'] = {k: dict(point_winner=ALL[win[k]], raw_mean=float(np.mean(raw[k])), share_of_range_mean=float(np.mean(rel[k])),
                            share_of_range_p95=float(np.percentile(rel[k], 95)), value_loss_mean=float(np.mean(vl[k])),
                            auc_equivalent=float(np.mean(vl[k]) * auc_range / np.mean(wa)),
                            pairs_equivalent=float(np.mean(vl[k]) * auc_range / np.mean(wa) * 64 * 107)) for k in A.METHODS}
out['own_scale']['scale_ranges'] = 'TOPSIS closeness 0 to 1; VIKOR Q 0 to 1 (lower better); PROMETHEE II net flow -1 to 1'
out['mean_auc_weight'] = float(np.mean(wa))
json.dump(out, open('results_posthoc/posthoc_12.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
