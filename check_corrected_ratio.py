"""Corrected resampled t test with the training size used for fitting (318 cases after the early-stopping holdout)
instead of the full training part (398). Reads results_posthoc/contrasts_corrected.csv and prints the 90% intervals."""
import numpy as np
import pandas as pd
from scipy import stats

C = pd.read_csv('results_posthoc/contrasts_corrected.csv')
f = np.sqrt((1 / 10 + 171 / 318) / (1 / 10 + 171 / 398))
q90 = stats.t.ppf(0.95, 9)
print(f'standard errors scaled by {f:.3f}')
for _, r in C.iterrows():
    se = r.se_corrected * f
    lo, hi = r['diff'] - q90 * se, r['diff'] + q90 * se
    print(f"{r.contrast:16s} diff {r['diff']:+.4f}  90% {lo:+.4f} to {hi:+.4f}  equivalent 0.01: {lo > -0.01 and hi < 0.01}  0.005: {lo > -0.005 and hi < 0.005}")
