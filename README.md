# Rank acceptability of machine learning models under retraining and weight uncertainty

Protocol, code and per-run results for the manuscript "How stable are multicriteria rankings of machine learning models? Acceptability analysis under retraining and weight uncertainty" (Sabeen Parii et al.).

Five hybrid quantum classifiers and three classical controls of similar size were trained on the Wisconsin Diagnostic Breast Cancer data (10 splits x 3 seeds, 240 runs) and ranked by TOPSIS, VIKOR and PROMETHEE II under stochastic multicriteria acceptability analysis with a crossed bootstrap over splits and seeds. A published entropy TOPSIS ranking of 13 segmentation networks was re-analysed from its reported table.

## Order of events

The git history records the order of the work. Commit times are set by the author and can be rewritten, so the Zenodo release gives an independent time stamp of the archived state.

| Commit | Content |
|---|---|
| 2f35b03 | Protocol, before any run (`protocol.txt`) |
| d438b31 | Experiment code as run (`mq.py`) |
| 78f6a03 | Analysis code, before results (`analysis.py`) |
| 2c640c1, 7c2c15f | Amendment 1: re-analysis of a published ranking, before it was run |
| 484b8df | Amendment 2 and the transcribed published table |
| 0489a7a, 1e67059 | Re-analysis code and results |
| a1e8888 | Main analysis results of the 240 runs |
| 24133fe | Descriptive figures |
| later | Post hoc analyses requested in review, run files and figures of the manuscript |

## Files

| Path | Content |
|---|---|
| `protocol*.txt` | Protocol and two amendments |
| `mq.py` | Models, training and evaluation (numpy state-vector simulator) |
| `runs/` | One JSON file per run: metrics, test probabilities and trained weights |
| `analysis.py` | Prespecified analysis: decision matrix, SMAA, contrasts |
| `reanalysis.py`, `published/` | Re-analysis of the published ranking and its transcribed table |
| `review_extra.py`, `review_reanalysis_sum.py`, `review2_extra.py`, `check_corrected_ratio.py` | Post hoc sensitivity analyses |
| `exp_moresplits.py`, `runs_more/` | Post hoc: the eight alternatives trained on ten further splits (seeds 10 to 19), 240 runs |
| `review3_extra.py` | Post hoc: 20 splits, cost-weight sweep, weight models independent of entropy, fixed-weight retraining, variance-based shares, MAVT, finite shots, re-selected best-vs-best contrast (`results_review/review3_extra.json`, `cost_weight_sweep.csv`, `finite_shots.csv`) |
| `results*/` | Outputs of the scripts above |
| `figures_jors.py`, `figures_jors/` | Figures of the manuscript |
| `claim_check_jors.py`, `claim_table_jors.csv` | Every numerical claim of the abstract, contributions and conclusions checked against the results |

## Reproduce

Python 3.13 with numpy 2.5, scipy 1.18, pandas 3.0, scikit-learn 1.9 and matplotlib 3.11.

```
python mq.py 0 1                 # all 240 runs into runs/ (or split as: python mq.py PART NPARTS)
python analysis.py               # results/
python reanalysis.py             # results_reanalysis/
python review_extra.py           # results_review/review_extra.json, contrasts_corrected.csv
python review_reanalysis_sum.py  # results_review/reanalysis_sum.json
python review2_extra.py          # results_review/review2_extra.json
python exp_moresplits.py 0 1     # runs_more/ (about 2.5 CPU hours)
python review3_extra.py          # results_review/review3_extra.json and related files
python check_corrected_ratio.py
python figures_jors.py
python claim_check_jors.py       # prints ALL CLAIMS HOLD
```

The data are public and are loaded from scikit-learn; no data file is redistributed.

## Licence

Code under the MIT licence; results and figures under CC BY 4.0.
