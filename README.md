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
| `review4_extra.py`, `review4_extra_lib.py` | Post hoc: single-retraining acceptability, variance shares by analysis of variance, corrected test with two ratios, correlated perturbations of the published ranking |
| `posthoc_lr_plan.txt`, `exp_lr.py`, `runs_lr/`, `analysis_lr.py` | Post hoc: the 240 runs repeated with learning rates 0.01 and 0.1 (480 runs), plan written before the runs (`results_review/lr_sensitivity.csv`) |
| `review5_extra.py` | Post hoc: near-first acceptability, dependence on the number of splits, 20 replicate variance-share designs, training time as a cost criterion (`results_review/review5_extra.json`, `splits_subsampling*.csv`, `training_time_cost.csv`) |
| `review6_extra.py`, `make_tables_r6.py` | Post hoc: fine cost sweep, variance components of test AUC, seeds nested within splits, inflated between-split variance, training recipe as a third factor, pooled variance shares, near-first index for one retraining; Tables 5 and 6 of the manuscript |
| `review7_nb.py`, `make_tables_r7.py` | Post hoc: between-split deviations inflated by the Nadeau-Bengio factor for a mean over ten splits, sqrt(1 + 10 x 171/398) = 2.30, which replaces the single-split factor 1.20 of `review6_extra.py`, item 4; Table 5 of the manuscript |
| `posthoc_pima_plan.txt`, `pima_runs.py`, `pima_analysis.py`, `make_tab_pima.py`, `data_pima/`, `results_pima/` | Post hoc second application: eight scikit-learn classifiers on the Pima Indians Diabetes data (10 splits x 3 seeds, 240 runs), plan committed before the runs; Section 4.5, Table 7 and supplementary Section S4. The CSV is a public copy (jbrownlee/Datasets), SHA-256 in the plan |
| `review8_extra.py`, `make_tables_r9.py` | Post hoc: standard entropy weights and ten replicates of the recipe factor (`results_review/review8_extra.json`, `recipe_factor_replicates*.csv`); Table 6 |
| `review9_extra.py` | Post hoc (5 December 2026): second-level bootstrap of the acceptability indices, value loss of the point winner in MAVT units, sensitivity at 95% specificity as a criterion (`results_review/review9_extra.json`); Supplementary Table S11 |
| `make_supp_jors.py` | Tables S1 to S5 and Section S2 of the supplementary material |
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
python review4_extra.py          # results_review/review4_extra.json and related files
python exp_lr.py 0 1             # runs_lr/ (about 5 CPU hours)
python analysis_lr.py            # results_review/lr_sensitivity.csv
python review5_extra.py          # results_review/review5_extra.json and related files
python review6_extra.py          # results_review/review6_extra.json and related files
python review7_nb.py             # results_review/review7_nb.json
python make_tables_r7.py         # Tables 5 and 6
python pima_runs.py              # results_pima/pima_runs.csv (minutes on a CPU)
python pima_analysis.py          # results_pima/pima_analysis.json
python make_tab_pima.py          # jors/tab_pima.tex
python review8_extra.py          # results_review/review8_extra.json and recipe_factor_replicates*.csv
python review9_extra.py          # results_review/review9_extra.json
python make_tables_r9.py         # Tables 5 and 6 of the final article
python make_supp_jors.py         # base supplementary tables; jors/supp_body.tex holds the final, edited version
python figures_jors.py
python claim_check_jors.py       # prints ALL CLAIMS HOLD
```

The breast cancer data are public and are loaded from scikit-learn. The public Pima Indians Diabetes data are included in `data_pima/` for the second application.

Version 1.5.0 matches the submitted article.

## Licence

Code under the MIT licence; results and figures under CC BY 4.0.
