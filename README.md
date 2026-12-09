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
| later | Post hoc and exploratory analyses, run files and figures of the manuscript |

## Files

| Path | Content |
|---|---|
| `protocol*.txt` | Protocol and two amendments |
| `mq.py` | Models, training and evaluation (numpy state-vector simulator) |
| `runs/` | One JSON file per run: metrics, test probabilities and trained weights |
| `analysis.py` | Prespecified analysis: decision matrix, SMAA, contrasts |
| `reanalysis.py`, `published/` | Re-analysis of the published ranking and its transcribed table |
| `posthoc_01.py`, `posthoc_reanalysis_sum.py`, `posthoc_02.py`, `check_corrected_ratio.py` | Post hoc sensitivity analyses |
| `exp_moresplits.py`, `runs_more/` | Post hoc: the eight alternatives trained on ten further splits (seeds 10 to 19), 240 runs |
| `posthoc_03.py` | Post hoc: 20 splits, cost-weight sweep, weight models independent of entropy, fixed-weight retraining, variance-based shares, MAVT, finite shots, re-selected best-vs-best contrast (`results_posthoc/posthoc_03.json`, `cost_weight_sweep.csv`, `finite_shots.csv`) |
| `posthoc_04.py`, `posthoc_04_lib.py` | Post hoc: single-retraining acceptability, variance shares by analysis of variance, corrected test with two ratios, correlated perturbations of the published ranking |
| `posthoc_lr_plan.txt`, `exp_lr.py`, `runs_lr/`, `analysis_lr.py` | Post hoc: the 240 runs repeated with learning rates 0.01 and 0.1 (480 runs), plan written before the runs (`results_posthoc/lr_sensitivity.csv`) |
| `posthoc_05.py` | Post hoc: near-first acceptability, dependence on the number of splits, 20 replicate variance-share designs, training time as a cost criterion (`results_posthoc/posthoc_05.json`, `splits_subsampling*.csv`, `training_time_cost.csv`) |
| `posthoc_06.py`, `make_tables_r6.py` | Post hoc: fine cost sweep, variance components of test AUC, seeds nested within splits, inflated between-split variance, training recipe as a third factor, pooled variance shares, near-first index for one retraining; Tables 5 and 6 of the manuscript |
| `posthoc_07.py`, `make_tables_r7.py` | Post hoc: between-split deviations inflated by the Nadeau-Bengio factor for a mean over ten splits, sqrt(1 + 10 x 171/398) = 2.30, which replaces the single-split factor 1.20 of `posthoc_06.py`, item 4; Table 5 of the manuscript |
| `posthoc_pima_plan.txt`, `pima_runs.py`, `pima_analysis.py`, `make_tab_pima.py`, `data_pima/`, `results_pima/` | Post hoc second application: eight scikit-learn classifiers on the Pima Indians Diabetes data (10 splits x 3 seeds, 240 runs), plan committed before the runs; Section 4.5, Table 7 and supplementary Section S4. The CSV is a public copy (jbrownlee/Datasets), SHA-256 in the plan |
| `posthoc_08.py`, `make_tables_r9.py` | Post hoc: standard entropy weights and ten replicates of the recipe factor (`results_posthoc/posthoc_08.json`, `recipe_factor_replicates*.csv`); Table 6 |
| `posthoc_09.py` | Post hoc (5 December 2026): second-level bootstrap of the acceptability indices, value loss of the point winner in MAVT units, sensitivity at 95% specificity as a criterion (`results_posthoc/posthoc_09.json`); Supplementary Table S11 |
| `posthoc_simulation_plan.txt`, `posthoc_simulation.py` | Post hoc simulation with known true performances, plan committed before the run (`results_posthoc/simulation.json`, `value_loss_reference.json`); Supplementary Section S7 and Table S12 |
| `posthoc_dominance.py` | Post hoc: share of resampled decision matrices in which each alternative is Pareto dominated (`results_posthoc/dominance.json`); Table S13 |
| `make_supp_r14.py`, `tables_r14_post.py` | Supplementary Tables S12 to S14 and Section S7 (`jors/supp_r14.tex`); layout changes of Tables 4, 5 and 8 (no new numbers) |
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
python posthoc_01.py           # results_posthoc/posthoc_01.json, contrasts_corrected.csv
python posthoc_reanalysis_sum.py  # results_posthoc/reanalysis_sum.json
python posthoc_02.py          # results_posthoc/posthoc_02.json
python exp_moresplits.py 0 1     # runs_more/ (about 2.5 CPU hours)
python posthoc_03.py          # results_posthoc/posthoc_03.json and related files
python check_corrected_ratio.py
python posthoc_04.py          # results_posthoc/posthoc_04.json and related files
python exp_lr.py 0 1             # runs_lr/ (about 5 CPU hours)
python analysis_lr.py            # results_posthoc/lr_sensitivity.csv
python posthoc_05.py          # results_posthoc/posthoc_05.json and related files
python posthoc_06.py          # results_posthoc/posthoc_06.json and related files
python posthoc_07.py             # results_posthoc/posthoc_07.json
python make_tables_r7.py         # Tables 5 and 6
python pima_runs.py              # results_pima/pima_runs.csv (minutes on a CPU)
python pima_analysis.py          # results_pima/pima_analysis.json
python make_tab_pima.py          # jors/tab_pima.tex
python posthoc_08.py          # results_posthoc/posthoc_08.json and recipe_factor_replicates*.csv
python posthoc_09.py          # results_posthoc/posthoc_09.json
python make_tables_r9.py         # Tables 5 and 6 of the final article
python make_supp_jors.py         # base supplementary tables; jors/supp_body.tex holds the final, edited version
python posthoc_simulation.py      # results_posthoc/simulation.json, value_loss_reference.json
python posthoc_dominance.py       # results_posthoc/dominance.json
python make_supp_r14.py           # jors/supp_r14.tex
python figures_jors.py
python posthoc_simulation2.py     # results_posthoc/simulation2.json (correlated criteria, coverage)
python make_supp_sim2.py          # jors/supp_sim2.tex (Table S15)
python posthoc_10_shortfall.py    # results_posthoc/shortfall_recomputed.json
python posthoc_11.py sim; python posthoc_11.py margin; python posthoc_11.py mavt; python posthoc_11.py prom   # results_posthoc/posthoc_11_*
python claim_check_jors.py       # prints ALL CLAIMS HOLD
```

The breast cancer data are public and are loaded from scikit-learn. The public Pima Indians Diabetes data are included in `data_pima/` for the second application.

Version 1.8.0 adds the post hoc analyses of 9 December 2026, written after all earlier results were known (`posthoc_11.py`, run as `python posthoc_11.py sim`, `margin`, `mavt` and `prom`; `make_supp_11.py` writes Supplementary Section S8, Tables S16 to S19). They cover the equivalence of the AUC contrasts at margins of 0.0025, 0.005 and 0.01, the value loss over a grid of 81 MAVT reference levels, PROMETHEE II with a V-shape preference function with indifference threshold, and an m-out-of-n bootstrap and the number of splits in the simulation with known truth (generator copied in `posthoc_simulation_lib.py`, seed 73410). Outputs are `results_posthoc/posthoc_11_*`.

Version 1.7.0 matches the first submitted version of the article. It adds part 2 of the post hoc simulation (correlated criteria and coverage of the second-level intervals; `posthoc_simulation2_plan.txt`, `posthoc_simulation2.py`, Table S15), the AUC shortfall with entropy weights recomputed in every draw (`posthoc_10_shortfall.py`) and the final supplementary tables. The plan of part 2 was written on 5 December 2026 at 18:18 (UTC+8), before the simulation started, but it was committed together with its results, so no commit precedes the run. Its reference to "Supplementary Section S8" for the second-level interval denotes what is now Supplementary Section S6. The paragraph on part 2 and the line that inputs `supp_sim2.tex` were added to `jors/supp_r14.tex` by hand after `make_supp_r14.py` had written it. Part 2 and the dominance analysis both use `SeedSequence(73402)`; they draw from separate generators.

In version 1.6.0 the post hoc scripts and their outputs were renamed neutrally: `review_extra.py` became `posthoc_01.py`, `reviewN_extra.py` became `posthoc_0N.py` (N = 2 to 9), `review4_extra_lib.py` became `posthoc_04_lib.py`, `review7_nb.py` became `posthoc_07.py`, `review_reanalysis_sum.py` became `posthoc_reanalysis_sum.py`, and the folder `results_review/` became `results_posthoc/`. The dated plan files keep the names in use when they were written. The seeds `SeedSequence(20261201)` to `SeedSequence(20261206)` are arbitrary numbers in a date-like format, and `73401` and `73402` are arbitrary numbers.

## Licence

Code under the MIT licence; results and figures under CC BY 4.0.

Version 1.9.0 adds a second set of post hoc analyses of 9 December 2026 on the existing runs (`posthoc_12.py`, seed 73420, output `results_posthoc/posthoc_12.json`; `make_supp_12.py` writes Supplementary Table S20). They cover performance-dominant weights (0.8 on AUC, balanced accuracy and Brier score), the performance criteria without the instability criterion, and the loss of the point winner on the scale of each ranking method and in AUC units. `figures_rev.py` redraws Figures 3 and 4 (values printed inside every framed cell, larger axis labels), and `figures_rev/fig1_framework.tex` is the simplified framework figure.

Version 1.10.0 adds a third set of post hoc analyses of 9 December 2026 on the existing runs (`posthoc_13.py`, run as `python posthoc_13.py pcs`, `clr`, `weights`, `vikor` and `auc_se`; seeds 73430 and 73431; outputs `results_posthoc/posthoc_13_*.json`). They cover the weight-conditional probability of correct selection in the simulation with known truth, the contrast C-LR minus C-MLP, the seven-criteria stability under entropy on a ratio transform and under CRITIC weights, the compromise-set conditions of VIKOR, and the Hanley-McNeil standard error of one test AUC. `make_supp_13.py` writes the core of Supplementary Section S9 (proof of Proposition 1 and Table S22), and `supplement_tex/supp_13.tex` is the final file of that section. `figures_rev2.py` redraws Figures 2 and 3 with a color scale and the font of the text.
