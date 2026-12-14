# Maintenance of viral diversity through transmission bottlenecks

Reproducibility code for *Maintenance of viral diversity through transmission
bottlenecks: a within-host branching-process model* by Wenjing Zhang,
Leif Ellingson, and Lisa Bono.

## Setup

Use Python 3.12 and run the commands below from the repository root.

```sh
python -m pip install -r requirements.txt
```

For Conda, use `conda env create -f environment.yml` and
`conda activate paperone`. Supplementary Figure S1 also requires a C compiler
and `python -m pip install jitcdde==1.8.3 sympy==1.14.0`.

## Data and execution

The analyses use public data from Holmes et al. (2025), PLOS Biology 23(9),
e3003352. The workbook is included. Three analyses also use the barcode
deposit. See [data/README.md](data/README.md) for attribution and offline setup.

```sh
python -m scripts.fetch_holmes_deposit
python run_all.py
```

Use `python run_all.py --list` to see individual commands or
`python run_all.py --quick` to omit the slower sensitivity analyses. To run
selected steps, pass their names to `run_all.py` in any order. The runner
executes them in pipeline order. For downstream analyses, first generate
`recipient_L1_L2.csv`, `recipient_D_hat.csv`, and `per_animal_A_filter.csv`.
Figure 3 requires the curve table from `plot_eq17`. The scenario check also
requires the donor estimates from `plot_donor_estimates_by_animal`.

Scripts write to `results/` and `eq17_python_code/results/`, replacing the
reference outputs on rerun. The runner writes a log for each step, reports
skipped steps, and exits with an error if any step fails. Without the deposit
it skips the three barcode analyses. Without JiTCDDE it skips Figure S1.
Run `python notebooks/verification_pgf.py --check-only` to compare the
two SciPy-based methods without rebuilding the figure.

## Output guide

Step names refer to `python run_all.py --list`. Tables and figures are under
`results/` unless another path is given. The agreement notes describe the
reference outputs included in this repository.

### Main text

| Item | Step | Where to look | Agreement |
|---|---|---|---|
| Table 1 | none | | Reference values and ranges from the literature |
| Section 2.3 | `run_lambda_pipeline`, `plot_donor_estimates_by_animal` | logs | All quoted values |
| Figure 1 | `plot_donor_estimates_by_animal` | `donor_estimates_by_animal.pdf` | Matches the manuscript figure in the reference output |
| Section 3.3 and Table 2 | `run_recipient_L1_L2` | log | All entries and quoted values |
| Section 3.4 and Table 3 | `verify_G01` | log | All entries and quoted values |
| Section 4 and Table 4 | `run_D_estimation`, `multi_founder_predictive` | logs | All entries and quoted values. The ratios of detected barcode counts are in `recipient_L1_L2.csv` |
| Figure 2 | `fig_vaccination_sensitivity` | `vaccination_sensitivity.png` | Matches the manuscript figure in the reference output |
| Figure 3 | `plot_eq17`, then `plot_eq17_reframed` | `eq17_python_code/results/eq17_vs_lambda_D_reframed.pdf` | Matches the manuscript figure in the reference output |
| Section 5.2 | `fig_vaccination_sensitivity` | log, `vaccination_sensitivity.csv`, `vaccination_sensitivity_survival.csv` | All quoted values |
| Section 5.3 | `compare_filter_and_time`, `plot_eq17` | log, `eq17_python_code/results/eq17_values.csv` | All quoted values. Those at a 40% growth reduction are read off the stored curves between grid points |

### Supplementary material

| Item | Step | Where to look | Agreement |
|---|---|---|---|
| Figure S1 | `verification_pgf` | `pgf_verification_3ways.png` | Same curves and labels. The layout is shifted by a few pixels |
| Section S3 and Figure S2, left panel | `run_lambda_pipeline` | `lambda_vs_A.png` | Matches the manuscript figure in the reference output |
| Figure S2, right panel | `fig_survival_vs_lambda_closedform` | `survival_vs_lambda.png` | Same curve and points. The image size differs by up to three pixels |
| Section S4 and Figure S3 | `plot_no_free_virions_quantiles` | `no_free_virions_A_quantiles.pdf`, `no_free_virions_A_quantiles.csv` | Matches the manuscript figure in the reference output. All quoted values |
| Table S1 | `table1_G02` | log | All entries |
| Section S4, the values with infected cells counted, Section S4.1, and the value 0.252 in Section S8.2 | `latent_cells` | log | All quoted values |
| Table S2 | `run_lambda_pipeline` | log | All entries |
| Sections S6.1 to S6.5, text | the steps named for Tables S3 to S8 | the same outputs | All quoted values. The seed and the simulation sizes are set at the top of each script |
| Tables S3 and S5 | `sim_check_A_recovery` | log | All entries |
| Table S4 | `sim_lineage_resolved_A` | log | All entries |
| Table S6 | `window_tradeoff` | log | All entries |
| Table S7 | `titer_window_diagnostics` | `titer_window_noise_artifact.csv` | All entries |
| Table S8 | `sim_refilter_corrected_A` | log | 9 of 11 entries are printed. The two values of the reproduction number follow from the printed values of A as AB/(A+C) |
| Sections S6.6 to S6.9, Tables S9 to S13 | not in this archive | | See below |
| Figure S4 | `per_animal_timelines` | `per_animal_timelines.png` | Matches the manuscript figure in the reference output |
| Table S14 | `run_recipient_L1_L2` | log | All entries |
| Table S15 | `run_recipient_L1_L2` | `recipient_L1_L2.csv` | All entries |
| Section S7.4 | `plaque_positive_days` | log | All quoted values |
| Section S7.5 | `lane_confound`, `e1_donor_maximum` | logs | All quoted values |
| Section S7.6 | `per_animal_A_filter`, `filter_covariates` | logs | All quoted values. The interval for the correlation follows from r and n by the Fisher transformation and is not printed |
| Section S8 and Table S16 | `growth_only_predictive` | log | All entries |
| Section S9, Tables S17 and S18 | `infectious_vs_genome_diversity` | log | All entries |
| Section S10 and Table S19 | `sim_check_hill_estimator`, `eq18_hill_limit` | `sim_check_hill_estimator.csv`, `eq18_hill_limit.csv` | All entries |
| Section S11.1 | `run_D_estimation`, `sim_check_hill_estimator` | log, `sim_check_hill_estimator.csv` | All quoted values |
| Section S11.2 | `multi_founder_predictive` | log | All quoted values |
| Section S11.3, three values of A | `run_D_estimation` | log | All quoted values |
| Section S11.3, the curve over A | `identifiability_ridge` | log | All quoted values |
| Section S11.3, paired donor A | `per_animal_A_filter` | log | All quoted values |
| Section S11.3, Latin hypercube samples | `global_sensitivity`, `global_sensitivity_fine_grid` | logs | The reported range of 30 to 77 is the one printed by the second step. See below |
| Section S11.3.1 | `clearance_predictive` | log | All quoted values |
| Section S11.4, Table S20, Figures S5 to S7 | not in this archive | | See below |
| Table S21 | `run_D_estimation` | `recipient_D_hat.csv` | 107 of 108 entries. See below |
| Section S11.5 and Table S22 | `run_D_estimation` | log | All entries and quoted values |
| Section S11.6 | `run_recipient_L1_L2` | `recipient_L1_L2.csv` | All quoted values |

## Reproduction notes

- **Sections S6.6–S6.9 and S11.4.** The original scripts for Tables S9–S13,
  Table S20, and Figures S5–S7 are unavailable. The independent scenario
  check in [checks/README.md](checks/README.md) uses different random draws.
  Its shares below the screening baseline differ from Table S20 by at
  most 0.5 percentage points. It produces tables only.
- **Section S11.3.** The fine-grid calculation produces the reported
  range of 30–77. The original coarser grid gives 26–67. Both give the same
  screening counts and sensitivity rankings.
- **Table S21.** For GP36 at the lower infection-rate quartile, the code
  gives 0.26414 and the supplement prints 0.26413. The fitted value is
  sensitive to rounding of the observed ratio.
- **Figures S1 and S2.** The reference plots reproduce the curves and
  labels. Minor layout or image-size differences are documented above.

Some filenames use the equation numbers from the original submission.
`eq17` refers to the representation probability in Sections 4.1 and 5.3.
`eq18` refers to the filtering approximation in Eq. (9).

## Licence and citation

The code is released under the [MIT licence](LICENSE). The redistributed
workbook is under the Creative Commons Attribution licence of its source
article. See [CITATION.cff](CITATION.cff) for the software citation.
