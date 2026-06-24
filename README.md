# A_PaperOne reproducibility archive

This archive contains the minimal code and data needed to regenerate the
figures and tables used in the manuscript

  *Maintenance of viral diversity through influenza transmission bottlenecks:
   a within-host branching-process model.*

## Contents

```
.
|-- data/
|   `-- pbio.3003352.s007.xlsx                Holmes et al. S2 dataset (input)
|-- src/
|   |-- analysis/
|   |   `-- recipient_diversity.py
|   |-- inference/
|   |   |-- A_estimation.py
|   |   |-- D_estimation.py
|   |   |-- clearance_estimation.py
|   |   `-- lambda_estimation.py
|   |-- models/
|   |   `-- viral_growth.py
|   `-- utils/
|       |-- data_processing.py
|       `-- plotting.py
|-- scripts/
|   |-- run_lambda_pipeline.py                Driver for figures 1, 2-left, 3
|   |-- run_recipient_L1_L2.py                Driver for recipient L1/L2 table
|   `-- run_D_estimation.py                   Driver for D-hat tables
|-- notebooks/
|   |-- fig_survival_vs_lambda_closedform.py  Figure 2-right
|   |-- verfication_pgf.py                    Appendix A verification figure
|   |-- table1_G02.py                         Table tab:q_vs_G02
|   `-- verify_G01.py                         Table tab:growth-only-baseline
|-- results/figures/                          Pre-generated PNGs used by the .tex
`-- requirements.txt
```

## Figure to code map

| Figure file                  | Generator                                     |
|------------------------------|-----------------------------------------------|
| lambda_histogram.png         | scripts/run_lambda_pipeline.py                |
| A_distribution.png           | scripts/run_lambda_pipeline.py                |
| lambda_vs_A.png              | scripts/run_lambda_pipeline.py                |
| extinction_A_quantiles.png   | scripts/run_lambda_pipeline.py                |
| survival_vs_lambda.png       | notebooks/fig_survival_vs_lambda_closedform.py |
| pgf_verification_3ways.png   | notebooks/verfication_pgf.py                  |

## Table to code map

| Table (manuscript label)     | Generator                                     |
|------------------------------|-----------------------------------------------|
| tab:q_vs_G02                 | notebooks/table1_G02.py                       |
| tab:growth-only-baseline     | notebooks/verify_G01.py                       |
| tab:recipient-L1L2-full      | scripts/run_recipient_L1_L2.py                |
| tab:Dhat-summary             | scripts/run_D_estimation.py                   |
| tab:Dhat-full                | scripts/run_D_estimation.py                   |

## Reproduce

From the project root,

```
pip install -r requirements.txt

# Figures
python -m scripts.run_lambda_pipeline
python notebooks/fig_survival_vs_lambda_closedform.py
python notebooks/verfication_pgf.py

# Tables
python notebooks/table1_G02.py
python notebooks/verify_G01.py
python -m scripts.run_recipient_L1_L2
python -m scripts.run_D_estimation
```

Scripts write their output to `results/figures/` (figures) and
`results/tables/` (tables and CSV intermediates).

## Notes

The pipeline reads `data/pbio.3003352.s007.xlsx` (the Holmes et al.
supplemental spreadsheet) and computes per-animal early growth rates
lambda, the implied infection rates A through a stability-constrained
inversion, the growth-only extinction probability G(0,t) from the
analytical method-of-steps recursion (with a JiTCDDE cross-check), and
the per-animal recipient-side filter D-hat by inverting
G(1-D, Delta t) = 1 - p_obs.

`fig_survival_vs_lambda_closedform.py` is fully self-contained and uses
the closed-form relation derived in the manuscript (Eq.
eq:lambda_survival), overlaying the 23 stability-filtered per-animal
lambda values from Table tab:lambda_A_debug.
