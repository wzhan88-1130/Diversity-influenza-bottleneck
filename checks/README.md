# Checks

The three scripts in this folder were written while the revised paper was
checked before submission. They are not part of the original analysis code in
`scripts/` and `notebooks/`. Each one covers a statement in the supplement
that the original scripts do not print, or do not print at the reported
precision. All three are steps of `run_all.py` and can also be run alone from
the archive root, after the first three steps of `run_all.py`.

## e1_donor_maximum.py

```
python checks/e1_donor_maximum.py
```

Supplementary Section S7.5 states that each of the six E1 recipients with the
screening label "filter needed" has a first-day effective diversity above the
highest value its paired donor reaches on any sampled day, and that GP12 is
the clearest case at 1035 against 79 for its donor GP11. This script prints
that comparison for all 23 donor and recipient pairs from the spreadsheet in
`data/` and writes `results/e1_donor_maximum.csv`. It takes a few seconds.

## global_sensitivity_fine_grid.py

```
python checks/global_sensitivity_fine_grid.py
python checks/global_sensitivity_fine_grid.py --compare
```

Supplementary Section S11.3 reports that across 500 Latin hypercube settings
the ratio of the 95th to the 5th percentile of the fitted filtering parameter
ranges from 30 to 77 over the four recipients examined. The production script
`scripts/global_sensitivity.py` prints 26 to 67 for the same design. The
difference comes from the lower tail of the fitted values. The solver in
`src/models/viral_growth.py` integrates with the trapezoid rule, and at the
300 points per eclipse period that the production script uses the smallest
fitted values are not fully resolved. For a typical draw the two solvers
differ by 2.5 percent or less in the fitted value. The screening counts and
the order of the partial rank correlations are the same in both.

This script repeats the design draw for draw, with the same seed, using a
second solver that takes the exact integrating factor on each time step. Its
results at 300 and at 1,200 steps per eclipse period agree, and they give the
30 to 77 reported in the supplement. It writes
`results/global_sensitivity_fine_grid.csv` and takes under a minute. The
`--compare` form also runs the solver in `src/` on the same draws and takes
several minutes.

## scenario_analysis.py

```
python checks/scenario_analysis.py
```

Supplementary Section S11.4, Table S20 and Figures S5 to S7 come from a
scenario analysis whose production code is not in this archive (see the main
README). This script is a separate implementation of the design described in
that section, written from the text. It draws 1,024 Latin hypercube settings
of B, C and T_L for each donor growth rate, applies the screening rule to
every recipient at every setting, and computes Shapley shares of the
variation in the growth-only representation probability.

It does not reproduce Table S20 digit for digit, because the random settings
differ from the ones used for the paper. The script holds the published
table and prints the comparison. In the stored run the share of scenarios
below the baseline differs from the published value by at most 0.5 percentage
points for every recipient. The median fitted filtering parameter differs by
at most 2.3 percent for the 15 recipients with at least 5,000 scenarios below
the baseline, and by up to 9.6 percent for the other two. The Shapley shares
average about 61 percent for B and about 19 to 20 percent each for C and T_L,
as in the text. The script writes three tables named `results/scenario_*.csv`
and takes about five minutes. It draws no figures.
