Figure 3

Run from the repository root:

    python eq17_python_code/plot_eq17.py
    python eq17_python_code/plot_eq17_reframed.py
    python eq17_python_code/compare_filter_and_time.py

The first script calculates the two-day curves and writes eq17_values.csv and
eq17_metadata.json. The second draws Figure 3 from that table. The third
calculates the one- and two-day comparisons in Section 5.3. Outputs are in
eq17_python_code/results/.

Figure 3 uses D = 1, 0.1, 0.01, and 0.001. The metadata also summarizes the
fitted D values if results/recipient_D_hat.csv has been generated. Prescribed
scenario values and fitted recipient values are used for different purposes.

Run python eq17_python_code/vaccination_filter.py to check the solver alone.
