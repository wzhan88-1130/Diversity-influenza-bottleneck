# src/analysis/recipient_diversity.py

"""
Section 3.1, Compute empirical lineage counts L1, L2 and
contraction ratio p_obs for each recipient animal.

L_hat = e^H  (Hill number of order 1, i.e., effective number of lineages)

Data source: Holmes et al. supplementary file, SupFig_3ABC (Shannon
diversity with bootstrap CIs) cross-referenced with SupFig_1B (animal
metadata: type = 'Inoculated' or 'Exposed').
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path


# helpers

def _parse_sampleID(sid: str):
    """
    Parse 'E1-GP02-D3' → (experiment=1, gp=2, day=3).
    Returns None for non-standard IDs (replicates, dilutions, etc.).
    """
    m = re.match(r'^E(\d+)-GP(\d+)-D(\d+)$', sid)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


# data loading

def load_diversity_data(excel_path: str | Path) -> pd.DataFrame:
    """
    Load SupFig_3ABC (Shannon diversity) and merge with SupFig_1B
    (animal metadata) to tag each sample as Inoculated or Exposed.

    Returns a DataFrame with columns:
        experiment, gp, day, type,
        shannon_mean, shannon_low, shannon_high,
        richness_mean, richness_low, richness_high,
        sampleID
    """
    excel_path = Path(excel_path)

    # Shannon diversity (SupFig_3ABC)
    div = pd.read_excel(excel_path, sheet_name='SupFig_3ABC')
    records = []
    for _, row in div.iterrows():
        parsed = _parse_sampleID(row['sampleID'])
        if parsed is None:
            continue
        exp, gp, day = parsed
        records.append({
            'experiment':   exp,
            'gp':           gp,
            'day':          day,
            'shannon_mean': row['shannon_mean'],
            'shannon_low':  row['shannon_low'],
            'shannon_high': row['shannon_high'],
            'richness_mean': row['richness_mean'],
            'richness_low':  row['richness_low'],
            'richness_high': row['richness_high'],
            'sampleID':      row['sampleID'],
        })
    div_df = pd.DataFrame(records)

    # Animal metadata (SupFig_1B)
    meta = pd.read_excel(excel_path, sheet_name='SupFig_1B')
    # Build a lookup: (experiment, gp) -> type
    type_map = (
        meta[['experiment', 'animal.number', 'type']]
        .drop_duplicates()
        .rename(columns={'animal.number': 'gp'})
    )
    # Merge
    div_df = div_df.merge(type_map, on=['experiment', 'gp'], how='left')

    # SupFig_1B only covers E1–E3.  For other experiments (e.g. E5),
    # fall back to first-day heuristic: first_day == 1 → Inoculated.
    missing = div_df['type'].isna()
    if missing.any():
        first_day = (div_df.groupby(['experiment', 'gp'])['day']
                     .min().reset_index()
                     .rename(columns={'day': 'first_day'}))
        div_df = div_df.merge(first_day, on=['experiment', 'gp'], how='left')
        heuristic = div_df['first_day'].map(
            lambda d: 'Inoculated' if d == 1 else 'Exposed'
        )
        div_df['type'] = div_df['type'].fillna(heuristic)
        div_df.drop(columns='first_day', inplace=True)

    return div_df.sort_values(['experiment', 'gp', 'day']).reset_index(drop=True)


# core computation

def compute_L1_L2(div_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each recipient ('Exposed') animal, compute:
        L1  = e^{H(t1)}    (Hill-1 on first positive day)
        L2  = e^{H(t2)}    (Hill-1 on second positive day)
        p_obs = L2 / L1    (empirical contraction ratio)

    Also propagates Shannon bootstrap CIs into L1/L2 CIs.

    Returns one row per recipient animal.
    """
    recipients = div_df[div_df['type'] == 'Exposed'].copy()
    grouped = recipients.groupby(['experiment', 'gp'])

    rows = []
    for (exp, gp), grp in grouped:
        grp = grp.sort_values('day')
        if len(grp) < 2:
            continue

        d1 = grp.iloc[0]
        d2 = grp.iloc[1]

        t1 = d1['day']
        t2 = d2['day']

        H1      = d1['shannon_mean']
        H1_low  = d1['shannon_low']
        H1_high = d1['shannon_high']

        H2      = d2['shannon_mean']
        H2_low  = d2['shannon_low']
        H2_high = d2['shannon_high']

        L1      = np.exp(H1)
        L1_low  = np.exp(H1_low)
        L1_high = np.exp(H1_high)

        L2      = np.exp(H2)
        L2_low  = np.exp(H2_low)
        L2_high = np.exp(H2_high)

        p_obs = L2 / L1

        # Conservative CI for p_obs:
        #   lower bound = L2_low / L1_high
        #   upper bound = L2_high / L1_low
        p_obs_low  = L2_low / L1_high  if L1_high > 0 else np.nan
        p_obs_high = L2_high / L1_low  if L1_low > 0 else np.nan

        # Also record richness-based versions for sensitivity
        R1 = d1['richness_mean']
        R2 = d2['richness_mean']
        p_obs_richness = R2 / R1 if R1 > 0 else np.nan

        rows.append({
            'experiment':    exp,
            'gp':            gp,
            't1_dpi':        t1,
            't2_dpi':        t2,
            'delta_t':       t2 - t1,
            'H1':            H1,
            'H1_low':        H1_low,
            'H1_high':       H1_high,
            'H2':            H2,
            'H2_low':        H2_low,
            'H2_high':       H2_high,
            'L1':            L1,
            'L1_low':        L1_low,
            'L1_high':       L1_high,
            'L2':            L2,
            'L2_low':        L2_low,
            'L2_high':       L2_high,
            'p_obs':         p_obs,
            'p_obs_low':     p_obs_low,
            'p_obs_high':    p_obs_high,
            'R1':            R1,
            'R2':            R2,
            'p_obs_richness': p_obs_richness,
        })

    return pd.DataFrame(rows)


# display / summary

def summarize_L1_L2(result_df: pd.DataFrame) -> dict:
    """
    Print and return summary statistics of L1, L2, p_obs.
    """
    df = result_df.copy()

    print("=" * 80)
    print("RECIPIENT LINEAGE COUNTS (Shannon-based Hill number, L = e^H)")
    print("=" * 80)

    header = (f"{'Exp':>3s}  {'GP':>3s}  {'t1':>2s} {'t2':>2s}  "
              f"{'H1':>7s}  {'H2':>7s}  "
              f"{'L1':>9s}  {'L2':>9s}  {'p_obs':>8s}  "
              f"{'p_obs_lo':>8s} {'p_obs_hi':>8s}")
    print(header)
    print("-" * len(header))

    for _, r in df.iterrows():
        print(f"{r['experiment']:>3}  {r['gp']:>3.0f}  "
              f"{r['t1_dpi']:>2.0f} {r['t2_dpi']:>2.0f}  "
              f"{r['H1']:>7.4f}  {r['H2']:>7.4f}  "
              f"{r['L1']:>9.1f}  {r['L2']:>9.1f}  "
              f"{r['p_obs']:>8.4f}  "
              f"{r['p_obs_low']:>8.4f} {r['p_obs_high']:>8.4f}")

    # Summary by experiment
    summary = {}
    print("\n" + "=" * 80)
    print("SUMMARY BY EXPERIMENT")
    print("=" * 80)

    for exp in sorted(df['experiment'].unique()):
        sub = df[df['experiment'] == exp]
        s = {
            'n':          len(sub),
            'L1_median':  float(sub['L1'].median()),
            'L1_IQR':     (float(sub['L1'].quantile(0.25)),
                           float(sub['L1'].quantile(0.75))),
            'L2_median':  float(sub['L2'].median()),
            'L2_IQR':     (float(sub['L2'].quantile(0.25)),
                           float(sub['L2'].quantile(0.75))),
            'p_obs_median': float(sub['p_obs'].median()),
            'p_obs_IQR':    (float(sub['p_obs'].quantile(0.25)),
                             float(sub['p_obs'].quantile(0.75))),
        }
        summary[f'E{exp}'] = s
        print(f"\n  E{exp} (n={s['n']} recipients):")
        print(f"    L1:    median = {s['L1_median']:.1f},  "
              f"IQR = [{s['L1_IQR'][0]:.1f}, {s['L1_IQR'][1]:.1f}]")
        print(f"    L2:    median = {s['L2_median']:.1f},  "
              f"IQR = [{s['L2_IQR'][0]:.1f}, {s['L2_IQR'][1]:.1f}]")
        print(f"    p_obs: median = {s['p_obs_median']:.4f},  "
              f"IQR = [{s['p_obs_IQR'][0]:.4f}, {s['p_obs_IQR'][1]:.4f}]")

    # Overall
    overall = {
        'n':            len(df),
        'L1_median':    float(df['L1'].median()),
        'L1_IQR':       (float(df['L1'].quantile(0.25)),
                         float(df['L1'].quantile(0.75))),
        'L2_median':    float(df['L2'].median()),
        'L2_IQR':       (float(df['L2'].quantile(0.25)),
                         float(df['L2'].quantile(0.75))),
        'p_obs_median': float(df['p_obs'].median()),
        'p_obs_IQR':    (float(df['p_obs'].quantile(0.25)),
                         float(df['p_obs'].quantile(0.75))),
    }
    summary['all'] = overall
    print(f"\n  All recipients (n={overall['n']}):")
    print(f"    L1:    median = {overall['L1_median']:.1f},  "
          f"IQR = [{overall['L1_IQR'][0]:.1f}, {overall['L1_IQR'][1]:.1f}]")
    print(f"    L2:    median = {overall['L2_median']:.1f},  "
          f"IQR = [{overall['L2_IQR'][0]:.1f}, {overall['L2_IQR'][1]:.1f}]")
    print(f"    p_obs: median = {overall['p_obs_median']:.4f},  "
          f"IQR = [{overall['p_obs_IQR'][0]:.4f}, {overall['p_obs_IQR'][1]:.4f}]")

    return summary
