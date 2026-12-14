# Data

This study generated no new experimental data. Every analysis reads one or
both of the two public sources below.

## pbio.3003352.s007.xlsx (included)

The supplemental S2 dataset of

> Holmes KE, Ferreri LM, Elie B, Ganti K, Lee C-Y, VanInsberghe D, Lowen AC
> (2025) Viral expansion after transfer is a primary driver of influenza A
> virus transmission bottlenecks. PLoS Biol 23(9): e3003352.
> https://doi.org/10.1371/journal.pbio.3003352

The article and its supporting files are distributed under the Creative
Commons Attribution License, which permits redistribution with credit to the
authors and the source.

The code uses `SupFig_1B` for titers, plaque status, and transmission pairs,
and `SupFig_3ABC` for barcode diversity. The workbook preserves the source
data sheets. Its MD5 is `c62e5ec35f7ea8c92cf0cb1b23c45031`.

## holmes_et_al_data (not included, about 14 MB to download)

The data deposit of the same study,

> Software and data for Viral expansion after transfer is a primary driver of
> influenza A virus transmission bottlenecks.
> https://doi.org/10.5281/zenodo.16115331

Three scripts read it. They use the barcode count and frequency tables in
`barcode_analysis/barcode_info/`, the plaque-derived barcode counts in
`barcode_analysis/plaque_pick_barcode_info/`, and
`barcode_analysis/sample_key.txt`.

| Script | Reported in |
|---|---|
| `scripts/plaque_positive_days.py` | Supplementary Section S7.4 |
| `scripts/lane_confound.py` | Supplementary Section S7.5 |
| `scripts/infectious_vs_genome_diversity.py` | Supplementary Section S9 |

The deposit is not copied into this archive. Get it in one of three ways.

1. From the archive root, run `python -m scripts.fetch_holmes_deposit`. It
   downloads `holmes_et_al_data.zip` from Zenodo, compares it with the
   checksum on the Zenodo record, and unpacks it here.
2. Download `holmes_et_al_data.zip` from the Zenodo page by hand. Then run
   `python -m scripts.fetch_holmes_deposit --zip path/to/holmes_et_al_data.zip`,
   or unpack it in this folder yourself so that
   `data/holmes_et_al_data/barcode_analysis/sample_key.txt` exists.
3. If you already have the deposit somewhere else, set the environment
   variable `HOLMES_DEPOSIT` to the folder that contains `barcode_analysis`.

Without the deposit, `run_all.py` skips those three scripts and runs the rest.
