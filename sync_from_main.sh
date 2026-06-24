#!/usr/bin/env bash
# sync_from_main.sh
#
# Copy the curated set of source files from the main project into this
# reproducibility folder, so that the GitHub/Zenodo archive stays in
# sync with the live development tree.
#
# Run from inside the reproducibility folder:
#     ./sync_from_main.sh
#
# Or, with a custom main-project path:
#     MAIN_PROJECT=/path/to/main ./sync_from_main.sh
#
# The script is conservative on purpose. It syncs only the files that
# the manuscript actually depends on, listed explicitly below. Adding a
# new file to the main project will NOT pull it in here by accident.
# To include a new file, add it to FILES_TO_SYNC below.

set -euo pipefail

# --- locate this script's directory (the reproducibility folder) ---
REPRO_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# --- locate the main project root ---
# Default: three levels up from this folder. Override with the
# MAIN_PROJECT environment variable.
DEFAULT_MAIN="$( cd "$REPRO_DIR/../../.." && pwd )"
MAIN_PROJECT="${MAIN_PROJECT:-$DEFAULT_MAIN}"

if [[ ! -d "$MAIN_PROJECT" ]]; then
    echo "ERROR: main project not found at $MAIN_PROJECT" >&2
    echo "Set MAIN_PROJECT=/path/to/project and re-run." >&2
    exit 1
fi

# Quick sanity check that the main path looks right.
if [[ ! -d "$MAIN_PROJECT/src" || ! -d "$MAIN_PROJECT/scripts" ]]; then
    echo "ERROR: $MAIN_PROJECT does not look like the project root" >&2
    echo "       (missing src/ or scripts/)." >&2
    exit 1
fi

echo "Syncing from: $MAIN_PROJECT"
echo "         to: $REPRO_DIR"
echo

# --- list of files to mirror, paths relative to the project root ---
#
# Note: the reproducibility folder also contains empty __init__.py files
# at each package level (src/, src/analysis/, ...) so that "from src.x
# import y" works without sys.path tricks. The main project doesn't
# have these (it uses sys.path manipulation), so we don't sync them
# from main -- they're owned by the reproducibility folder.

FILES_TO_SYNC=(
    # source modules
    "src/analysis/recipient_diversity.py"
    "src/inference/A_estimation.py"
    "src/inference/D_estimation.py"
    "src/inference/clearance_estimation.py"
    "src/inference/lambda_estimation.py"
    "src/models/viral_growth.py"
    "src/utils/data_processing.py"
    "src/utils/plotting.py"

    # driver scripts
    "scripts/run_lambda_pipeline.py"
    "scripts/run_recipient_L1_L2.py"
    "scripts/run_D_estimation.py"

    # notebooks generating figures and tables
    "notebooks/verify_G01.py"
    "notebooks/table1_G02.py"
    "notebooks/fig_survival_vs_lambda_closedform.py"
    "notebooks/verfication_pgf.py"

    # input data
    "data/pbio.3003352.s007.xlsx"
)

# Optionally also mirror the pre-generated PNG figures used by the
# manuscript .tex. Comment this block out if you do not want figures in
# the archive (anyone running the pipeline can regenerate them).
FIGURES_TO_SYNC=(
    "results/figures/lambda_histogram.png"
    "results/figures/A_distribution.png"
    "results/figures/lambda_vs_A.png"
    "results/figures/survival_vs_lambda.png"
    "results/figures/extinction_A_quantiles.png"
    "results/figures/pgf_verification_3ways.png"
)

# --- copy each file, reporting changes ---
n_copied=0
n_unchanged=0
n_missing=0

copy_one() {
    local rel="$1"
    local src_path="$MAIN_PROJECT/$rel"
    local dst_path="$REPRO_DIR/$rel"

    if [[ ! -f "$src_path" ]]; then
        echo "  MISSING in main: $rel" >&2
        n_missing=$((n_missing + 1))
        return
    fi

    mkdir -p "$( dirname "$dst_path" )"

    if [[ -f "$dst_path" ]] && cmp -s "$src_path" "$dst_path"; then
        n_unchanged=$((n_unchanged + 1))
        return
    fi

    cp "$src_path" "$dst_path"
    echo "  updated:  $rel"
    n_copied=$((n_copied + 1))
}

echo "Code and data:"
for f in "${FILES_TO_SYNC[@]}"; do
    copy_one "$f"
done

echo
echo "Figures:"
for f in "${FIGURES_TO_SYNC[@]}"; do
    copy_one "$f"
done

echo
echo "Summary:"
echo "  updated:   $n_copied file(s)"
echo "  unchanged: $n_unchanged file(s)"
if [[ $n_missing -gt 0 ]]; then
    echo "  MISSING in main: $n_missing file(s) -- check above for details"
fi

# --- final hygiene pass: strip macOS / Python clutter that may have
# slipped in. Equivalent to the cleanup applied before the first push.
find "$REPRO_DIR" -name .DS_Store -delete 2>/dev/null || true
find "$REPRO_DIR" -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

echo
echo "Done. Review with 'git status' and commit the changes you want."
