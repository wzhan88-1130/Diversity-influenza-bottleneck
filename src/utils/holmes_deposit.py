"""Locate the Holmes data deposit (see data/README.md)."""

import os
from pathlib import Path

ARCHIVE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEPOSIT = ARCHIVE_ROOT / "data" / "holmes_et_al_data"


def deposit_dir():
    """Return the folder that should hold the unzipped deposit."""
    return Path(os.environ.get("HOLMES_DEPOSIT") or DEFAULT_DEPOSIT)


def deposit_available():
    """True when the barcode tables of the deposit can be read."""
    return (deposit_dir() / "barcode_analysis" / "sample_key.txt").is_file()


def barcode_analysis_dir():
    """Return the barcode_analysis folder of the deposit, or stop with a hint."""
    if not deposit_available():
        raise SystemExit(
            f"The Holmes et al. data deposit was not found in {deposit_dir()}.\n"
            "Run  python -m scripts.fetch_holmes_deposit  or see data/README.md."
        )
    return deposit_dir() / "barcode_analysis"
