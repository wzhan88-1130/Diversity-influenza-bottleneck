"""Download or unpack the Holmes et al. data deposit (Zenodo 16115331)."""

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.utils.holmes_deposit import ARCHIVE_ROOT, deposit_available, deposit_dir

URL = "https://zenodo.org/records/16115331/files/holmes_et_al_data.zip?download=1"
MD5 = "5efc14ba0cd75981a152fa4f27b6160b"
MARKER = "barcode_analysis/sample_key.txt"


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack(zip_path, target):
    """Unpack the deposit so that target/barcode_analysis/sample_key.txt exists.

    Every member is checked before anything is written, and the files go into
    a staging folder that is renamed at the end, so a failed run never leaves
    a folder that looks complete.
    """
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} exists but does not hold {MARKER}. "
                         "Remove it, or set HOLMES_DEPOSIT to another folder, and run this again.")
    staging = target.with_name(target.name + "_unpacking")
    if staging.exists():
        shutil.rmtree(staging)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        hits = [name for name in names if name.endswith(MARKER)]
        if not hits:
            raise SystemExit(f"{zip_path} does not contain {MARKER}.")
        prefix = hits[0][: -len(MARKER)]
        base = staging.resolve()
        plan = []
        for name in names:
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            destination = (staging / name[len(prefix):]).resolve()
            if base not in destination.parents:
                raise SystemExit(f"Refusing to unpack {name} outside {target}.")
            plan.append((name, destination))
        for name, destination in plan:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, open(destination, "wb") as sink:
                shutil.copyfileobj(source, sink)
    if target.exists():
        target.rmdir()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(target)
    return len(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zip", type=Path, help="a copy of holmes_et_al_data.zip already on disk")
    parser.add_argument("--skip-checksum", action="store_true",
                        help="unpack even if the file differs from the Zenodo checksum")
    args = parser.parse_args()

    target = deposit_dir()
    if deposit_available():
        print(f"The deposit is already in {target}. Nothing to do.")
        return

    zip_path = args.zip
    if zip_path is None:
        zip_path = ARCHIVE_ROOT / "data" / "holmes_et_al_data.zip"
        if not zip_path.exists():
            print(f"Downloading {URL}")
            partial = zip_path.with_name(zip_path.name + ".part")
            urllib.request.urlretrieve(URL, partial)
            partial.replace(zip_path)
    found = md5_of(zip_path)
    if found != MD5:
        message = f"{zip_path} has MD5 {found}, the Zenodo record lists {MD5}."
        if not args.skip_checksum:
            raise SystemExit(message + " Stopping. Use --skip-checksum to unpack it anyway.")
        print(message + " Unpacking it anyway.")

    count = unpack(zip_path, target)
    if not deposit_available():
        raise SystemExit(f"Unpacked {count} files, but {target / MARKER} is still missing.")
    print(f"Unpacked {count} files into {target}.")


if __name__ == "__main__":
    main()
