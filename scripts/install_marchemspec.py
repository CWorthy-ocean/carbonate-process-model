"""Install MarChemSpec into the active environment.

MarChemSpec isn't on PyPI or conda-forge. This downloads its Linux Python
release (v1.01, CC-BY 4.0) from Zenodo, checks its md5, and unpacks it to
`<env>/share/marchemspec/`, where `MarChemSpecSolver` looks by default
(`MARCHEMSPEC_DIR` still overrides). Rerunning replaces nothing that's
already installed unless `--force` is given.

Run: python scripts/install_marchemspec.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from carbonate_process_model.chemistry.marchemspec_backend import DEFAULT_ROOT

URL = "https://zenodo.org/api/records/8373046/files/MCS_Python.tar.gz/content"
MD5 = "138e201ff530aee0b52f3d91ae2272ba"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="unpack over an existing install")
    force = parser.parse_args().force

    if (DEFAULT_ROOT / "libMarChemSpec.so").is_file() and not force:
        print(f"MarChemSpec already installed at {DEFAULT_ROOT}")
        return

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "MCS_Python.tar.gz"
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
        digest = hashlib.md5(archive.read_bytes()).hexdigest()
        if digest != MD5:
            sys.exit(f"md5 mismatch: got {digest}, expected {MD5}; not installing.")
        DEFAULT_ROOT.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(DEFAULT_ROOT.parent, filter="data")
    print(f"installed MarChemSpec at {DEFAULT_ROOT}")


if __name__ == "__main__":
    main()
