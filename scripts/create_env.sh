#!/usr/bin/env bash
# Create the conda environment in environment.yaml with the build that suits this computer.
#
#     bash scripts/create_env.sh                 # the environment `cpm`
#     bash scripts/create_env.sh -n other-name   # extra arguments go to `conda env create`
#
# Pytzer runs on JAX, and JAX's compiled part must match the processor. On an
# Apple-silicon Mac an Intel (x86_64) conda would otherwise install Intel
# Python, under which JAX can't start. This asks the hardware, not conda, and
# chooses Apple-silicon (osx-arm64) packages there. Elsewhere it is the same
# as `conda env create -f environment.yaml`: pip picks the JAX for the system
# (on an Intel Mac the last one made for it, 0.4.38).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v conda >/dev/null || { echo "conda not found: install Miniforge or Miniconda first." >&2; exit 1; }

subdir=""
# hw.optional.arm64 is 1 on Apple silicon even when this shell runs under Rosetta, where `uname -m` says x86_64.
if [ "$(uname -s)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
    subdir=osx-arm64
    export CONDA_SUBDIR="$subdir"
    echo "Apple-silicon Mac: using $subdir packages."
fi

# An old or broken libmamba solver stops conda before it starts; its classic solver still works.
if [ -z "${CONDA_SOLVER:-}" ] && ! conda create --dry-run -n cpm-solver-check --override-channels -c conda-forge tzdata >/dev/null 2>&1; then
    echo "conda's default solver isn't working here: using the classic one (slower)."
    export CONDA_SOLVER=classic
fi

conda env create -f environment.yaml "$@"

# Which environment was made: -n/--name or -p/--prefix if given, else environment.yaml's name.
target=(-n "$(sed -n 's/^name: *//p' environment.yaml)")
while [ $# -gt 0 ]; do
    case "$1" in
        -n|--name) target=(-n "$2"); shift ;;
        -p|--prefix) target=(-p "$2"); shift ;;
    esac
    shift
done
prefix="$(conda run "${target[@]}" python -c 'import sys; print(sys.prefix)')"
if [ -n "$subdir" ]; then  # later `conda install`s into it must use the same build
    printf 'subdir: %s\n' "$subdir" >> "$prefix/.condarc"
fi

"$prefix/bin/python" -c "import netCDF4; print('NetCDF works: netCDF4', netCDF4.__version__)"
echo "Checking Pytzer (the first solve takes ~10 s)..."
"$prefix/bin/python" - <<'PY'
import platform
from carbonate_process_model.chemistry.pytzer_backend import PytzerSolver
ph = PytzerSolver().co2calc(dic=2100.0, alk=2400.0, temp=15.0, sal=35.0).ph
print(f"Pytzer works on {platform.system()} {platform.machine()}: pH {ph:.3f} for the test water.")
PY
echo "Done. Activate it with: conda activate ${target[1]}"
