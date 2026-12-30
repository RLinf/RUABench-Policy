# Source from Bash. Only read existing dependencies; no changes to shared environments.
DEX_SFT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export DEX_SFT_ROOT
export DEX_PYTHON=${DEX_PYTHON:-python}
export PYTHONPATH="$DEX_SFT_ROOT:$DEX_SFT_ROOT/DexJoCo-X:$DEX_SFT_ROOT/DexJoCo-X/training/egopi${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
