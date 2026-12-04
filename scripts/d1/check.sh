#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
: "${CUDA_VISIBLE_DEVICES:?Set one authorized GPU UUID}"
./environments/d1_mitb1_py38/bin/python -I -B run_d1.py --config configs/d1/control.json --mode check
./environments/d1_mitb1_py38/bin/python -I -B run_d1.py --config configs/d1/region.json --mode check
