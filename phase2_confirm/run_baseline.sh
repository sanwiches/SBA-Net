#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="$(cd -- "$HERE/../.." && pwd)"
PROJECT="${SBA_PHASE1_PROJECT:-$DATA_ROOT/SBA-five-backbones-20261213/sba_five}"
MIT_WEIGHTS="${SBA_MIT_WEIGHTS:-$DATA_ROOT/SBA-Net_backbone_exp/pretrained/mit_b1_imagenet1k_from_hf.pth}"
PY="$PROJECT/.venv/bin/python"
cd "$HERE"
"$PY" check_phase2_policy.py
"$PY" "$PROJECT/check_gpu_policy.py"
"$PY" verify_control_cpu.py --project "$PROJECT" --weights "$MIT_WEIGHTS"
"$PY" -u launch.py --project "$PROJECT" --mit-weights "$MIT_WEIGHTS" --stage baseline --wait "$@"
