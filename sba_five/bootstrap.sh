#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="-1"
MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
    MODELS=(smt_tiny pvtv2_b2 pkinet_s transnext_micro p2t_base)
fi
if [[ ! -v BASE_PYTHON ]]; then
    for candidate in \
        /home/data2/XintongHu/SBA-Net-MiTB1-NAMLab-D1/environments/d1_mitb1_py38/bin/python \
        /home/data2/XintongHu/SBA-Net_backbone_exp/environments/mit_b1_py38/bin/python \
        python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            BASE_PYTHON="$candidate"
            break
        fi
    done
fi
"$BASE_PYTHON" -m venv --without-pip --system-site-packages .venv
PY="$PWD/.venv/bin/python"
"$PY" -c "import sys; assert sys.prefix != sys.base_prefix, 'Expected the private virtual environment'"
if ! "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -c "import urllib.request; urllib.request.urlretrieve('https://bootstrap.pypa.io/pip/3.8/get-pip.py', '.venv/get-pip.py')"
    "$PY" .venv/get-pip.py "pip==24.3.1"
fi
"$PY" -m pip install "pip<25.1"
if ! "$PY" -c "import torch,torchvision; assert torch.__version__=='2.1.2+cu118' and torchvision.__version__=='0.16.2+cu118'"; then
    "$PY" -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
fi
"$PY" -m pip install \
    numpy==1.24.1 scipy==1.10.1 Pillow==9.5.0 timm==0.9.16 \
    mmcv-lite==2.1.0 mmengine==0.10.7 colorlog==6.8.2 PyYAML==6.0.2 \
    gdown==5.2.0 huggingface-hub==0.23.5 "setuptools<81" pysodmetrics==1.6.2
"$PY" -m pip install --no-deps opencv-python-headless==4.12.0.88
"$PY" -m pip freeze > environment.freeze.txt
"$PY" prepare.py --models "${MODELS[@]}"
"$PY" verify.py --models "${MODELS[@]}"
