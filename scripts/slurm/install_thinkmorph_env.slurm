#!/bin/bash
#SBATCH --job-name=install_thinkmorph
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/install_thinkmorph_%j.out

# Recreate the thinkmorph conda environment
# Usage: sbatch scripts/slurm/install_thinkmorph_env.slurm

set -euo pipefail

ENV_PREFIX=/gpfs/projects/krishna/linjli/envs/thinkmorph
TRAIN_REPO=/gpfs/home/linjli/source/SpatialReasoning_train
EVAL_REPO=/gpfs/home/linjli/source/SpatialReasoning_Eval

# ---- Cache redirection (critical for home quota) ----
export PIP_CACHE_DIR=/gpfs/scrubbed/krishna/linjli/pip_cache
export CONDA_PKGS_DIRS=/gpfs/scrubbed/krishna/linjli/conda_pkgs
export TMPDIR=/tmp/slurm_${SLURM_JOB_ID}
export PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TMPDIR"

echo "=== $(date) Starting thinkmorph env installation ==="
echo "Target: ${ENV_PREFIX}"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# ---- Step 1: Create conda environment ----
module load conda

if [ -d "${ENV_PREFIX}" ]; then
    echo "WARNING: ${ENV_PREFIX} already exists, removing..."
    conda env remove -p ${ENV_PREFIX} -y 2>/dev/null || rm -rf ${ENV_PREFIX}
fi

echo "--- Creating conda env with Python 3.10 ---"
conda create -p ${ENV_PREFIX} python=3.10 -y

conda activate ${ENV_PREFIX}
echo "Python: $(python --version) at $(which python)"

# ---- Step 2: Install PyTorch (CUDA 12.4 from PyPI default) ----
echo "--- Installing PyTorch stack ---"
pip install torch==2.5.1 torchvision==0.20.1

python -c "
import torch
print(f'torch={torch.__version__}, cuda={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
assert torch.cuda.is_available(), 'CUDA not available after torch install!'
"

# ---- Step 3: Install training requirements ----
echo "--- Installing training requirements ---"
pip install \
    transformers==4.49.0 \
    decord==0.6.0 \
    einops==0.8.1 \
    "huggingface_hub>=0.29.1" \
    matplotlib==3.7.0 \
    "numpy<2" \
    "opencv-python>=4.7.0.72" \
    pyarrow==11.0.0 \
    PyYAML==6.0.2 \
    Requests==2.32.3 \
    safetensors==0.4.5 \
    scipy==1.10.1 \
    sentencepiece==0.1.99 \
    "accelerate>=0.34.0" \
    wandb \
    gradio \
    setuptools \
    wheel \
    ninja \
    bitsandbytes \
    xlsxwriter \
    triton

# ---- Step 4: Install eval-only packages ----
echo "--- Installing eval-only packages ---"
pip install \
    datasets \
    dotenv \
    google-genai \
    imageio \
    ipdb \
    json_repair \
    math-verify \
    nltk \
    omegaconf \
    openai \
    openpyxl \
    pandas \
    pillow \
    portalocker \
    protobuf \
    pylatexenc==2.10 \
    python-dotenv \
    rich \
    scikit-learn \
    sty \
    sympy \
    tabulate \
    tiktoken \
    timeout-decorator \
    timm \
    tqdm \
    typing_extensions \
    validators

# ---- Step 5: Install flash-attn (requires CUDA compilation) ----
echo "--- Installing flash-attn (this may take 10-15 min) ---"
pip install flash-attn --no-build-isolation

# ---- Step 6: Verification ----
echo ""
echo "=== Verification ==="

python -c "
import sys
print(f'Python: {sys.version}')

import torch
print(f'torch: {torch.__version__}, CUDA: {torch.version.cuda}, available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    x = torch.randn(2, 3, device='cuda')
    print(f'  GPU tensor test: OK ({x.shape})')

import torchvision; print(f'torchvision: {torchvision.__version__}')
import transformers; print(f'transformers: {transformers.__version__}')
import accelerate; print(f'accelerate: {accelerate.__version__}')
import numpy; print(f'numpy: {numpy.__version__}')
import flash_attn; print(f'flash_attn: {flash_attn.__version__}')
import decord; print(f'decord: {decord.__version__}')
import wandb; print(f'wandb: {wandb.__version__}')
import bitsandbytes; print(f'bitsandbytes: {bitsandbytes.__version__}')
import triton; print(f'triton: {triton.__version__}')
import einops, safetensors, sentencepiece
print(f'einops: {einops.__version__}, safetensors: {safetensors.__version__}, sentencepiece: {sentencepiece.__version__}')
import datasets, timm, tiktoken, pandas, sklearn
print(f'datasets: {datasets.__version__}, timm: {timm.__version__}')
print()
print('All package imports passed.')
"

# ---- Test training repo imports ----
echo ""
echo "--- Training repo imports ---"
cd ${TRAIN_REPO}
python -c "
from data.dataset_base import DataConfig, PackedDataset, collate_wrapper
from data.data_utils import add_special_tokens
from modeling.autoencoder import load_ae
from modeling.bagel import BagelConfig, BagelForCausalLM
from modeling.qwen2 import Qwen2Tokenizer
from train.train_utils import create_logger, get_latest_ckpt
print('Training repo imports: ALL PASSED')
"

# ---- Test eval repo imports ----
echo ""
echo "--- Eval repo imports ---"
cd ${EVAL_REPO}
python -c "
from vlmeval.config import supported_VLM
from vlmeval.dataset import build_dataset
from vlmeval.smp import *
print(f'Eval repo imports: ALL PASSED')
print(f'Supported VLMs: {len(supported_VLM)} models registered')
"

echo ""
echo "=== $(date) Installation complete ==="
echo "Environment: ${ENV_PREFIX}"
echo "Python: $(which python)"
pip list | wc -l | xargs -I{} echo "Installed packages: {}"
