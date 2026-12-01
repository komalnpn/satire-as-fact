#!/bin/bash
#SBATCH --job-name=satire-pilot
#SBATCH --partition=FILL_IN_PARTITION
#SBATCH --gres=FILL_IN_GPU_GRES
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires a bf16-capable CUDA GPU"'
python -m pytest -q
sha256sum -c data/manifests/SHA256SUMS
python -m src.preflight
python -m src.run_pilot "${1:-binding}"
