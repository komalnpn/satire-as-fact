#!/bin/bash
# Partition and GRES from NYUAD CRC docs (crc-docs.abudhabi.nyu.edu/hpc/system/gpu_nodes.html, read 2026-12-03):
# partition "nvidia", --gres=gpu:N, max walltime 96h, default 5h. Nodes are A100 or V100.
# V100 has no bf16: src.common.model_dtype falls back to fp32 (OLMo) / fp16 (Qwen generation).
#SBATCH --job-name=satire-pilot
#SBATCH -p nvidia
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00   # override per mode with sbatch --time; see docs/hpc_rules.md
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=slurm/%x-%j.out
set -eo pipefail  # no -u: CRC conda activate hooks read unset variables
cd "${SLURM_SUBMIT_DIR:?}"
# CRC rule: jobs run from /scratch, never /home.
case "$PWD" in /scratch/*) ;; *) echo "Refusing to run outside /scratch: $PWD" >&2; exit 2;; esac
# Slurm does not source ~/.bashrc (CRC Miniconda page).
# Save our argument and clear "$@" first: a sourced script inherits the job's arguments, and the CRC
# activate script would read e.g. `generate` as an env name and exit (job 19662791 failed this way).
MODE="${1:-}"; set --
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
# Env lives on /scratch: /home is at 76% of its 50 GB quota (3 Dec 2026).
conda activate "${SATIRE_ENV:-/scratch/$USER/envs/satire-pilot}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/.hf_cache"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU"; print(torch.cuda.get_device_name(), "bf16:", torch.cuda.is_bf16_supported())'
python -m pytest -q tests/test_pilot.py tests/test_mech.py
sha256sum -c data/manifests/SHA256SUMS
python -m src.preflight
python -m src.run_pilot "${MODE:-binding}"
