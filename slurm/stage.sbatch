#!/bin/bash
# Download the pinned model revisions into models/ as a CPU job (network-bound; no GPU).
# Chain after setup_env: sbatch --dependency=afterok:<env job> slurm/stage.sbatch
#SBATCH --job-name=satire-stage
#SBATCH -p compute
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o slurm/%x-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "$PWD" in /scratch/*) ;; *) echo "Refusing to run outside /scratch: $PWD" >&2; exit 2;; esac
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
conda activate "${SATIRE_ENV:-/scratch/$USER/envs/satire-pilot}"
export HF_HOME="$PWD/.hf_cache" TOKENIZERS_PARALLELISM=false
python -m src.stage
ls -la models/ data/manifests/
echo STAGE_DONE_OK
