#!/bin/bash
# Build the pilot conda env as a CPU job (CRC conda-migrate page recommends large env work run via sbatch,
# not on login nodes). Needs internet on compute nodes: confirm with the net-test job first.
#SBATCH --job-name=satire-env
#SBATCH -p compute
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o slurm/%x-%j.out
# No `set -u`: the CRC Miniconda activate.d hooks reference unset variables (MKL_INTERFACE_LAYER).
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "$PWD" in /scratch/*) ;; *) echo "Refusing to run outside /scratch: $PWD" >&2; exit 2;; esac
ENV=/scratch/$USER/envs/satire-pilot
export CONDA_PKGS_DIRS=/scratch/$USER/.conda_pkgs PIP_CACHE_DIR=/scratch/$USER/.pip_cache
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
# Remove a partial env left by the stopped login-node build (this path only).
if [ -d "$ENV" ]; then conda env remove -y -p "$ENV" || rm -rf "$ENV"; fi
conda create -y -p "$ENV" python=3.11 pip
conda activate "$ENV"
pip install -r requirements.lock
pip check
mkdir -p data/manifests
pip freeze > data/manifests/cluster-environment.txt
python -c 'import sys, torch, transformers; print(sys.version.split()[0], torch.__version__, transformers.__version__)'
conda clean -a -y
pip cache purge
echo SETUP_DONE_OK
