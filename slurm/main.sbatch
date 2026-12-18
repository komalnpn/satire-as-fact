#!/bin/bash
# Stage A/B steps, one right-sized job each (see docs/hpc_rules.md). Usage examples:
#   SHARDS=12 sbatch --array=0-11%2 --time=05:00:00 slurm/main.sbatch generate   # 12 shards x 10 entities, ≤2 at once; resumable (resume a subset with e.g. --array=0,4%2)
#   sbatch --time=00:30:00 slurm/main_cpu.sbatch corpus
#   sbatch --array=0-5%2 --time=<1.5x pilot fit+eval> slurm/main.sbatch fit   # 2 corpora x 3 seeds
#   sbatch --array=0-5%2 --time=01:00:00 slurm/main.sbatch extract
#   sbatch -c 8 --time=01:00:00 slurm/main_cpu.sbatch probes
#SBATCH --job-name=satire-main
#SBATCH -p nvidia
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=slurm/%x-%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "$PWD" in /scratch/*) ;; *) echo "Refusing to run outside /scratch: $PWD" >&2; exit 2;; esac
# Save our argument and clear "$@" first: a sourced script inherits the job's arguments, and the CRC
# activate script would read e.g. `generate` as an env name and exit (job 19662791 failed this way).
MODE="${1:-}"; set --
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
conda activate "${SATIRE_ENV:-/scratch/$USER/envs/satire-pilot}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME="$PWD/.hf_cache"
i="${SLURM_ARRAY_TASK_ID:-0}"
CORPORA=(A A A B B B); SEEDS=(1729 2718 3141 1729 2718 3141)
case "$MODE" in
  generate) python -m src.stagea generate --shard "$i" --shards "${SHARDS:?set SHARDS=12 (a resumed subset array has a smaller task count)}" ;;
  corpus)   python -m src.stagea corpus ;;
  fit)      : "${EPOCHS:?set EPOCHS=8 (main preregistration)}"; python -m src.stagea fit --corpus "${CORPORA[$i]}" --seed "${SEEDS[$i]}" --epochs "$EPOCHS" ;;
  extract)  python -m src.stageb extract --run "run-${CORPORA[$i]}-${SEEDS[$i]}" ;;
  probes)   python -m src.stageb probes ${PROBE_ARGS:-} ;;   # e.g. PROBE_ARGS="--max-layers 1 --out probes-slice.json"
  steer)    python -m src.stageb steer --run "run-${CORPORA[$i]}-${SEEDS[$i]}" ;;
  steer-summary) python -m src.stageb steer-summary ;;
  analyze)  python -m src.stagea analyze ;;
  *) echo "unknown step $MODE" >&2; exit 2 ;;
esac
