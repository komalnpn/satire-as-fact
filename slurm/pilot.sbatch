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
python -m src.make_entities
python -m src.build_eval
if [[ "${1:-binding}" == packet ]]; then
    python -m src.generate_docs packet
    python -m src.make_blind_packet
    exit 0
fi
python -m src.generate_docs binding
python -m src.build_corpus
sha256sum -c data/manifests/SHA256SUMS
run_fit() {
    local mode="$1"
    if [[ ! -f results/$mode/train.json ]]; then
        # Keep interrupted outputs without consuming a scientific retry.
        if [[ -d results/$mode ]]; then mv "results/$mode" "results/$mode.interrupted.$(date +%s)"; fi
        python -m src.train_lora "$mode"
    fi
    if [[ ! -f results/$mode/eval.json ]]; then python -m src.score_eval "$mode"; fi
}
run_fit smoke
run_fit pilot
status=0
python -m src.analyze pilot || status=$?
if [[ $status == 3 ]]; then
    run_fit retry
    python -m src.analyze retry
else
    exit "$status"
fi
