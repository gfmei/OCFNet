#!/bin/bash
#SBATCH --job-name=ocfnet_indoor
# Set the time limit, QoS and partition to match the cluster.
#SBATCH --time=2-08:05:05
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --gres=gpu:1 --mem=128G
#SBATCH --partition=boost_usr_prod
# Pass --account to sbatch if required. Successor jobs inherit the account.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --signal=B:USR1@600
set -euo pipefail
source "${CONDA_ROOT:-$(conda info --base)}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-reg3d}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Submit from the repository root. SLURM runs a copy of this script.
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# A positional argument takes precedence over CONFIG.
TRAIN_CONFIG="${1:-${CONFIG:-configs/train/predator_indoor.yaml}}"
test -f "$TRAIN_CONFIG" || { echo "no such config: $TRAIN_CONFIG" >&2; exit 2; }
EXP=$(grep -oP '(?<=exp_dir: ).*' "$TRAIN_CONFIG")
LAST="snapshot/$EXP/checkpoints/model_last.pth"
MAX_EPOCH=$(grep -oP '(?<=max_epoch: )[0-9]+' "$TRAIN_CONFIG")
[ -n "${SLURM_JOB_ID:-}" ] && scontrol update JobId="$SLURM_JOB_ID" JobName="$EXP" 2>/dev/null
echo "training with $TRAIN_CONFIG -> snapshot/$EXP (to epoch $MAX_EPOCH)"

# On USR1, submit a successor to resume from the latest epoch checkpoint.
# Set CHAIN=0 to disable automatic submission.
if [ -f "$LAST" ]; then
  DONE=$(python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" "$LAST")
  if [ "$DONE" -ge "$MAX_EPOCH" ]; then
    echo "already at epoch $DONE of $MAX_EPOCH -- nothing to do"; exit 0
  fi
  echo "resuming from epoch $DONE"
fi

on_time_limit() {
  echo "time limit approaching, queueing a successor to resume this run"
  if [ "${CHAIN:-1}" = 1 ]; then
    # Save submission status with the checkpoint in case SLURM truncates stdout.
    CHAINLOG="snapshot/$EXP/chain.log"
    for attempt in 1 2 3; do
      NEXT=$(sbatch --parsable --job-name="$SLURM_JOB_NAME" \
             ${SLURM_JOB_ACCOUNT:+--account="$SLURM_JOB_ACCOUNT"} \
             scripts/slurm_train_indoor.sh "$TRAIN_CONFIG" 2>&1)
      if [ $? -eq 0 ] && [ -n "$NEXT" ]; then
        echo "$(date -Is) $SLURM_JOB_ID -> successor $NEXT" | tee -a "$CHAINLOG"
        break
      fi
      echo "$(date -Is) $SLURM_JOB_ID attempt $attempt failed: $NEXT" | tee -a "$CHAINLOG" >&2
      [ "$attempt" = 3 ] && echo "WARNING: no successor queued, resubmit by hand" \
        | tee -a "$CHAINLOG" >&2
      sleep 20
    done
  fi
  kill "$PY" 2>/dev/null
  exit 0
}
trap on_time_limit USR1

python -u main.py "$TRAIN_CONFIG" &
PY=$!
wait "$PY"
