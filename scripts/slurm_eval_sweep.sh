#!/bin/bash
#SBATCH --job-name=eval_sweep
#SBATCH --time=01:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --gres=gpu:1 --mem=64G
#SBATCH --partition=boost_usr_prod
# Pass --account to sbatch if required.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "${CONDA_ROOT:-$(conda info --base)}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-reg3d}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Submit from the repository root. SLURM runs a copy of this script.
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

CONFIG="${1:-${CONFIG:-configs/test/indoor.yaml}}"
test -f "$CONFIG" || { echo "no such config: $CONFIG" >&2; exit 2; }
BENCH="${BENCH:-3DMatch}"
SAMPLE_LIST="${SAMPLE_LIST:-5000 2500 1000 500 250}"
EXP=$(grep -E '^\s+exp_dir:' "$CONFIG" | awk '{print $2}')
TMP="${TMPDIR:-/tmp}/ocfnet"
mkdir -p "$TMP"

# Reuse one inference pass for all sample counts.
RUN_CONFIG="$TMP/$(basename "${CONFIG%.yaml}")_sweep_$BENCH.yaml"
# The trajectory writer expects one estimate per pair.
sed -e "s|^  benchmark: .*|  benchmark: $BENCH|" \
    -e "s|^\(\s*\)batch_size: .*|\1batch_size: 1|" "$CONFIG" > "$RUN_CONFIG"
echo "########## $BENCH, dumping features once for samples: $SAMPLE_LIST"
python -u main.py "$RUN_CONFIG"

# Clear previous results for this benchmark to avoid mixing checkpoints.
rm -rf "snapshot/$EXP/est_traj/$BENCH"

MODEL=$(grep -E '^\s+model:' "$CONFIG" | awk '{print $2}')
if [ "$MODEL" = "OCFNet" ]; then EVAL=scripts/evaluate_ocfnet.py; else EVAL=scripts/evaluate_predator.py; fi
for N in $SAMPLE_LIST; do
  echo "########## $BENCH @ $N samples"
  python -u "$EVAL" --source_path "snapshot/$EXP/$BENCH" --n_points "$N" \
      --benchmark "$BENCH" --exp_dir "snapshot/$EXP/est_traj"
done
rm -rf "snapshot/$EXP/$BENCH"     # the dump is large and no longer needed
