#!/usr/bin/env bash
#SBATCH --partition=novas
#SBATCH --nodelist=novas04
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=300G
#SBATCH --exclusive

set -Eeuo pipefail
RUN="${1:?Missing run}"
REPO="${2:?Missing source checkout}"
PROOF="${3:?Missing login validation}"
SHA="${4:?Missing source SHA}"
THRESHOLD="${5:?Missing bunch threshold}"
REUSE="${6:-}"
source "$HOME/apps/env/multichannel_lfmetrics_lynx.sh"
export PYTHONPATH="$REPO/src" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$RUN/post/publication_${SHA:0:8}_e${THRESHOLD}_${SLURM_JOB_ID}"
OPTIONS=()
if [[ -n "$REUSE" ]]; then OPTIONS+=(--reuse "$REUSE"); fi
python -B "$REPO/examples/lynx/run_publication_analysis.py" "$RUN" \
    --output "$OUT" --source-validation "$PROOF" --source-sha "$SHA" \
    --workers 2 "${OPTIONS[@]}"
