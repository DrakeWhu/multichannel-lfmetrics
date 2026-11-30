#!/usr/bin/env bash
#SBATCH --partition=novas
#SBATCH --nodelist=novas04
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=300G
#SBATCH --exclusive
set -Eeuo pipefail
RUN="${1:?}" REPO="${2:?}" PROOF="${3:?}" SHA="${4:?}"
REUSE="${5:?}" THRESHOLD="${6:?}" CACHE="${7:?}"
source "$HOME/apps/env/multichannel_lfmetrics_lynx.sh"
export PYTHONPATH="$REPO/src" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$RUN/post/publication_${SHA:0:8}_e${THRESHOLD}_${SLURM_JOB_ID}"
WORKERS=$(python -B "$REPO/examples/lynx/choose_replot_workers.py" "$RUN" "$CACHE")
printf '[LYNX] render_workers=%s (two for raw input; four for a complete display cache)\n' "$WORKERS"
python -B "$REPO/examples/lynx/run_publication_analysis.py" "$RUN" \
    --reuse "$REUSE" --rerender --output "$OUT" \
    --source-validation "$PROOF" --source-sha "$SHA" --workers "$WORKERS" \
    --magnetic-style circulation --particle-cache-dir "$CACHE"
