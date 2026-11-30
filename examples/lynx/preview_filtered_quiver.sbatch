#!/usr/bin/env bash
#SBATCH --partition=novas
#SBATCH --nodelist=novas01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -Eeuo pipefail
[[ "$#" -eq 6 ]]
RUN="$1" REPO="$2" PIN="$3" BASE="$4" CACHE="$5" PROOF="$6"
source "$HOME/apps/env/multichannel_lfmetrics_lynx.sh"
export PYTHONPATH="$REPO/src" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$RUN/post/quiver_filtered_$SLURM_JOB_ID"
python -B -m lfmetrics.cli render-publication-frames "$RUN" \
    --ids "$BASE/selection/final_bunch_ids.npy" --output-dir "$OUT" \
    --case-label "HARD i017 c000, E>=100 MeV" --workers 2 \
    --magnetic-style filtered --particle-cache-dir "$CACHE" \
    --require-particle-cache --steps 6600 8400
python -B - "$OUT" "$PIN" "$PROOF" <<'PY'
import json
import sys
import tarfile
from pathlib import Path
out = Path(sys.argv[1])
summary = json.loads((out / "batch_summary.json").read_text())
assert [frame["step"] for frame in summary["frames"]] == [6600, 8400]
assert all(frame["status"] == "rendered" and frame["performance"]["cache_hit"]
           for frame in summary["frames"])
(out / "preview_provenance.json").write_text(json.dumps({
    "status": "PASS", "analysis_sha": sys.argv[2],
    "source_validation": sys.argv[3], "magnetic_style": "filtered",
    "reference_times_fs": [433.67, 551.95], "require_particle_cache": True,
}, indent=2) + "\n")
archive = Path.home() / "mna_exports/multichannel_hard_quiver_filtered_20261130.tar.gz"
archive.parent.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive, "w:gz") as package:
    package.add(out, arcname="hard_quiver_filtered")
print(f"PREVIEW_PASS\nOUT={out}\nARCHIVE={archive}", flush=True)
PY
