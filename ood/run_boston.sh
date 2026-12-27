#!/usr/bin/env bash
# Boston-CVGL zero-shot evaluation, sequential, resumable. Run from anywhere; see ood/BOSTON_EVAL.md.
#   bash ood/run_boston.sh smoke              # original, E2, E9 on whatever data/Boston_CVGL holds (minutes)
#   bash ood/run_boston.sh full               # all 12 models, val + test, SY + CY (many hours)
#   bash ood/run_boston.sh full --batch 2 --workers 2 --limit 3000 --models original E2 E9   # any eval_boston.py option
# Re-running the same command skips finished runs and continues an interrupted one.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}; shift || true
PY=.venv/bin/python; BPY=.venv-boston/bin/python
export PYTHONWARNINGS=ignore TORCH_HOME=${TORCH_HOME:-$PWD/downloads/torch-cache}

case "$mode" in
  smoke) OUT=outputs/boston_cvgl/smoke; ARGS=(--models original E2 E9) ;;
  full)  OUT=outputs/boston_cvgl;       ARGS=(--require-full) ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
mkdir -p "$OUT"
if [ ! -e models/released/E9-C/best_pose_constrained.pth ]; then
  $PY -c "from huggingface_hub import snapshot_download as d; d('rohitmandapati/better-uav-cvgl', local_dir='models/released')"
fi
$BPY -m datasets.boston_cvgl.export_mosaic --years 2019 2021
$PY -u ood/eval_boston.py --out "$OUT" "${ARGS[@]}" "$@" 2>&1 | tee -a "$OUT/eval.log"
if [ "$mode" = smoke ]; then $PY ood/check_boston.py figures --out "$OUT"; fi
$PY ood/analyze_boston.py --out "$OUT"
