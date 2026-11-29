#!/bin/bash
# SYNTHETIC-toy software validation of the inference drivers with real Combine.
#   run_toy_combine_validation.sh <SRC> <WORK> <CMSSW_SRC>
# SRC: exported repository tree; WORK: existing dir holding toy_cards/ (outputs go
# to NEW subdirectories, refused if present); CMSSW_SRC: Combine CMSSW src area.
# Paths are passed as arguments, never interpolated into a shell string.
set -euo pipefail
SRC=$1; WORK=$2; CMSSW_SRC=$3
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd "$CMSSW_SRC"; eval "$(scram runtime -sh)"; cd "$WORK"
L=$WORK/logs
ERAS=(2022preEE 2022postEE 2023preBPix 2023postBPix)
for ARM in A B; do
  CARDS=()
  for E in "${ERAS[@]}"; do CARDS+=(--card "$E=$WORK/toy_cards/toy_$ARM/$E/datacard.txt"); done
  python3 "$SRC/scripts/combine/run_expected_limits.py" --arm "$ARM" --input_kind synthetic_toy \
    "${CARDS[@]}" --group y2022=2022preEE,2022postEE --group y2023=2023preBPix,2023postBPix \
    --modes full,rate_only,stat_only --mass 125 --output "$WORK/limits_toy_$ARM" > "$L/limits_toy_$ARM.log" 2>&1 \
    || echo "limits_$ARM rc=$?"
  tail -n 16 "$L/limits_toy_$ARM.log"
done
python3 "$SRC/scripts/combine/render_limits.py" --summary "$WORK/limits_toy_A/summary.json" \
  --summary "$WORK/limits_toy_B/summary.json" --groups 2022preEE,2022postEE,2023preBPix,2023postBPix,y2022,y2023,all \
  --title 'Toy A/B expected limits' --output "$WORK/limits_plot_toy" > "$L/render_toy.log" 2>&1 || echo "render rc=$?"
tail -n 2 "$L/render_toy.log"
# boundary refusal with real Combine: r_max far below the expected limit
python3 "$SRC/scripts/combine/run_expected_limits.py" --arm A --input_kind synthetic_toy \
  --card "2022preEE=$WORK/toy_cards/toy_A/2022preEE/datacard.txt" --modes stat_only --r_max 0.01 \
  --output "$WORK/limits_toy_boundary_negative" > "$L/limits_toy_boundary_negative.log" 2>&1 \
  && echo "UNEXPECTED: boundary run passed" || echo "boundary negative rc=$? (expected 2)"
ls "$WORK/limits_toy_boundary_negative"
