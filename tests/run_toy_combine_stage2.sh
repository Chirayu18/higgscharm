#!/bin/bash
# Stage 2 of the SYNTHETIC toy validation: arm A on readable seed-11 toy cards, render A+B,
# impacts/FitDiagnostics on the all-era full combined card of each arm.
#   run_toy_combine_stage2.sh <SRC> <WORK> <CMSSW_SRC>
set -uo pipefail
SRC=$1; WORK=$2; CMSSW_SRC=$3
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd "$CMSSW_SRC"; eval "$(scram runtime -sh)"; cd "$WORK"
L=$WORK/logs
CARDS=()
for E in 2022preEE 2022postEE 2023preBPix 2023postBPix; do CARDS+=(--card "$E=$WORK/toy_cards/toy_A_seed11/$E/datacard.txt"); done
python3 "$SRC/scripts/combine/run_expected_limits.py" --arm A --input_kind synthetic_toy "${CARDS[@]}" \
  --group y2022=2022preEE,2022postEE --group y2023=2023preBPix,2023postBPix \
  --modes full,rate_only,stat_only --mass 125 --output "$WORK/limits_toy_A_seed11" > "$L/limits_toy_A_seed11.log" 2>&1
echo "limits_A_seed11 rc=$?"; tail -n 23 "$L/limits_toy_A_seed11.log"
python3 "$SRC/scripts/combine/render_limits.py" --summary "$WORK/limits_toy_A_seed11/summary.json" \
  --summary "$WORK/limits_toy_B/summary.json" --groups 2022preEE,2022postEE,2023preBPix,2023postBPix,y2022,y2023,all \
  --title 'Toy A/B expected limits' --output "$WORK/limits_plot_toy_AB" > "$L/render_toy_AB.log" 2>&1
echo "render rc=$?"; tail -n 2 "$L/render_toy_AB.log"
for ARM in A_seed11 B; do
  python3 "$SRC/scripts/combine/run_impacts.py" --card "$WORK/limits_toy_$ARM/fits/full/all/combined.txt" \
    --input_kind synthetic_toy --mass 125 --r_min -5 --r_max 5 --asimov_r 1,0 --include_free_params --parallel 4 \
    --output "$WORK/impacts_toy_$ARM" > "$L/impacts_toy_$ARM.log" 2>&1
  echo "impacts_$ARM rc=$?"; tail -n 3 "$L/impacts_toy_$ARM.log"
done
