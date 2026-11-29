#!/bin/bash
# Stage 3 SYNTHETIC toy validation (toy v2 cards, final tool versions):
# cmsenv audit (PyROOT readability) -> limits A,B (3 modes, stability rerun) -> render ->
# impacts A,B -> cmsenv Combine unit tests (incl. the rMax-instability negative on toy v1).
#   run_toy_combine_stage3.sh <SRC> <WORK> <CMSSW_SRC>
set -uo pipefail
SRC=$1; WORK=$2; CMSSW_SRC=$3
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd "$CMSSW_SRC"; eval "$(scram runtime -sh)"; cd "$WORK"
L=$WORK/logs
ERAS=(2022preEE 2022postEE 2023preBPix 2023postBPix)
for ARM in A B; do
  CARDS=(); for E in "${ERAS[@]}"; do CARDS+=(--card "$E=$WORK/toy_cards/toy_${ARM}_v2/$E/datacard.txt"); done
  python3 "$SRC/scripts/combine/audit_cards.py" --arm "$ARM" --policy "$WORK/toy_policy.yaml" --root_check require \
    --plots --output "$WORK/audit_v2_$ARM" "${CARDS[@]}" > "$L/audit_v2_$ARM.log" 2>&1
  rc=$?; echo "audit_v2_$ARM rc=$rc"; tail -n 1 "$L/audit_v2_$ARM.log"
  [ $rc -eq 0 ] || { echo "STOP: audit failed for $ARM"; continue; }
  python3 "$SRC/scripts/combine/run_expected_limits.py" --arm "$ARM" --input_kind synthetic_toy "${CARDS[@]}" \
    --group y2022=2022preEE,2022postEE --group y2023=2023preBPix,2023postBPix \
    --modes full,rate_only,stat_only --mass 125 --output "$WORK/limits_v2_$ARM" > "$L/limits_v2_$ARM.log" 2>&1
  echo "limits_v2_$ARM rc=$?"; tail -n 23 "$L/limits_v2_$ARM.log"
done
python3 "$SRC/scripts/combine/render_limits.py" --summary "$WORK/limits_v2_A/summary.json" \
  --summary "$WORK/limits_v2_B/summary.json" --groups 2022preEE,2022postEE,2023preBPix,2023postBPix,y2022,y2023,all \
  --title 'Toy v2 A/B expected limits' --output "$WORK/limits_plot_v2_AB" > "$L/render_v2_AB.log" 2>&1
echo "render_v2 rc=$?"; tail -n 1 "$L/render_v2_AB.log"
for ARM in A B; do
  python3 "$SRC/scripts/combine/run_impacts.py" --card "$WORK/limits_v2_$ARM/fits/full/all/combined.txt" \
    --input_kind synthetic_toy --mass 125 --r_min -5 --r_max 5 --asimov_r 1,0 --include_free_params --parallel 4 \
    --output "$WORK/impacts_v2_$ARM" > "$L/impacts_v2_$ARM.log" 2>&1
  echo "impacts_v2_$ARM rc=$?"; tail -n 2 "$L/impacts_v2_$ARM.log"
done
cd "$SRC"
HTOWW_TOY_CARDS=$WORK/toy_cards HTOWW_TOY_A=toy_A_v2 HTOWW_TOY_B=toy_B_v2 \
HTOWW_DEGENERATE_CARD=$WORK/toy_cards/toy_A_seed11/2023postBPix/datacard.txt \
  python3 -m unittest tests.test_slim_inference.TestCombineToy -v > "$L/unit_cmsenv_combine_v2.log" 2>&1
echo "unit_cmsenv rc=$?"; grep -E '\.\.\. |^Ran|^OK|^FAILED' "$L/unit_cmsenv_combine_v2.log"
echo STAGE3_DONE
