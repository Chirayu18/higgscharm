#!/bin/bash
# Submit prepared jobs (runner.py WITHOUT --submit) to the EosSubmit pool.
# The checkout, job files and logs live on EOS, which the standard schedds refuse.
# EosSubmit rules: condor_submit runs from inside an EOS directory and the `log`
# line may use $(ClusterId) only, so each .sub log line is rewritten to
# <logdir>/condor.$(ClusterId).log first (out/err keep $(ProcId)).
#
# usage: condor/submit_eos.sh <dir or .sub> [...]
#   e.g. condor/submit_eos.sh condor/hww_legacy_slim_ab_cr__legacy_A/2022preEE
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <dir or .sub> [...]" >&2; exit 2; }
source /etc/profile.d/modules.sh
module load lxbatch/eossubmit
find "$@" -name '*.sub' | sort | while read -r sub; do
    sub=$(readlink -f "$sub")
    sed -i -E 's#^(log[[:space:]]*=[[:space:]]*.*/)[^/]*\$\(ClusterId\)\.\$\(ProcId\)\.log[[:space:]]*$#\1condor.$(ClusterId).log#' "$sub"
    grep -q '^log.*\$(ProcId)' "$sub" && { echo "$sub: log line still uses \$(ProcId)" >&2; exit 1; }
    cluster=$(cd "$(dirname "$sub")" && condor_submit -terse "$(basename "$sub")" | head -1 | cut -d. -f1)
    echo "$cluster $sub"
done
