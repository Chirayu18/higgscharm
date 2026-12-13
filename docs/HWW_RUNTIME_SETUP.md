# Shared HWW runtime files

The `worker/htoww-train-run-simplify` branch supplies the exact negrw v2 bundle,
both lepton-MVA ONNX files, four muon-HWW efficiency JSONs, two Yukawa scale-weight
tables, and the complete historical arm-A/arm-B registered model directories.
Their original bytes, including model manifests and input provenance, are preserved.
Chirayu explicitly requested public inclusion of these additional files on 10 December
2026. This inclusion does not assign a new blanket licence to unrelated payloads.

Run commands from the repository root. Verify the files without loading any pickle:

```bash
git clone --branch worker/htoww-train-run-simplify --single-branch \
  https://github.com/Chirayu18/higgscharm.git higgscharm
cd higgscharm
python3 scripts/check_bundled_assets.py
```

`docs/HWW_BUNDLED_ASSETS.json` records exact SHA256, byte size, original source and
usage for all 28 bundled files. Source AFS paths inside that manifest and the
historical training metadata are provenance records; they are not paths to fetch
at runtime. Calibration/model contents were not regenerated or changed.

## lxplus

Use the existing coffea environment described in `HWW_RUNBOOK.md` (Python 3.10,
coffea 0.7.30, sklearn 1.7.2, ONNX Runtime 1.23.2). Use the b-hive environment for
training/export and CMSSW/Combine for fits. The historical container name is:

```bash
IMAGE=/cvmfs/unpacked.cern.ch/registry.hub.docker.com/coffeateam/coffea-base-almalinux9:0.7.30-py3.10
hwwpy() {
  apptainer exec -B /afs -B /cvmfs -B /eos -B /tmp -B /run/user \
    --env PYTHONNOUSERSITE=1,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1 \
    "$IMAGE" python3 "$@"
}
hwwpy scripts/check_bundled_assets.py
hwwpy runner.py --help
```

The six calibration files are now at the exact `analysis/data/muon_HWW/` and
`analysis/data/lhe_yukawa/` locations already read by the loaders. They no longer
need copying from Chirayu's private AFS checkout. Electron-HWW SFs, NNLOPS and
H+c flavour-scheme shape weights are also already in the repository.

Standard detector corrections remain on the exact dated CVMFS paths in
`analysis/corrections/correctionlib_files.py`. The four 2D c-tag files remain at
`/eos/cms/store/group/phys_higgs/cmshgg/ingredients/{2022,2023}/2D_HF_Tagging/`.
They are group-EOS files, not personal AFS/EOS dependencies; an account must have
permission to read them. They are not newly redistributed by this change. Casa
execution is untested and requires access to or exact local copies of these
external corrections, with the corresponding configured paths adjusted.

Actual fileset JSONs, NanoAOD input access, a valid CMS proxy and an authorised
output directory/quota remain prerequisites. A fresh clone cannot establish those
account-specific conditions. No jobs are submitted by these setup checks.

## Historical classifiers and fresh models

The workflow now points at repository copies:

- Arm A: `analysis/data/models/bhive_prod_20261112_sol/A/registered_20261113/meta.yaml`
- Arm B: `analysis/data/models/bhive_prod_20261112_sol/B/registered_20261116/meta.yaml`

These are the **historical tagged-selection models**, explicitly marked STALE in
the workflow. They are available for the existing diagnostic comparison path;
they are not fresh models for the current no-tag selection. Feature/class/fold and
ONNX-checksum guards remain enabled. Do not edit their original manifest hashes.

For diagnostic scoring of already merged TRAIN trees, explicitly select one:

```bash
hwwpy scripts/mva/run_inference.py -w hww_legacy_slim_ab -y 2022postEE --arm A \
  --output_root "$ROOT" \
  --model_manifest analysis/data/models/bhive_prod_20261112_sol/A/registered_20261113/meta.yaml
```

Outputs retain the `_STALE` label. Diagnostic limits, if deliberately requested,
require the existing explicit `--allow_stale_model` option. They are not current
physics results.

For the fresh-model recipe, train/export/register into `$ROOT/registered_A/` or
`$ROOT/registered_B/` first. With an output root, lookup continues to require that
campaign registration and never silently falls back to the historical models.

## b-hive source for training

The workflow's b-hive default is now the sibling `../b-hive`, not Chirayu's
personal EOS checkout. Use the published source branch (repository access required):

```bash
# From the parent directory of higgscharm, if a b-hive checkout is not already present:
git clone --branch worker/htoww-publish-training --single-branch \
  https://github.com/Chirayu18/b-hive.git b-hive
git -C b-hive rev-parse HEAD
# Recorded source head: 4fef173607b88c4b9294a565a07f2c97360e8a0d
```

For another location, use the existing `--bhive_src /absolute/path/to/b-hive`
option in `scripts/mva/bhive_slim_training_jobs.py`; optional `--bhive_commit`
pins its revision. The clean-source guard remains enabled. Follow that repository's
own environment setup. Cloning and asset setup do not train or submit anything.
