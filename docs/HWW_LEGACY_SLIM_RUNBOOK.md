> Current branch: [runtime setup and bundled files](HWW_RUNTIME_SETUP.md). The six calibration files and historical models are now bundled. Earlier source-publication asset-restoration sections below describe the historical omission boundary. Use TRAIN/RUN, not the removed `legacy_slim` mode.

# HWW no-tag legacy-slim reproduction runbook

## Current TRAIN recipe (9 December 2026)

The TRAIN/RUN continuation supersedes the standalone `legacy_slim` commands in the
historical snapshot below. TRAIN writes the slim nominal and object-shift trees;
hDamp alternatives are included by the main workflow and are nominal-only. RUN
continues to read NanoAOD with a registered model. Both routes retain the existing
physics configuration. This section gives the requested arm-A TRAIN route.

**Execution is pending.** Before production, require a valid CERN proxy, a new
approved `$ROOT` with sufficient byte and file capacity (including merging and
training), a clean source commit, frozen asset/input hashes, reviewed changed-path
pilots, and successful queue/history plus output/receipt checks. Do not submit
these commands into an existing campaign. Current proxy/capacity failures are
recorded in the private operational PR, not overridden by this recipe.

Run production/merging/inference/cards from this checkout in the established
coffea image. `$ROOT` is an absolute, newly versioned approved CERN output root.
The bounded campaign uses 3 input files per job, 2 CPUs and 6000 MB, rather than
relying on the older runner defaults. Prepare and verify the ads without
`--submit` before the guarded launch. For all four eras, the production commands
are:

```bash
python3 runner.py -w hww_legacy_slim_ab -y 2022preEE --mode train --nfiles 3 --memory 6000 --eos --output_root "$ROOT" --submit
python3 runner.py -w hww_legacy_slim_ab -y 2022postEE --mode train --nfiles 3 --memory 6000 --eos --output_root "$ROOT" --submit
python3 runner.py -w hww_legacy_slim_ab -y 2023preBPix --mode train --nfiles 3 --memory 6000 --eos --output_root "$ROOT" --submit
python3 runner.py -w hww_legacy_slim_ab -y 2023postBPix --mode train --nfiles 3 --memory 6000 --eos --output_root "$ROOT" --submit
```

After every partition succeeds, merge each era. The merger checks the frozen job
lists and refuses a job from another output root. It refuses existing merged
outputs by default. Keep the campaign's prepared `condor/` files with its source;
use `--jobs_dir` if they were staged elsewhere.

```bash
python3 run_postprocess.py -w hww_legacy_slim_ab -y 2022preEE --mode train --output_root "$ROOT"
python3 run_postprocess.py -w hww_legacy_slim_ab -y 2022postEE --mode train --output_root "$ROOT"
python3 run_postprocess.py -w hww_legacy_slim_ab -y 2023preBPix --mode train --output_root "$ROOT"
python3 run_postprocess.py -w hww_legacy_slim_ab -y 2023postBPix --mode train --output_root "$ROOT"
python3 scripts/mva/split_slim.py -w hww_legacy_slim_ab --arm A --input_root "$ROOT" --output "$ROOT/train_A"
python3 scripts/mva/bhive_slim_training_jobs.py -w hww_legacy_slim_ab --split "$ROOT/train_A"
condor_submit "$ROOT/train_A/folds.sub"
```

The split consumes all completed eras together; data and configured hDamp
alternatives never enter training. b-hive settings come from `inference` in the
workflow YAML. Its path points at the clean published checkout. The generator
captures that checkout's actual commit automatically and fold/export jobs refuse
a changed commit or dirty tree. Five folds use the established class-only loss,
seed and training recipe. The public entry points in `train_A/` are links to the
non-overwriting generated job package in `train_A/jobs/`.

After all five fold jobs succeed, run export in the b-hive environment, then
registration (its generated script uses the analysis container):

```bash
bash "$ROOT/train_A/export.sh"
bash "$ROOT/train_A/register.sh"
```

Registration creates `$ROOT/registered_A/meta.yaml` and the five ONNX files only
after checkpoint/split provenance and ONNX parity pass. Inference given this root
requires its registration; it never silently falls back to an old YAML model.
For each of the four eras, use the following inference and card commands (shown
for postEE):

```bash
python3 scripts/mva/run_inference.py -w hww_legacy_slim_ab -y 2022postEE --arm A --output_root "$ROOT"
python3 scripts/combine/make_combine_inputs.py -w hww_legacy_slim_ab -y 2022postEE --arm A --output_root "$ROOT"
```

`--input_root` remains an alias for these two commands. Every stored tree is scored
with its event's held-out fold. Full generated signed sums, configured nuisance
applicability, negrw selected-yield normalization and the arm-A scheme shape remain
mandatory. No missing calibration or final-card theory input may be invented.
Audit all referenced ROOT objects with server-side PyROOT and check the complete
four-era card/policy/nuisance inventory before fitting. Stale-model analysis cards
are refused before any Combine command.

In the established Combine CMSSW environment, run:

```bash
python3 scripts/combine/run_expected_limits.py --arm A --input_root "$ROOT"
```

This discovers the arm-A cards and runs blinded expected limits in full,
rate-only and stat-only modes, per era, per year and for all available eras.
Verify that all four requested eras are present before calling a combined result
complete. Successful fits must pass convergence, quantile and independent-rMax
stability checks. The command computes no observed limit; its internal Combine
mass label does not change the configured Higgs normalization convention.

The historical software tests and models below are retained as provenance. They
are not the new no-tag model, card or limit result.


Operational snapshot: 29 November 2026. Analysis source: PR [#2](https://github.com/Chirayu18/higgscharm/pull/2), initial framework baseline `ac15008`, with subsequent writer/inference fixes recorded below; b-hive source: PR [#1](https://github.com/Chirayu18/b-hive/pull/1), `4fef173607b88c4b9294a565a07f2c97360e8a0d`. Record the exact analysis commit used in every new campaign. The slim writer staged for the pilots is `4442ff5daf8d1b183c48b8261fc37e6310ca1d4a`; later framework commits add consumers, not a replacement pilot production.

## What exists

| Deliverable | Current evidence |
| --- | --- |
| No-tag schema-3 writer | Five real pilots completed: 4FS signal, DY, tt, data, tt hDamp |
| Reader, input-manifest builder, split, scoring/cards | Published; synthetic tests and incomplete real-pilot readback |
| b-hive training, export and registration bridge | Published; five-fold one-epoch CPU synthetic arm-A run completed |
| Full no-tag production | Not submitted: proxy and storage gates fail |
| Real no-tag A/B models, scored cards, limits and plots | Do not exist yet |
| Historical tagged A/B models and limits | Exist; cannot substitute for new no-tag artifacts |

This is a reproduction guide with explicit prerequisites. Commands below for full production, training and inference are pending until their inputs exist. Software checks do not establish physics closure, calibration validity or a completed analysis.

## Physics and storage contract

There is no reconstructed c-tag threshold. At least one good candidate jet is required: pT >20 GeV, |eta| <2.4, tight-lepton-veto ID and deltaR from selected leptons >0.4. The candidate remains the maximum-CvL jet, with the existing features, lepton selection/MVA and candidate-based 2D SF. This work does not redesign the calibration or ranking. There is one `SR_hplusc` plus five argmax control regions, with no reconstructed c-jet multiplicity split.

The old tt free-rate, `no_theory: [tt]` and luminosity treatment is retained. The top-pT correction and its nuisance remain enabled. `no_theory` suppresses tt scale/PS, not top-pT. Use the explicit card policy `scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml`: the approved background set has shape-only scales; signal scale variations retain rate and shape. The older `legacy_slim.yaml` is not this policy.

Schema-3 V+jets physics weights already contain `abs(signed_weight)*g_v2`. Do not apply negrw again. Signed originals, scores/spreads, model hash and applied-policy metadata remain available. At the sample/era template merge, retain the existing selected-yield normalization: signed selected nominal sum divided by corrected selected nominal sum; ensemble Up/Down use their own corrected denominator. Full generated signed sums, including zero-selection chunks, set luminosity/cross-section normalization. The approved v2 model SHA256 is `af53567ccfeddeef94c1fa62b3a6ed3c1285937919ced3f7705c565b819155cb`. Closure is still a diagnostic/uncertainty-coverage check.

Both signal options use the same inclusive slim production and separate offline arm selection and training:

* **A:** central all-4FS, with the approved 3FS/4FS shape nuisance required.
* **B:** complementary 4FS GEN0 plus 3FS GEN>=1, using full-preselection signed sums and scheme normalization. GEN c jets are AK4 GenJets with hadronFlavour 4, pT >10 GeV and |eta| <2.5. This is an explicit sample partition; do not conflate it with the older stitching-by-reweighting method or claim residual scheme uncertainty is proved zero.

Train one model registry per arm. Old medium-tag models have incompatible selection provenance. Five-fold scoring uses each event only in its held-out fold. Data and hDamp alternatives do not enter nominal training.

## Access, source and environment

Use the existing CERN connection and credentials; renew the CMS proxy in a CERN terminal, never in chat. Inventory found all four candidate proxies expired. The campaign launcher requires >=48 h remaining, with 192 h preferred. Jobs read the configured AFS proxy in place.

The output estimate is rough: approximately 0.52 TB and 6.6 million files for 244 entries, 14,124 partitions and 42,158 files. Personal EOS had approximately 0.232 TB and 2,556,536 files free. These values come from `evidence/storage_estimate.json`, not a completed campaign. Both capacity and file quota must pass. A different destination requires a new preparation stage because frozen job files contain output paths. AFS had approximately 304 MB free against a roughly 140 MB log estimate. Do not delete previous outputs to make room without authorization.

Restore source in a new checkout, pin the revision and restore the external assets described in [HWW_RUNBOOK.md](HWW_RUNBOOK.md) and `HWW_EXTERNAL_ASSETS.json`. Validate their hashes. Use the existing processing image:

```text
/cvmfs/unpacked.cern.ch/registry.hub.docker.com/coffeateam/coffea-base-almalinux9:0.7.30-py3.10
```

Bind `/afs`, `/eos`, `/cvmfs`, `/tmp` and `/run/user`; set `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1` and one OpenMP/BLAS thread. Run analysis commands below from the pinned analysis checkout in this container. Use the established b-hive environment for training/export, not a generic pip environment.

The shared `/eos/user/c/cgupta/HToWW/b-hive` checkout is dirty and differs from published PR1. A clean clone pinned at `4fef173` is staged at `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/bhive_src_4fef173`. Generated jobs refuse dirty or mismatched b-hive source. Its `setup.sh` is incompatible with `set -u`; the generator handles setup explicitly and calls `law index`.

## Stage 1: production and frozen evidence

Prepared source/scripts/jobs/logs:
`/afs/cern.ch/user/c/cgupta/legacy_slim_noctag_20261129`.
The `src` checkout is detached at writer `4442ff5`, with external assets/filesets hash-checked against the source.

Outputs and evidence: [CERNBox campaign](https://cernbox.cern.ch/files/spaces/eos/user/c/cgupta/HToWW/legacy_slim_noctag_20261129), corresponding EOS path `/eos/user/c/cgupta/HToWW/legacy_slim_noctag_20261129`.

The `production/` directory is empty. Five pilot jobs 9821426–9821430 completed; `pilot_submitted.jsonl` records their submission. The pilots use the real frozen partition files with replica URLs redirected to readable CERN EOS copies. They do not validate grid access. 3FS and W+jets were not piloted because their remote replicas require the expired proxy.

| Pilot, 2022postEE | Entries | Nominal selected | Object shifts |
| --- | ---: | ---: | ---: |
| 4FS HplusCharm | 304323 | 2719 | 16 |
| DYto2L_2Jets_50 | 599305 | 36 | 16 |
| TTto2L2Nu | 194266 | 11660 | 16 |
| MuonEG data | 1586760 | 3453 | 8 |
| TTto2L2Nu_Hdamp418 | 2717376 | 164639 | 16 |

Author-reported pilot validation is in `evidence/pilots_validated.json`: input entries, per-chunk/shift row counts, fold consistency, selection hash, negrw application and full generated sums. Read the evidence rather than treating a successful exit alone as validation. Data contains lepton shifts only; MC has jet/MET/lepton shifts. 2022preEE/postEE share `_2022` names and the 2023 eras share `_2023` names.

Important evidence files under that root:

```text
evidence/production_expected_partitions.jsonl
evidence/production_prepared.json
evidence/required_object_shifts.json
evidence/pilots_validated.json
evidence/storage_estimate.json
evidence/pilot_reader_inventory_hww_legacy_slim_ab.json
evidence/pilot_reader_inventory_hww_legacy_slim_ab_hdamp.json
evidence/SHA256SUMS
```

After proxy renewal and a storage decision, run the prepared `launch_campaign.py` preflight from the campaign directory. Review its destination and inventory before `--submit`. The launcher records one submission and refuses duplicate launch. If the destination changes, regenerate a new versioned stage first. Full nominal and separate hDamp outputs must complete before downstream consumption. Never use a pilot inventory as the full campaign inventory.

## Stage 2: complete input manifest

Use the committed builder, derived from frozen Condor partitions rather than a glob of whatever completed. For the prepared campaign, first confirm the actual `condor/` and `--output_root` paths in `production_prepared.json`:

```bash
python3 scripts/mva/build_slim_input_manifest.py \
  -w hww_legacy_slim_ab \
  --eras 2022preEE 2022postEE 2023preBPix 2023postBPix \
  --jobs_dir "$HWW_FROZEN_CONDOR" --output_root "$HWW_OUTPUT_ROOT" \
  --output "$HWW_NEW_STAGE/inputs_slim.json"
```

Variables in this guide are task-specific paths set by the operator after inspecting the frozen evidence. `HWW_NEW_STAGE` must be a new writable directory. Do not point it at an existing campaign's outputs.

The builder preserves zero-selection markers and refuses missing/orphan markers, orphan shard directories, duplicate/aliased paths and paths outside the output root. It writes a SHA256 sidecar. The reader checks each partition's files, chunks, rows, weights and configured MC shift inventory. Build a separate manifest for `hww_legacy_slim_ab_hdamp` using its frozen jobs. No manifest or coverage exception may hide missing samples. The real pilot currently refuses splitting because 45 expected samples are absent.

## Stage 3: nominal folds and b-hive training

Run separately for `A` and `B`, using the same complete nominal input manifest:

```bash
python3 scripts/mva/split_slim.py -w hww_legacy_slim_ab \
  --input_manifest "$HWW_NEW_STAGE/inputs_slim.json" \
  --eras 2022preEE 2022postEE 2023preBPix 2023postBPix \
  --arm A --output "$HWW_NEW_STAGE/split_A" \
  --card_policy scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml

python3 scripts/mva/bhive_slim_training_jobs.py -w hww_legacy_slim_ab \
  --split "$HWW_NEW_STAGE/split_A" \
  --bhive_src "$HWW_CLEAN_BHIVE" \
  --bhive_commit 4fef173607b88c4b9294a565a07f2c97360e8a0d \
  --data_path "$HWW_NEW_STAGE/bhive_A" --analysis_src "$PWD" \
  --output "$HWW_NEW_STAGE/train_A"
```

Use absolute paths. For B, replace the arm and A-specific output paths. Record split/input hashes, source commit and generated `training_jobs.json`. The recipe is 30 epochs, seed 20261112, class weighting, five folds, one GPU/four CPUs/24 GB per job, flavour `tomorrow`. Physics-study weights are not silently substituted for the established unweighted class-count training prescription. The generator writes jobs but does not submit them:

```bash
condor_submit "$HWW_NEW_STAGE/train_A/folds.sub"
```

After all five folds complete successfully, run the generated `export.sh` in the b-hive environment, then `register.sh` in the analysis environment as instructed in those files. They bind exports to checkpoints, split filelists, feature/class order, seeds/config hashes, arm, eras, schema and input manifest. Registration requires completed training provenance and ONNX parity. Do not use a diagnostic-model bypass for production.

Publish checkpoints, ONNX files, registry/meta, split/export/training manifests and hashes together on EOS. A browser URL is not a public share or proof that another user can access it. Real production models remain pending; do not fill those links with the synthetic smoke models.

## Stage 4: held-out scoring and cards

Score each era and each arm separately. First score the separate hDamp workflow with the same nominal registry:

```bash
python3 scripts/combine/score_slim.py -w hww_legacy_slim_ab_hdamp \
  --nominal_workflow hww_legacy_slim_ab --score_only \
  -y 2022postEE --arm A --input_manifest "$HWW_HDAMP_INPUTS" \
  --model_manifest "$HWW_MODEL_A" --output "$HWW_NEW_STAGE/hdamp_A_2022postEE" \
  --card_policy scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml

python3 scripts/combine/score_slim.py -w hww_legacy_slim_ab \
  -y 2022postEE --arm A --input_manifest "$HWW_NEW_STAGE/inputs_slim.json" \
  --model_manifest "$HWW_MODEL_A" --output "$HWW_NEW_STAGE/scored_A_2022postEE" \
  --alternative_inputs "$HWW_NEW_STAGE/hdamp_A_2022postEE/scored.coffea" \
  --card_policy scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml
```

Repeat for every era and B with its own model. Check `--help` for frozen fileset/exclusion/not-applicable manifests; these must encode actual approved applicability, never mask incomplete production. The hDamp CLI is implemented and tested synthetically, but has not been exercised on complete real hDamp outputs.

Outputs include `scored.coffea`, `scoring_policy.json`, and `cards/{datacard.txt,templates.root,template_policy.json}`. Inspect their arm/model/input hashes and coverage. Data_obs is background-only Asimov. No observed SR unblinding is authorized by this workflow. Audit finite templates, sumw2, nuisance inventory/applicability and retained tt rateParam before fitting.

## Stage 5: limits and every plot

The slim plotting, performance, A/B comparison, closure and artifact-publication tools are included; their commands and limits are below. The parameterized blind-limit, impacts/fit-diagnostic and card-audit tools are now included. Their synthetic validation is partial: read the inference evidence and ROOT readability blocker below before use. Do not use `drive_combine.py` for this route: it hardcodes mass 120. Do not present historical limits as new-route results. The future command receipt must record mass, expected signal, Asimov/blind settings, full/stat-only/rate-only definitions, exact commands, exit codes, convergence and quantiles, input hashes and per-era/combined-card identities.

The required reproducible plot inventory is:

| Family | Inputs and checks needed | Current new-route status |
| --- | --- | --- |
| Input/candidate kinematics, data/MC | Complete slim input; full-generated normalization and selected-yield negrw normalization; MC-stat/systematic bands identified; blinded SR | Implemented, no full-production result |
| ROC, confusion, training curves | Completed per-fold b-hive inference and training logs; held-out row/fold checks and class balance | Implemented, no real model |
| A/B yields and shapes | Complete separately scored arms, process/era/channel identities; GEN component provenance for composition | Implemented, no full-production result |
| negrw closure and uncertainty diagnostics | Signed/corrected paired events and fit-bin shared-event/normalization covariance | Implemented, nominal-only diagnostic; no physics closure claim |
| Template/systematic ratios and migrations | Audited ROOT/card plus source scoring/shift metadata | Implemented, no full-production result |
| Expected limits, per era and Run 3 | Successful blind expected fits with recorded mass and nuisance treatment | Implemented; toy validation partial; no real cards |
| Impacts, pulls, prefit/postfit | Proper Combine procedure and recorded Asimov hypothesis | Implemented; full toy impacts not yet completed; no real fit |

Each plot must have a numbers JSON, source/input/model hashes, exact producing command and new output path. Save large artifacts and PNG/PDF on EOS with CERNBox links; keep source and compact manifests in git. A synthetic toy plot demonstrates the tool, not the analysis result. No figure should claim that A or B models nature better from these software checks alone.

## Historical assets and validation evidence

Existing historical models comprise five `best_model.pt` checkpoints per A/B arm on EOS, from the medium-c-tag, merged-SR, nominal-only production at CERN analysis `5b25295`. The original catalog inventories exact paths/hashes and is now archived on EOS in the historical publication below. Registries, meta files, negrw joblib and limit evidence were AFS-only at initial inventory; verified historical copies are now on EOS with their status labels and byte hashes.

Historical blind median expected limits were A 493.2 stat /505.4 with rates, and B 485.8 /500.5; source: the artifact catalog and original saved limit files, not a new calculation here. Full shape-systematics historical cards were never fitted. These values are not the no-tag result and do not validate the new route.

Framework evidence, author-run logs not independently rerun by the parent:

* `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/dev/tests_3c2720a.log`: 62 pass, one skipped in a clean clone. The skipped ONNX export check is exercised in the separate b-hive smoke environment.
* `dev/e2e_smoke_v1/`: synthetic arm A, actual 2022postEE workflow hashes, five-fold CPU training/inference, export max torch/ONNX difference <=1.5e-7, production-mode registration, 3600 scored rows and 2130 finite positive ROOT objects; wrong input manifest refused.
* Generator follow-up at `45ee024`: 14-test framework suite passes.
* Real pilot reader: 4 nominal-workflow markers/382 parquets accepted, nominal arm-A/B rows 17868/15872; separate hDamp pilot is the fifth marker. Full split coverage correctly refused.

Arm B has split/scoring/card tests but no complete training smoke. The pilot validates only sampled partitions and readable CERN replicas. External calibration provenance, final-bin negrw bias coverage and physics uncertainties remain outside software-test conclusions. Old frozen campaigns and registries were preserved.


## Plot and artifact commands

Every tool refuses an existing output directory and writes `manifest.json` with the sha256
of every output and pinned input. Every output is labelled agent-made and diagnostic.
None of these tools trains, submits, runs Combine or unblinds.

Placeholders: `$WF=hww_legacy_slim_ab`, `$INV` = complete production reader inventory
(the committed `build_slim_input_manifest.py`, including `required_object_shifts`), `$POL=scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml`,
`$OUT` = new versioned EOS directory.

## S-plots-1 Input distributions (G-06): `scripts/plots/slim_datamc.py`
MC only, preselection (allowed before any model exists):
```
python scripts/plots/slim_datamc.py -w $WF --input_manifest $INV --era <era> --arm A|B \
  --variables dilepton_mass:20:0:200 met_pt:20:0:200 cjet_cand_pt ... \
  --syst_band --card_policy $POL --output $OUT/datamc/<era>_<arm>_preselection
```
After registered no-tag models of the same arm exist, data in control regions only:
```
python scripts/plots/slim_datamc.py ... --model_manifest <registered>/meta.yaml \
  --region cr_union|CR_tt|CR_vjets|... --show_data --output $OUT/datamc/<era>_<arm>_<region>
```
- Normalization: `weight_nominal * split_slim.physics_scales` (lumi*xsec/full-generated sumw;
  Route-B stitched scale for B) times the per-(era, sample) selected-yield negrw
  renormalization of score_slim/normalize_record. A synthetic test shows per-class totals equal
  the card templates (`make_process_hists`) to 1e-9.
- Blinding is enforced in code: no data without `--show_data`; `--show_data` is refused for
  `preselection` and for any region that contains the signal argmax channel; data shift trees
  are never histogrammed.
- Band: MC statistics plus, with `--syst_band`, every configured weight shape, object shift and
  lnN. Each nuisance is symmetrized as max|up-nom|,|down-nom| on the MC sum and the nuisances
  are added in quadrature, prefit. Card rules applied: no_theory[tt], negrw only on vjets, the
  3FS/4FS shape only for A central 4FS, card-policy shape-only scales via
  `normalize_shape_only`. The band does NOT include the free tt rateParam or the hDamp
  alternative. Every nominal substitution is logged in `numbers.json.policy.substituted_nominal`.
- `--allow_partial_coverage` (pilot/subset inventories) skips the dataset coverage check and
  stamps every output PARTIAL.

## S-perf Held-out model performance (G-07): `scripts/mva/model_performance.py`
```
python scripts/mva/model_performance.py --split <split_slim output> \
  --bhive_runs <training_jobs dir>/bhive_runs.json --bhive_output <DATA_PATH> \
  --bhive_config <b-hive src>/config/HPlusCHToWW_2dcats.yml --epochs 30 \
  --label "noctag <arm> <eras>" --output $OUT/performance_<arm>
```
- Aborts unless: every fold's training is `completed`; metrics have exactly `--epochs`
  entries; prediction/truth rows equal `split_manifest.models[i].rows.test`; per-class truth
  counts equal the labels in that fold's own test.txt shards; held-out class fractions equal
  the training-list fractions within 5 binomial sigma (know-how
  heldout-same-balance-as-train; never a rebalanced set); folds 0..k-1 each present once.
- Writes performance.json (AUCs, ROC curves, confusion counts, accuracy, per-fold AUC, class
  balance, learning curves, input sha256s), roc.png, confusion.png, learning_curves.png.
- All numbers are UNWEIGHTED held-out MC, one class versus the rest. Weighted ROC is not
  produced (see gaps).

## S-cmp A/B arm comparison (G-10): `scripts/combine/compare_arms.py`
```
python scripts/combine/compare_arms.py -w $WF --era <era> --card_policy $POL \
  --scored_A <score_slim A output> --scored_B <score_slim B output> \
  --label "<era>" --output $OUT/compare_AB/<era>
```
- Yields and stat errors come from each arm's written `cards/templates.root`; shapes are
  normalized nominal overlays with the B/A ratio.
- Signal composition is reported by source dataset (A: central 4FS; B: 4FS GEN0 + 3FS
  GEN>=1 through the stored mask). It is built from the per-sample records of scored.coffea
  with the cards' own scale, never decomposed from the templates. It is cross-checked against
  the written signal template: positive bins must agree; the card's non-positive-bin floor is
  counted in `nonpositive_bins_floored_in_card`.
- Refuses arms scored from different slim input manifests, or a mix of diagnostic and
  production models.

## S-clos negrw closure diagnostic (G-11): `scripts/negrw/slim_closure.py`
```
# kinematic bins (no model needed)
python scripts/negrw/slim_closure.py -w $WF --input_manifest $INV --eras <eras...> --arm A \
  --binning dilepton_mass:0,60,90,120,200 --output $OUT/negrw_closure/mll
# card fit bins (after registration)
python scripts/negrw/slim_closure.py -w $WF --input_manifest $INV --eras <eras...> --arm <arm> \
  --binning fitbins --model_manifest <registered>/meta.yaml --output $OUT/negrw_closure/fitbins_<arm>
```
- Uses `negrw_stats.shape_cov` (fitted-k, shared-event covariance summed over era groups,
  chi2 on the non-null eigenspace, plus chi2 with CMS_negrw_vjets) and `ratio_and_err`
  (delta method), the methods of negrw_v2_corrected_report.py. Default min_events=50 per era
  group, as in that report.
- The fit-bin map is checked per tree against `make_templates`; any difference aborts.
- DIAGNOSTIC ONLY: the fixed model is tested on the same rows it renormalizes. This is no
  physics validation and no model acceptance.

## S-pub Publication (G-13): `scripts/publish_artifacts.py`
```
python3 scripts/publish_artifacts.py --dest /eos/user/c/cgupta/HToWW/<new_versioned_dir> \
  --src <path>=<LABEL> ... --label "<what>" --max_bytes <cap> [--dry_run]
cd <dest> && sha256sum -c --quiet SHA256SUMS
```
- Copy only, exclusive create, destination must be new and under /eos/user/c/cgupta/HToWW/,
  source hashed before and after, destination re-read and hashed, mtimes kept, nothing
  deleted. Writes publication_manifest.json and SHA256SUMS. CERNBox URLs are derived from the
  path; access was not tested.

### Published 2026-11-29 (agent-reported, verified by sha256)
- `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/historical_assets_publish_20261129_slimplots`
  (293 files, 45,521,126 bytes, status verified; `sha256sum -c` OK; 22 of 22 AFS hashes in
  artifact_catalog.json match):
  `HISTORICAL_TAGGED_NOMINAL_TRAIN__{A_registered_20261113,B_registered_20261116,A_limits_20261113,B_limits_20261116,A_cards_20261113,B_cards_20261116}/`,
  `CURRENT_APPROVED_ASSET__negrw_v2_20261112` (sha256 af53567c…, the pinned v2 model),
  `HISTORICAL_SUPERSEDED__negrw_v1_july`,
  `runbook_catalog_20261128/` (catalog/artifact_catalog.json sha256 f2258757…, raw/,
  tools/, src/, the runbook draft; its MANIFEST.sha256 verifies completely).
  CERNBox: https://cernbox.cern.ch/files/spaces/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/historical_assets_publish_20261129_slimplots
- `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/historical_assets_publish_20261129_slimplots_scripts`
  (5 historical producer scripts: prod_20261112_sol prepare.py/prepare.sh/fold_job.sh,
  B fit_limits_20261116.py, the frozen medium-tag campaign's make_deck_plots.py; 16,587 bytes;
  verified; all 5 hashes match the catalog).
  CERNBox: https://cernbox.cern.ch/files/spaces/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/historical_assets_publish_20261129_slimplots_scripts
These are historical tagged/medium-c-tag assets. Their status labels are kept in the
directory names, and they must not be reused as no-tag models, cards or limits.


### Integration review boundaries

The initial nine-test author log is `/tmp/cgupta_slim_plots_20261129/logs/tests_slim_plot_tools.log` on the laptop. Its tested file hashes are recorded there. Parent integration corrected scheme-shape applicability and samples selected only by an object shift, and added the same model/input binding check used by production scoring to the plotting and closure CLIs. Focused follow-up: 10 tests passed in 8.791 s in the established CERN container, using the tested `3c2720a` source snapshot plus the integrated plotting files. Log and source hashes: `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/dev/slimplots_parentfix_v2/{tests.log,source_sha256.json}`. This includes the new scheme-shape and shift-only regression; existing unchanged framework tests were not rerun. The renderer stacks the same MC processes used for the band and data/MC denominator. CLI model binding reuses `check_model_binding`, whose core guards have framework test coverage; those two new CLI call sites were inspected but not separately exercised with a real registry.

The real pilot plotting check used a derived scratch inventory with the missing required-shift key added from frozen evidence. Its partial-coverage figures are software diagnostics, not full-production plots. Missing configured weight shapes were reported: `higgs_plus_c` everywhere, and `top_pt` for non-tt pilot samples. Before building full cards, establish their applicability from the correction configuration and explicitly record justified not-applicable entries; do not add blanket exceptions to make a card pass.

Remaining plotting boundaries: unweighted performance only (prediction row order has not been proven for attaching physics weights); no hDamp contribution or free tt rate in the prefit band; per-era A/B comparison; nominal-only negrw closure; no real no-tag trained-model or fit result. The reader checks the complete configured MC shift set but not an independently expected data shift set. Plotting ignores data shifts.


## Inference commands and validation limits

Run the audit in the Combine CMSSW environment with PyROOT and `--root_check require`; uproot-only readability is insufficient. The commands below are interfaces, not completed real-analysis runs.

Environment
- Audit / renderers: coffea container (`run_c` in
  `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/dev/env.sh`) or any python with uproot+matplotlib
  (the CMSSW_14_1_0_pre4 python3 has uproot 5.6.6 and matplotlib).
- Fits: `source /cvmfs/cms.cern.ch/cmsset_default.sh; cd /afs/cern.ch/user/c/cgupta/CMSSW_14_1_0_pre4/src; eval "$(scram runtime -sh)"`
  (Combine v10.6.0, includes combineTool.py and plotImpacts.py). Write outputs to EOS, not AFS (AFS 97 %).
- Do not use `drive_combine.py`, `freeze_scan.sh`, `make_impact_plot.py` (hard-coded mH120,
  frozen-nuisance "impacts") for new numbers.

Inputs per arm (A and B are separate models and separate runs): `$S/<ARM>/<ERA>/cards/{datacard.txt,templates.root,template_policy.json}`
from `score_slim.py` (S9), and the approved policy `scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml`.

## S10a Card/template audit (before any fit) — G-12
```bash
# in cmsenv (PyROOT needed for root_readability; CMSSW python3 has uproot/matplotlib/yaml)
python3 $SRC/scripts/combine/audit_cards.py --arm $ARM --root_check require \
  --policy scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml --plots --root_check require \
  --card 2022preEE=$S/$ARM/2022preEE/cards/datacard.txt --card 2022postEE=... \
  --card 2023preBPix=... --card 2023postBPix=... \
  [--compare 2022preEE=<another card of the same era, e.g. a rebuilt card>] \
  --output $OUT/audit_$ARM
```
Exit 0 only if no check fails. `audit.json`: pass/fail/warn/not_checked per check and era;
`audit_numbers.json`: rates, n_eff, Up/Down/nominal ratios, varied cells, per-channel object-shift
yields; `plots/<era>/<nuisance>.{png,pdf}`. Expected warnings with the current writer:
`dead_shape_cells` (weight shapes such as top_pt get a `1` in every column; non-tt columns are
Up==Down==nominal). `root_readability` opens every key with PyROOT, as Combine does: on synthetic toy files written by
uproot 4.3.7 (coffea container) through `make_combine_inputs.write_root`, 2 of 5136 objects were readable by
uproot but not by ROOT 6.30 (`R__unzip_header: error in header`); text2workspace then fails. Run the audit with
`--root_check require` on every analysis card. Always `not_checked`: `migrations_event_level` (needs per-event shifted scores),
`compare_nominal_parity` without `--compare`.

## S10b Blind expected limits — G-08
```bash
python3 $SRC/scripts/combine/run_expected_limits.py --arm $ARM --input_kind analysis \
  --card 2022preEE=$S/$ARM/2022preEE/cards/datacard.txt ... (4 eras) \
  --group y2022=2022preEE,2022postEE --group y2023=2023preBPix,2023postBPix \
  --modes full,rate_only,stat_only --mass 125 [--r_max 1000] --output $OUT/limits_$ARM
python3 $SRC/scripts/combine/render_limits.py --summary $OUT/limits_A/summary.json \
  --summary $OUT/limits_B/summary.json \
  --groups 2022preEE,2022postEE,2023preBPix,2023postBPix,y2022,y2023,all --output $OUT/limits_plot
```
- Per mode, per era a variant card with absolute shape paths (`cards/<mode>/<era>/datacard.txt`), then per group
  `combineCards.py y<era>=...` → `text2workspace.py -m 125` →
  `combine -M AsymptoticLimits -t -1 --run blind --expectSignal 0 -m 125 --rMin 0 --rMax 1000`.
- Default rMax is 1000, not 1e5: on well-conditioned synthetic v2 toys, rMax 1e5 gave wrong quantiles without
  a warning (median 2.089 vs 0.583; rMax 2 to 1e4 agree to 0.5 %; `inference_final_20261129_0141_0175/
  diag_rmax_scan`). If q97.5 reaches 0.99·rMax the driver refuses; increase `--r_max` as needed and require the stability check to pass; this toy scan does not establish a universally safe range.
- Modes: full = card unchanged; rate_only = shape rows removed (lnN, autoMCStats, rateParam kept; same content
  as the historical rate_systematics cards); stat_only = all lnN/shape rows removed (autoMCStats and the
  free tt rateParam kept; same as the historical stat_only cards). Card derivation, not `-S 0` or freezing.
- The free tt rateParam is required in every card and every combined card; combineCards merges it into one
  parameter shared by the eras of a group.
- `--mass` only names outputs (the cards have no mass dependence); the historical B limits used 125.09.
- `--input_kind analysis` refuses cards without `template_policy.json` having `signal_arm=$ARM` and
  `diagnostic_model=false`. An arm A card must have `xsec_hplusc_3FS_4FS`; an arm B card must not.
- Outputs: `inputs.json` (sha256 of cards, ROOT, policies), `commands.json` (argv, cwd, return code, log path +
  sha256, failure lines), `exit_codes.json`, `logs/`, `summary.json` (quantiles 2.5/16/50/84/97.5 %, hashes of
  every limit file, workspace, combined card; environment; tool hashes). On any failure: `failure.json`, exit 2,
  no summary. Refused: nonzero exit, failure line in a log, missing/duplicate/nonfinite/nonpositive/unordered
  quantile, observed entry, 97.5 % quantile at ≥ 0.99·rMax, a result that moves by more than 1 % when
  rerun at rMax = 20 × q97.5 (`--stability_rmax_factor`, `--stability_tol`; catches an ill-conditioned
  or numerically failed result that Combine reports without warning: toy v1 gave 2.489 at rMax 1e5 and 0.538 at
  rMax 54; well-conditioned toy v2 gave 2.089 at 1e5 and 0.583 at 48), relative or missing shape path, unsupported card
  directive. Renderer: `expected_limits.{png,pdf}` and `numbers.json`; refuses non-validated summaries.

## S11 Impacts, pulls/constraints, prefit/postfit — G-09
```bash
python3 $SRC/scripts/combine/run_impacts.py --card $OUT/limits_$ARM/fits/full/all/combined.txt \
  --input_kind analysis --mass 125 --r_min <-R> --r_max <R> --asimov_r 1,0 \
  [--include_free_params] [--parallel 8] --output $OUT/impacts_$ARM
```
- Standard procedure: FitDiagnostics (`--saveShapes --saveWithUncertainties --saveNormalizations`) and
  `combineTool.py -M Impacts --doInitialFit / --doFits / -o impacts.json` with `--robustFit 1`, then
  `plotImpacts.py`; all on the Asimov dataset `-t -1 --expectSignal X` for X = 1 and 0. No data is fitted.
  On an Asimov dataset pulls are zero by construction; constraints and impacts carry the information.
- r range is required (no default): pick it from the expected limit (e.g. ±3× the median); the run refuses a
  best fit at the boundary.
- `--include_free_params` adds `--allPars` so the free tt rateParam gets an impact entry.
- prop_bin* (autoMCStats) are fitted and kept in `impacts.json`; `impacts_ranked.json` and all plots exclude them.
- Refused: fit_s/fit_b status ≠ 0 or covQual < 3 (`--allow_cov_qual 2` accepts forced-posdef and records it),
  nonfinite parameters, a card nuisance without an impact entry, nonfinite impacts.
- Outputs per `asimov_r<X>/`: `fitDiagnostics_asimov_r<X>.root`, `fit_summary.json` (status, covQual, pulls,
  constraints), `plots/{pulls_fit_b,pulls_fit_s,prepostfit_<channel>}.{png,pdf}` + `plots.json`,
  `impacts.json`, `impacts_ranked.json`, `impacts_ranked.pdf` (plotImpacts),
  `plots_impacts/impacts_top.{png,pdf}`; top-level `commands.json`, `summary.json` or `failure.json`.


### Inference evidence and current ROOT blocker

Worker handoff/source hashes: `/tmp/cgupta_slim_inference_20261129/{HANDOFF.md,SOURCES.sha256}`. Durable logs and toy outputs: `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/inference_20261129/`. Source hashes of the integrated files match the handoff. Existing author-run tests were inspected, not rerun by the parent.

Container unit log `logs/unit_container_r3.log`: 17 passed, two Combine tests skipped. Affected checks after later changes passed in `unit_container_r4_root_check.log` (one), `unit_container_r5_audit.log` (four), and `unit_container_r6_cards.log` (nine TestCards). Each log has a source-hash sidecar. Toy arm-B limits completed for four eras and 2022/2023/all-era combinations in three modes, before the final stability guard. These are synthetic software tests, not analysis limits.

Two issues prevent an end-to-end readiness claim:

1. Three toy arm-A histogram objects written through the shared uproot-4.3.7 writer could be read by uproot but failed ROOT-6.30 decompression. `text2workspace.py` correctly failed. This is not established for real cards (none exist), but the shared writer makes it a downstream risk. The audit now tests PyROOT readability. Do not fit a real card unless every referenced object passes that check. The subsequent storage diagnosis and local-staging fix below supersede the initial compatibility hypothesis; do not replace a bad histogram with nominal or ignore the error.
2. A degenerate toy gave a wrong, rMax-dependent limit without a warning. The driver now reruns each limit with rMax=20 times its upper expected quantile and refuses a >1% quantile change. The original arm-A seed-11 summary and `limits_plot_toy_AB` are superseded and must not be reused. Distinct-shape v2 toys and a negative instability test were added. The stability rerun is a numerical diagnostic, not a proof of physics validity.

FitDiagnostics converged on r=1 toys for both arms (status zero, covariance quality three), then the renderer failed. Its fix is included but has not completed the full impacts path. Standard `combineTool.py` Impacts and `plotImpacts.py` have not yet completed successfully. Stage 3 was still running at handoff on lxplus930, PID 2635810, log `logs/stage3_driver.log`; do not duplicate it while alive. Arm A's ROOT-readability failure skips its limits, so a combined A/B plot cannot succeed. The arm-B run is the useful pending end-to-end check.

Additional boundaries: no real analysis-policy audit, no `--input_kind analysis` execution, no independent event-level migration check, and no standalone fit-renderer CLI validation. Card rates are rounded to four decimals by the existing writer; the audit allows the corresponding absolute rounding tolerance and reports this limitation. When eras are combined, the historical same-named tt rateParam is shared across eras; no new decorrelation is introduced.


## ROOT publication fix and server-side validation

# Runbook text: shared ROOT writer on EOS (make_combine_inputs.write_root / write_data_obs)

Status: fix tested on SYNTHETIC toy cards only (agent-reported). No analysis card exists.

## What the writer does now
- `write_root` and `write_data_obs` build `templates.root` in a private directory on local scratch.
  The directory is `$TMPDIR` if set, otherwise `/tmp`.
- The finished file is then copied to the destination in one front-to-back pass,
  into `.<name>.partial`, then fsync, a size check and `os.replace`.
- uproot never opens the EOS destination. Signatures, histogram content, names, compression
  (uproot default, ZLIB level 1) and the `data_obs` construction are unchanged.
- A writer exception leaves the old destination untouched and no `.partial` behind.
- Scratch needs about the size of one templates file (toy: 0.45 MB).
- Why: uproot writes non-sequentially (it seeks back and overwrites in place). Written that way
  through the EOS FUSE mount, the EOS server copy sometimes kept stale bytes inside one object,
  while the writing node's FUSE view showed the right bytes.
  - ROOT opens `/eos/...` over xrootd (`TNetXNGFile`), so it sees the server copy, and
    text2workspace failed with `R__unzip_header: error in header`.
  - uproot reading the server copy fails on the same objects.
  - Evidence: `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/root_writer_fix_v1_20261129`.

## Checking a templates file (before any fit)
1. Read the server copy, not the FUSE view. Use PyROOT on the `/eos/...` path (it goes through
   xrootd) or a fresh `xrdcp` copy. A uproot read through FUSE on the writing node does not prove
   the server copy is good.
2. Run the existing audit with the ROOT check required:
   `python3 scripts/combine/audit_cards.py --arm A|B --policy <policy.yaml> --root_check require --card ERA=<card> ... --output <NEW>`
   It must report `root_readability: pass` for every era.
3. Optional byte check: `xrdfs eosuser.cern.ch query checksum <file>` must equal `xrdadler32` of a
   fresh `xrdcp` copy and of a FUSE `cp` copy.
4. Optional full parity (bin by bin, flow bins included, uproot against PyROOT, exact):
   - In the coffea container: `scripts/dump_uproot.py OUT.npz <xrdcp copy>=LABEL`
   - Then in cmsenv: `scripts/root_parity.py --uproot OUT.npz --root /eos/.../templates.root=LABEL --out P.json`
   - The scripts are in the evidence directory under `scripts/`. Exit 0 means pass.

## Files written before this fix
- Any `templates.root` written onto EOS by the old writer may have one bad object in the server
  copy. That is about 1 file in 4 to 5 in the toy tests.
- Re-generate the file with the fixed writer. Do not repair it by copying the FUSE view: that view
  can be evicted or differ on another node.
- The saved toy files under `inference_20261129/toy_cards` are left as they are. They are evidence.
  - 7 of their 20 server copies differ from the lxplus930 FUSE view.
  - In 4 of those 7 the differing object is unreadable.
  - Do not use them for Combine.


## Completed fresh synthetic inference validation

The fresh test worker reached the Claude API limit after completing the useful tests; its status notification did not include a final handoff. Parent inspected the saved summaries, command receipts and driver logs directly. No additional fits were started. Evidence: [CERNBox synthetic validation](https://cernbox.cern.ch/files/spaces/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/inference_final_20261129_0141_0175), EOS path `/eos/user/c/cgupta/HToWW/noctag_slimfw_20261129/inference_final_20261129_0141_0175`.

Fresh v2 toys for two eras (2022preEE/postEE), each arm, were written with the local-staging writer and audited with native ROOT. These are invented toy inputs, not real analysis cards or a test of the four-era analysis. Completed outputs:

| Software path | Saved evidence | Outcome |
| --- | --- | --- |
| Native ROOT/card audit, A and B | `audit_A/audit.json`, `audit_B/audit.json` | Both pass; declared warnings/not-checked items remain |
| Full/rate-only/stat-only limits, each era and their combination, A and B | `limits_{A,B}_rmax1000/summary.json`, `commands.json` | 36 commands per arm, all exit zero; all quantiles pass the independent-rMax stability guard |
| A/B limit rendering | `limits_plot_AB_rmax1000/` | PNG/PDF and numbers produced |
| B FitDiagnostics, standard Impacts, plotImpacts and custom renderers at Asimov r=1 and r=0 | `impacts_B_r10/summary.json`, `commands.json` | 11 commands exit zero; fit_s/fit_b status zero and covQual three at both injections |
| A same path at Asimov r=1 | `impacts_A_r1/summary.json`, `commands.json` | Six commands exit zero; fit_s/fit_b status zero and covQual three |

The source snapshot in `src/` records b0cc169 inputs; successful limit calls explicitly used `--r_max 1000`. The subsequent source patch changes that default from 100000 to 1000 and updates the instability test to request 100000 explicitly. The stability algorithm, fit model and command semantics are unchanged. The range scan in `diag_rmax_scan/` and `logs/d1_rmax_scan.log` shows why: even distinct-shape toys could yield wrong quantiles at the huge upper bound with no warning. Initial `limits_A/`, `limits_B/` and their failed/partial attempts are retained and superseded by the `_rmax1000` directories.

This supersedes the earlier statement that standard Impacts and the fixed renderer had never completed. It does not validate real no-tag physics, all four eras, the analysis-policy path, or the missing full production/training/scoring chain. No real no-tag model, card, limit or impact exists. Grid credentials and sufficient storage are still prerequisites for production.


Parent follow-up on the integrated driver: the explicit rMax=100000 instability negative test returned exit 2 with `depends on rMax`, wrote `failure.json` and no `summary.json`. Saved in `parent_instability_guard/` under the fresh validation root, with `test.log` and `source_sha256.json`. A compact `parent_completion_receipt.json` records the checked successful summary hashes and command counts. This was a focused test of changed source; completed positive fits and unchanged unit suites were not rerun.
