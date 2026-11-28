# HWW no-tag legacy-slim reproduction runbook

Operational snapshot: 29 November 2026. Analysis source: PR [#2](https://github.com/Chirayu18/higgscharm/pull/2), framework head `ac15008`; b-hive source: PR [#1](https://github.com/Chirayu18/b-hive/pull/1), `4fef173607b88c4b9294a565a07f2c97360e8a0d`. Record the exact analysis commit used in every new campaign. The slim writer staged for the pilots is `4442ff5daf8d1b183c48b8261fc37e6310ca1d4a`; later framework commits add consumers, not a replacement pilot production.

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

The slim plotting, performance, A/B comparison, closure and artifact-publication tools are included; their commands and limits are below. The parameterized limit/diagnostic tools are still being implemented separately at this snapshot. Do not use `drive_combine.py` for this route: it hardcodes mass 120. Do not present historical limits as new-route results. The future command receipt must record mass, expected signal, Asimov/blind settings, full/stat-only/rate-only definitions, exact commands, exit codes, convergence and quantiles, input hashes and per-era/combined-card identities.

The required reproducible plot inventory is:

| Family | Inputs and checks needed | Current new-route status |
| --- | --- | --- |
| Input/candidate kinematics, data/MC | Complete slim input; full-generated normalization and selected-yield negrw normalization; MC-stat/systematic bands identified; blinded SR | Implemented, no full-production result |
| ROC, confusion, training curves | Completed per-fold b-hive inference and training logs; held-out row/fold checks and class balance | Implemented, no real model |
| A/B yields and shapes | Complete separately scored arms, process/era/channel identities; GEN component provenance for composition | Implemented, no full-production result |
| negrw closure and uncertainty diagnostics | Signed/corrected paired events and fit-bin shared-event/normalization covariance | Implemented, nominal-only diagnostic; no physics closure claim |
| Template/systematic ratios and migrations | Audited ROOT/card plus source scoring/shift metadata | Implemented, no full-production result |
| Expected limits, per era and Run 3 | Successful blind expected fits with recorded mass and nuisance treatment | Tool pending integration; no real cards |
| Impacts, pulls, prefit/postfit | Proper Combine procedure and recorded Asimov hypothesis | Tool pending integration; no real fit |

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
