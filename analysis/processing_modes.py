"""CLI and preflight shared by local execution and Condor preparation.

Three processing modes:
  train   model-independent slim trees: nominal with every weight variation, plus
          one slim tree per object shift (training, offline inference, cards)
  run     NanoAOD scored inline by a registered k-fold model into templates
  legacy  cut-based outputs of every histogram_config variable in every workflow
          category: coffea histograms or per-event parquet (no model, any number
          of categories). Restored 2026-12-11 on top of the current selection.
"""
from analysis.features.hww import signature, selection_signature
from analysis.models.registry import FoldModels, resolve_model

MODES = ('train', 'run', 'legacy')


def add_arguments(parser):
    parser.add_argument('--mode', choices=MODES, required=True,
                        help='train: slim trees, no model; run: inline scored templates (needs a model); '
                             'legacy: histograms/parquet of every histogram_config variable per category')
    parser.add_argument('--folds', type=int, default=5, help='event modulo k folds, at least 2')
    parser.add_argument('--arm', choices=['A', 'B'], default=None,
                        help='RUN/legacy: H+c signal arm for inclusive A/B workflows (A: all 4FS; B: 4FS GEN0 + 3FS GEN>=1)')
    parser.add_argument('--nominal_only', action='store_true',
                        help='legacy: skip the object-shift passes (nominal kinematics with all weight variations)')
    parser.add_argument('--model_manifest', default=None,
                        help='RUN: registered meta.yaml; default: workflow YAML inference.models.<arm>, '
                             'then <output_root>/registered_<arm>/meta.yaml')
    parser.add_argument('--allow_diagnostic_model', action='store_true',
                        help='allow explicitly diagnostic ONNX models for local smoke tests')


def forwarded(args):
    out = ['--mode', args.mode, '--folds', str(args.folds)]
    if args.arm:
        out += ['--arm', args.arm]
    if args.model_manifest:
        out += ['--model_manifest', args.model_manifest]
    if args.allow_diagnostic_model:
        out.append('--allow_diagnostic_model')
    if getattr(args, 'nominal_only', False):
        out.append('--nominal_only')
    return out


def check_arm(workflow, arm, mode):
    """Inclusive A/B workflows (stitching.defer_selection) need --arm for RUN and legacy; others refuse it."""
    from analysis.stitching.hplusc_routeb import RouteBConfig
    routeb = RouteBConfig.from_workflow(workflow) if workflow else None
    if routeb is not None and routeb.defer_selection and arm is None:
        raise ValueError(f'{mode.upper()} on an inclusive A/B workflow needs --arm A or --arm B')
    if arm is not None and (routeb is None or not routeb.defer_selection):
        raise ValueError('--arm applies only to inclusive A/B workflows (stitching.defer_selection)')
    return routeb


def validate_legacy(manifest=None, diagnostic=False, arm=None, workflow=None, output_format=None,
                    nominal_only=False):
    """legacy: no model, any number of categories, coffea or parquet.

    Route B workflows: every chunk writes its full pre-veto generator sumw (sumw_records)
    and its stitch record, and the legacy postprocess normalises the Route B samples
    from those records (analysis.postprocess.utils.legacy_routeb_weights), so coffea
    and parquet are normalised the same way. Without a workflow the arm cannot be checked.
    """
    if manifest or diagnostic:
        raise ValueError('legacy does not score a model; do not pass --model_manifest/--allow_diagnostic_model')
    if output_format is not None and output_format not in ('coffea', 'parquet'):
        raise ValueError(f'legacy writes coffea or parquet, not {output_format!r}')
    if workflow is not None:
        check_arm(workflow, arm, 'legacy')
    return None


def validate(config, mode, folds, manifest=None, diagnostic=False, year=None, arm=None, workflow=None, root=None,
             output_format=None, nominal_only=False):
    if folds < 2 or folds > 32767:
        raise ValueError('folds must be in [2, 32767]')
    if mode not in MODES:
        raise ValueError(f'Unknown processing mode: {mode}')
    if mode == 'legacy':
        return validate_legacy(manifest, diagnostic, arm, workflow, output_format, nominal_only)
    if nominal_only:
        raise ValueError('--nominal_only applies only to legacy mode')
    if config.combine is None or config.mva is None:
        raise ValueError('TRAIN/RUN require an HWW workflow with mva and combine configuration')
    signature(config)
    if len(config.event_selection['categories']) != 1:
        raise ValueError('TRAIN/RUN currently require one exclusive preselection category')
    if mode == 'train':
        if (config.combine or {}).get('channel_splits'):
            # Single-SR decision (Chirayu, 2026-11-27): slim trees carry no split
            # variables, so a split could never be built from them.
            raise ValueError('train builds one merged SR; remove combine.channel_splits')
        if manifest or arm:
            raise ValueError('train does not score a model; do not pass --model_manifest/--arm')
        return None
    from analysis.stitching.hplusc_routeb import RouteBConfig
    routeb = RouteBConfig.from_workflow(workflow) if workflow else None
    if routeb is not None and routeb.defer_selection and arm is None:
        raise ValueError('RUN on an inclusive A/B workflow needs --arm A or --arm B')
    if arm is not None and (routeb is None or not routeb.defer_selection):
        raise ValueError('--arm applies only to inclusive A/B workflows (stitching.defer_selection)')
    if not manifest and not workflow:
        raise ValueError('RUN requires --model_manifest')
    manifest, stale = resolve_model(workflow, arm, manifest, root) if workflow else (manifest, None)
    if year is None:
        raise ValueError('RUN validation needs the processing year (model era coverage)')
    if list(config.mva['labels']['process_groups']) != list(config.combine['classes']):
        raise ValueError('mva.labels.process_groups order differs from combine.classes')
    return FoldModels(manifest, signature(config), selection_signature(config),
                      config.combine['classes'], folds, diagnostic, year=year, slim_arm=arm, stale=stale)
