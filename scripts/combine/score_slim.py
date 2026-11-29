#!/usr/bin/env python3
"""Held-out scoring of complete schema-3 slim trees into RUN-format templates/cards.

Already-applied negrw weights are never rescored or multiplied again. No jobs,
training or Combine execution; data_obs remains background-only Asimov.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import yaml
from coffea import processor
from coffea.util import save
from analysis.features.hww import FEATURES, matrix, signature, selection_signature
from analysis.filesets.utils import get_dataset_config
from analysis.models.registry import FoldModels
from analysis.processing_checks import check_dataset_coverage, load_exclusions, sample_kind
from analysis.processors.base import _routeb_provenance
from analysis.sinks.hww import make_templates, channel_layout, final_channels, card_combine
from analysis.sinks.slim_inputs import SlimInputs
from analysis.stitching.hplusc_routeb import RouteBConfig
from analysis.workflows.config import WorkflowConfigBuilder
from scripts.combine.build_cards_from_templates import (
    configure_era, make_process_hists, finalize_templates, write_root, write_data_obs,
    write_datacard, negrw_identity, merge_outputs,
)
from scripts.combine.template_prescriptions import load_card_policy

FS_SHAPE = 'xsec_hplusc_3FS_4FS'


def arm_config(config, arm):
    cfg = deepcopy(config)
    shapes = cfg.combine['shape_systematics']
    if arm == 'A':
        # A = all central 4FS with the approved 3FS/4FS scheme shape nuisance; it is required.
        if not cfg.corrections_config['event_weights'].get('hpluscFSShape'):
            raise ValueError('Arm A requires the configured hpluscFSShape (xsec_hplusc_3FS_4FS) weight')
        if FS_SHAPE not in shapes:
            shapes.append(FS_SHAPE)
    elif arm == 'B':
        cfg.combine['shape_systematics'] = [s for s in shapes if s != FS_SHAPE]
    else:
        raise ValueError('Choose signal arm A or B')
    return cfg


def check_model_binding(models, arm, source, nominal_routeb_provenance=None, input_manifest_sha256=None):
    """A slim model scores only its own signal arm, eras and slim input provenance.

    Diagnostic manifests (registry --allow_diagnostic_model) still need the arm;
    their outputs are flagged diagnostic in provenance so they cannot be merged
    with production outputs."""
    td = models.meta.get('training_data', {})
    if td.get('signal_arm') != arm:
        raise ValueError('Model training signal arm differs or is missing; register slim training provenance')
    if models.folds != source.folds:
        raise ValueError('Scoring fold count differs from slim inputs')
    if models.meta.get('diagnostic_only', False):
        return True
    if td.get('source_mode') not in ('train', 'legacy_slim') or td.get('legacy_slim_schema_version') != 3:
        raise ValueError('Production slim scoring needs a model trained from schema-3 legacy-slim folds')
    if source.year not in td.get('split_eras', []) or sorted(td.get('split_eras', [])) != sorted(td.get('eras', [])):
        raise ValueError(f'Model split eras {td.get("split_eras")} do not cover {source.year}')
    expected = source.routeb_provenance if source.routeb_provenance is not None else nominal_routeb_provenance
    if td.get('routeb_stitching') != expected:
        raise ValueError('Model was trained with different A/B stitching provenance')
    if source.routeb_provenance is not None and (not input_manifest_sha256
                                                 or td.get('slim_input_manifest_sha256') != input_manifest_sha256):
        # Nominal trees must be the very inventory the folds were split from.
        raise ValueError('Model was trained from a different slim input manifest')
    if not td.get('split_manifest_sha256'):
        raise ValueError('Model lacks its split manifest hash')
    return False


def score_slim(source, cfg, routeb, arm, models, nominal_routeb_provenance=None, input_manifest_sha256=None):
    """cfg must already be arm_config(cfg, arm)."""
    diagnostic = check_model_binding(models, arm, source, nominal_routeb_provenance, input_manifest_sha256)
    output = deepcopy(source.output)
    selected, scored = Counter(), 0
    category = next(iter(cfg.event_selection['categories']))
    nuisance = cfg.combine.get('negrw_shape_name', 'CMS_negrw_vjets')
    for table, md, applied in source.tables(routeb, arm):
        sample, shift = md['sample'], md['shift']
        if sample_kind(sample, source.datasets[sample]) == 'data':
            continue
        selected[sample, shift] += len(table)
        if not len(table):
            continue
        weights = {'nominal' if shift == 'nominal' else shift: table['weight_nominal'].to_numpy()}
        if shift == 'nominal':
            weights.update({v: table['weight_' + v].to_numpy() for v in json.loads(md['weight_variations'])
                            if arm == 'A' or v not in (FS_SHAPE+'Up', FS_SHAPE+'Down')})
        scores = models.score(matrix({k: table[k].to_numpy() for k in FEATURES}), table['event'].to_numpy())
        records = make_templates(scores, cfg.combine['classes'], cfg.combine['channels'],
                    cfg.combine['binning']['edges'], weights, nominal_weight=table['weight_nominal'].to_numpy(),
                    layout=channel_layout(cfg.combine))
        for variation, record in records.items():
            if applied:
                # Same convention as inline RUN: physical weight variations use
                # the nominal renormalization; ensemble directions use their own.
                varied_g = variation in (nuisance+'Up', nuisance+'Down')
                record.update(negrw={True}, norm_raw=float(table['signed_weight_nominal'].to_numpy().sum()),
                              norm_rw=float(weights[variation if varied_g else ('nominal' if shift == 'nominal' else shift)].sum()))
            record.update(kind={'weight' if shift == 'nominal' else 'object'}, chunks={md['chunk']})
        entry = output['samples'][sample]
        old = entry.setdefault('templates', {}).get(category)
        entry['templates'][category] = records if old is None else processor.accumulate([old, records])
        scored += len(table)
    for sample, entry in output['samples'].items():
        if sample_kind(sample, source.datasets[sample]) == 'data':
            continue
        entry['selected_events'] = selected[sample, 'nominal']
        entry['selected_events_by_shift'] = {s: selected[sample, s] for s in entry['selected_events_by_shift']}
        records = entry.get('templates', {}).get(category, {})
        if records and 'nominal' not in records:
            # A sample may enter only a shifted selection. Its nominal and weight
            # variations are real zeros, never a fabricated selected event.
            variations = ['nominal'] + [s+d for s in cfg.combine['shape_systematics']+[nuisance] for d in ('Up','Down')]
            empty = make_templates(np.empty((0, len(cfg.combine['classes']))), cfg.combine['classes'],
                        cfg.combine['channels'], cfg.combine['binning']['edges'], {v: np.empty(0) for v in variations})
            for record in empty.values():
                record.update(kind={'weight'}, chunks=set())
            records.update(empty)
    output['provenance'] = dict(mode={'run'}, year={source.year},
        features_hash={source.feature_hash}, selection_hash={source.selection_hash}, folds={source.folds},
        model_manifest_hash={models.manifest_hash}, negrw_model_sha256={source.negrw_hash},
        signal_arm={arm}, diagnostic_model={diagnostic},
        source_mode={'legacy_slim'}, legacy_slim_schema_version={3}, negrw_policy={'applied_to_weights'})
    if source.routeb_provenance is not None:
        output['provenance']['routeb_stitching'] = {source.routeb_provenance}
    return output, dict(markers=source.marker_count, parquets=len(source.paths), scored_rows=scored,
                        selected_rows={s: e['selected_events_by_shift'] for s, e in output['samples'].items()})


ALTERNATIVE_KEYS = ('mode', 'year', 'features_hash', 'selection_hash', 'folds', 'model_manifest_hash',
                    'negrw_model_sha256', 'signal_arm', 'diagnostic_model', 'source_mode',
                    'legacy_slim_schema_version', 'negrw_policy')


def validate_slim_alternative(nominal, alternative, cfg, year, fileset_json=None):
    """Alternative (hDamp) slim scores: same model/arm/era/selection/negrw identity.

    The dedicated alternative workflow has no signal samples and no stitching
    block, so routeb_stitching is the one provenance key not compared."""
    from scripts.combine.alternative_templates import alternative_sample_names
    from analysis.processing_checks import check_dataset_coverage
    expected = alternative_sample_names(cfg.combine)
    a, n = alternative['provenance'], nominal['provenance']
    bad = [k for k in ALTERNATIVE_KEYS if a.get(k) is None or a.get(k) != n.get(k)]
    if not expected or bad or 'routeb_stitching' in a:
        raise ValueError(f'Alternative and nominal slim provenance differ: {bad}')
    return check_dataset_coverage('', year, set(alternative['samples']),
                                  alternative['execution_checks']['files'],
                                  fileset_json=fileset_json, expected=expected)


def write_cards(output, cfg, routeb, arm, year, dest, policy, not_applicable=None, alternative=None):
    cfg = configure_era(arm_config(cfg, arm), year)
    na = deepcopy(not_applicable or {})
    # The A-only nuisance is explicitly configured only on central 4FS.
    targets = cfg.corrections_config['event_weights'].get('hpluscFSShape', [])
    from analysis.processors.base import _dataset_matches
    for sample in output['samples']:
        if not _dataset_matches(sample, targets):
            na.setdefault(sample, []).append(FS_SHAPE)
    hists, variations, object_shapes, edges = make_process_hists(output, cfg, year, na, policy,
                                                routeb if arm == 'B' else None, alternative)
    finalize_templates(hists, cfg.combine, variations, object_shapes, policy)
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError('Refusing to overwrite cards: ' + str(dest))
    dest.mkdir(parents=True)
    root, card = dest/'templates.root', dest/'datacard.txt'
    write_root(root, hists, final_channels(cfg.combine), cfg.combine['classes'], [(v, '') for v in variations], edges)
    write_data_obs(root, hists, final_channels(cfg.combine),
                   [p for p in cfg.combine['classes'] if p != cfg.combine['signal']], edges)
    write_datacard(card, root.name, card_combine(cfg.combine), hists, edges, object_shapes)
    import uproot
    with uproot.open(root) as saved:
        for name in saved.keys(cycle=False):
            if not np.all(np.isfinite(saved[name].values())) or not np.all(np.isfinite(saved[name].variances())):
                raise ValueError('Nonfinite saved template: ' + name)
    (dest/'template_policy.json').write_text(json.dumps(policy, indent=2, sort_keys=True)+'\n')
    return card


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-w', '--workflow', required=True)
    p.add_argument('-y', '--year', required=True)
    p.add_argument('--input_manifest', required=True)
    p.add_argument('--model_manifest', required=True)
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--output', required=True, help='new directory; scored.coffea plus optional cards/')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--score_only', action='store_true', help='use for separate alternative-sample workflows')
    p.add_argument('--allow_diagnostic_model', action='store_true', help='isolated software checks only')
    p.add_argument('--card_policy')
    p.add_argument('--alternative_inputs', nargs='+', help='separate scored RUN-format hDamp outputs')
    p.add_argument('--not_applicable')
    p.add_argument('--exclusions')
    p.add_argument('--fileset_json')
    p.add_argument('--nominal_workflow', help='for alternative-only workflows: the A/B workflow of the model')
    a = p.parse_args()
    dest = Path(a.output)
    if dest.exists():
        raise FileExistsError('Refusing to overwrite output: ' + str(dest))
    cfg = load_card_policy(WorkflowConfigBuilder(a.workflow).build_workflow_config(), a.card_policy)
    routeb = RouteBConfig.from_workflow(a.workflow)
    nominal_routeb = None
    if routeb is None:
        # Dedicated alternative workflow (no signal samples): score only, bound to
        # the stitching provenance of the nominal workflow the model was trained on.
        if not (a.score_only and a.nominal_workflow):
            p.error('Workflows without an A/B stitching block need --score_only --nominal_workflow')
        nominal_routeb = _routeb_provenance(a.nominal_workflow)
    elif not routeb.defer_selection:
        p.error('Use inclusive schema-3 A/B workflows')
    if a.allow_diagnostic_model and not str(dest.resolve()).startswith('/tmp/'):
        p.error('--allow_diagnostic_model writes only under /tmp (isolated software checks)')
    cfg = arm_config(cfg, a.arm)
    models = FoldModels(a.model_manifest, signature(cfg), selection_signature(cfg),
                        cfg.combine['classes'], a.folds, a.allow_diagnostic_model, year=a.year, slim_arm=a.arm)
    raw = Path(a.input_manifest).read_bytes()
    source = SlimInputs(json.loads(raw), a.workflow, a.year, cfg, get_dataset_config(a.year),
                         signature(cfg), selection_signature(cfg), negrw_identity(cfg),
                         _routeb_provenance(a.workflow) if routeb is not None else None, a.folds)
    mc = {s for s in source.output['samples'] if sample_kind(s, source.datasets[s]) == 'mc'}
    coverage = check_dataset_coverage(a.workflow, a.year, mc, source.output['execution_checks']['files'],
                                      load_exclusions(a.exclusions), a.fileset_json)
    output, counts = score_slim(source, cfg, routeb, a.arm, models, nominal_routeb, hashlib.sha256(raw).hexdigest())
    policy = dict(source_mode='legacy_slim', signal_arm=a.arm, coverage=coverage, counts=counts,
                  input_manifest_sha256=hashlib.sha256(raw).hexdigest(), model_manifest_sha256=models.manifest_hash,
                  negrw_model_sha256=source.negrw_hash, negrw_policy='already applied; selected-yield renormalization at template merge',
                  diagnostic_model=bool(models.meta.get('diagnostic_only', False)),
                  required_object_shifts=source.required_shifts)
    alternative = None
    from scripts.combine.alternative_templates import alternative_sample_names
    if not a.score_only and bool(a.alternative_inputs) != bool(alternative_sample_names(cfg.combine)):
        raise ValueError('Alternative configuration and --alternative_inputs must be supplied together')
    if a.alternative_inputs:
        alternative = merge_outputs(a.alternative_inputs)
        policy['alternative_coverage'] = validate_slim_alternative(output, alternative, cfg, a.year, a.fileset_json)
        policy['alternative_inputs'] = {str(Path(x).resolve()): hashlib.sha256(Path(x).read_bytes()).hexdigest()
                                        for x in a.alternative_inputs}
    na = yaml.safe_load(Path(a.not_applicable).read_text()) if a.not_applicable else {}
    dest.mkdir(parents=True)
    save(output, str(dest/'scored.coffea'))
    (dest/'scoring_policy.json').write_text(json.dumps(policy, indent=2, sort_keys=True)+'\n')
    if not a.score_only:
        print(write_cards(output, cfg, routeb, a.arm, a.year, dest/'cards', policy, na, alternative))
    else:
        print(dest/'scored.coffea')


if __name__ == '__main__':main()
