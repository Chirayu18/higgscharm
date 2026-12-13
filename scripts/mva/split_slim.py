#!/usr/bin/env python3
"""Prepare nominal schema-3 slim trees for the existing b-hive fold pipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from analysis.features.hww import signature, selection_signature
from analysis.filesets.utils import get_dataset_config
from analysis.processing_checks import check_dataset_coverage, sample_kind
from analysis.processors.base import _routeb_provenance
from analysis.sinks.slim_inputs import SlimInputs, MergedSlimInputs, merged_dir
from analysis.stitching.hplusc_routeb import RouteBConfig
from analysis.stitching.routeb_io import sink_scale_factors
from analysis.workflows.config import WorkflowConfigBuilder
from scripts.combine.build_cards_from_templates import load_lumi, negrw_identity
from scripts.mva.split_folds import ROLES, VALIDATION, check_label_order, load_year_exclusions, write_split



MIXED_ROWS_PER_SHARD = 100_000
MIX_SEED = 20261211


def write_split_mixed(tables, metadata, inputs, output, k, rows_per_shard=MIXED_ROWS_PER_SHARD, seed=MIX_SEED):
    """Like split_folds.write_split, but each fold's shards are a seeded random mixture of all samples.

    b-hive's DatasetConstructor shuffles only the order of its input files and then packs their rows
    sequentially into small LZ4 chunks; per-sample shards therefore gave ~98% single-class chunks and
    near single-class training batches, which BatchNorm in training mode can exploit (2026-12-10/11 study:
    train loss collapsed, held-out separation degraded, best epoch 0-1). The events, weights, folds and
    labels are unchanged; only which file and position a row sits in differs."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite split directory: {output}')
    if not metadata or len(set(metadata)) != 1 or any(x is None for x in metadata[0]):
        raise ValueError('Inputs have missing or inconsistent feature/selection metadata')
    common = set.intersection(*(set(t.column_names) for _, t in tables))
    for needed in ('fold', 'label', 'event', 'sample', 'weight'):
        if needed not in common:
            raise ValueError(f'Column {needed} missing from some supervised inputs')
    columns = [c for c in tables[0][1].column_names if c in common]
    md = {b'features_hash': metadata[0][0], b'selection_hash': metadata[0][1], b'folds': metadata[0][2],
          b'shard_layout': b'mixed_shuffled'}
    output.mkdir(parents=True)
    lists = {i: {s: [] for s in ROLES} for i in range(k)}
    counts = {i: {s: 0 for s in ROLES} for i in range(k)}
    rng = np.random.default_rng(seed)
    n_shard = 0
    for f in range(k):
        parts = []
        for _, table in tables:
            mask = (table['fold'].to_numpy() == f) & (table['label'].to_numpy() >= 0)
            if mask.any():
                parts.append(table.select(columns).replace_schema_metadata(None).filter(pa.array(mask)))
        if not parts:
            continue
        fold_table = pa.concat_tables(parts, promote_options='default')
        fold_table = fold_table.take(pa.array(rng.permutation(fold_table.num_rows)))
        for start in range(0, fold_table.num_rows, rows_per_shard):
            chunk = fold_table.slice(start, rows_per_shard)
            dest = output / f'shard_{n_shard:06d}_fold_{f}.parquet'
            n_shard += 1
            pq.write_table(chunk.replace_schema_metadata(md), dest)
            for heldout in range(k):
                role = 'test' if f == heldout else 'train'
                lists[heldout][role].append(str(dest.resolve()))
                counts[heldout][role] += chunk.num_rows
    for f, roles in lists.items():
        if not roles['train'] or not roles['test']:
            raise ValueError(f'Model {f} has an empty train or test list')
        d = output / f'model_{f}'; d.mkdir()
        for role, paths in roles.items():
            # b-hive stops reading a filelist at the first empty line: no blank lines.
            (d / (role + '.txt')).write_text('\n'.join(paths) + '\n')
    info = {'schema_version': 2, 'folds': k, 'fold_field': 'event',
            'features_hash': metadata[0][0].decode(),
            'selection_hash': metadata[0][1].decode(),
            'inputs': [{'path': str(Path(x).resolve()), 'sha256': hashlib.sha256(Path(x).read_bytes()).hexdigest()}
                       for x in sorted(set(map(str, inputs)))],
            'validation': VALIDATION,
            'shard_layout': {'mode': 'mixed_shuffled', 'rows_per_shard': rows_per_shard, 'seed': seed,
                             'columns': columns, 'n_shards': n_shard},
            'weight_column': {'name': 'weight',
                              'definition': 'weight_nominal*lumi*xsec/sumw(all TRAIN chunks, pre-selection)',
                              'consumed_by_bhive_2dcats': False,
                              'note': 'HPlusCHToWW_2dcats uses reweighting_mode=class from unweighted class counts'},
            'models': {i: {'test_fold': i, 'excluded_fold': i,
                           'train_folds': [x for x in range(k) if x != i],
                           'rows': counts[i],
                           'train_list': f'model_{i}/train.txt', 'test_list': f'model_{i}/test.txt'}
                       for i in range(k)}}
    info['filelist_sha256'] = hashlib.sha256(json.dumps(info['inputs'], sort_keys=True).encode()).hexdigest()
    for i in range(k):
        for role in ROLES:
            info['models'][i][role + '_list_sha256'] = hashlib.sha256(
                (output / f'model_{i}' / f'{role}.txt').read_bytes()).hexdigest()
    (output / 'split_manifest.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def physics_scales(source, routeb, arm, lumi):
    ds, samples = source.datasets, source.output['samples']
    mc = {s: e for s, e in samples.items() if sample_kind(s, ds[s]) == 'mc'}
    scales = {}
    for s, e in mc.items():
        sw, xs = float(e['sumw']), float(ds[s]['xsec'])
        if not np.isfinite(sw) or sw == 0 or not np.isfinite(xs) or xs <= 0:
            raise ValueError(f'Invalid full-generated normalization for {s}')
        scales[s] = lumi * xs / sw
    if arm == 'B':
        stitched, _ = sink_scale_factors(routeb, mc, lumi,
                        {s: float(ds[s]['xsec']) for s in mc}, era_samples=ds)
        scales.update({s: v['scale'] for s, v in stitched.items()})
    elif sum(routeb.scheme_of(s) == '4FS' for s in mc) > 1:
        raise ValueError('Arm A currently supports one central 4FS dataset per era')
    return scales


def prepare_split(sources, cfg, routeb, arm, output, k=5, luminosities=None, alternative_names=None):
    check_label_order(cfg)
    excluded = {'data_rows': 0, 'alternative_rows': 0}
    if arm not in ('A', 'B') or not routeb.defer_selection:
        raise ValueError('Choose A or B on inclusive slim inputs')
    tables, paths = [], []
    from scripts.combine.alternative_templates import alternative_sample_names
    alternatives = alternative_sample_names(cfg.combine) | set(alternative_names or ())
    if len({s.year for s in sources}) != len(sources):
        raise ValueError('One slim source per era')
    for source in sources:
        # Alternatives (combine.alternative_samples, e.g. tt hDamp) never enter training; an
        # hDamp-like sample that is not declared as an alternative is refused outright.
        bad = sorted(s for s in source.output['samples'] if 'hdamp' in s.lower() and s not in alternatives)
        if bad:
            raise ValueError(f'Undeclared alternative samples must not enter nominal training: {bad}')
        scales = physics_scales(source, routeb, arm,
                  load_lumi(source.year) if luminosities is None else luminosities[source.year])
        selected = []
        raw, corrected = {}, {}
        for table, md, applied in source.tables(routeb, arm, nominal_only=True):
            if sample_kind(md['sample'], source.datasets[md['sample']]) == 'data':
                excluded['data_rows'] += len(table)
                continue
            if md['sample'] in alternatives:
                excluded['alternative_rows'] += len(table)
                continue
            if not len(table):
                continue
            if np.any(table['label'].to_numpy() < 0):
                raise ValueError('Unlabelled MC in supervised input')
            sample = md['sample']
            if applied:
                raw[sample] = raw.get(sample, 0.) + table['signed_weight_nominal'].to_numpy().sum()
                corrected[sample] = corrected.get(sample, 0.) + table['weight_nominal'].to_numpy().sum()
            selected.append((table, md, applied))
        for table, md, applied in selected:
            scale = scales[md['sample']]
            if applied:
                denominator = corrected[md['sample']]
                if denominator == 0:
                    raise ValueError('Zero selected negrw normalization')
                scale *= raw[md['sample']] / denominator
            table = table.append_column('weight', pa.array(table['weight_nominal'].to_numpy() * scale))
            tables.append((md['path'], table))
            paths.append(md['path'])
    if not tables:
        raise ValueError('No nominal supervised slim rows')
    keys = {(s.feature_hash, s.selection_hash, s.negrw_hash, s.routeb_provenance, s.folds) for s in sources}
    if len(keys) != 1 or k != sources[0].folds:
        raise ValueError('Slim sources disagree on features/selection/negrw/stitching/folds')
    first = tables[0][1].schema.metadata
    metadata = [(first[b'features_hash'], first[b'selection_hash'], first[b'folds'])]
    info = write_split_mixed(tables, metadata, paths, output, k)
    first = sources[0]
    info.update(source_mode='train', legacy_slim_schema_version=3, signal_arm=arm,
                eras=sorted(s.year for s in sources), negrw_policy='already applied; no rescoring',
                classes=list(cfg.combine['classes']),
                slim_provenance=dict(features_hash=first.feature_hash, selection_hash=first.selection_hash,
                                     negrw_model_sha256=first.negrw_hash, routeb_stitching=first.routeb_provenance,
                                     required_object_shifts={s.year: s.required_shifts for s in sources},
                                     markers={s.year: s.marker_count for s in sources}),
                excluded_rows=excluded)
    info['weight_column']['definition'] = 'schema-3 corrected nominal weight * full-generated physics scale * sample/era selected-yield negrw renormalization'
    (Path(output) / 'split_manifest.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-w', '--workflow', required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--input_root', help='output root of run_postprocess.py --mode train (merged trees)')
    src.add_argument('--input_manifest', help='frozen job-tree inventory (build_slim_input_manifest.py)')
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--eras', nargs='+', help='default: every era merged under --input_root')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--output', required=True)
    p.add_argument('--exclusions')
    p.add_argument('--fileset_json', help='JSON map era -> frozen fileset JSON path')
    p.add_argument('--card_policy', help='card policy whose alternative samples must stay out of training')
    a = p.parse_args()
    if a.input_root and not a.eras:
        base = Path(a.input_root) / 'outputs' / f'{a.workflow}__train_merged'
        a.eras = sorted(d.name for d in base.iterdir() if (d / 'summary.json').is_file()) if base.is_dir() else []
    if not a.eras:
        p.error('No eras: give --eras, or merge them first with run_postprocess.py --mode train')
    if a.folds < 3 or len(set(a.eras)) != len(a.eras):
        p.error('Use at least 3 folds and distinct eras')
    cfg = WorkflowConfigBuilder(a.workflow).build_workflow_config()
    routeb = RouteBConfig.from_workflow(a.workflow)
    if routeb is None or not routeb.defer_selection:
        p.error('Use the inclusive A/B legacy-slim workflow')
    manifest = json.loads(Path(a.input_manifest).read_text()) if a.input_manifest else None
    exclusions = load_year_exclusions(a.exclusions)
    filesets = json.loads(Path(a.fileset_json).read_text()) if a.fileset_json else {}
    sources = []
    for era in a.eras:
        common = (a.workflow, era, cfg, get_dataset_config(era), signature(cfg), selection_signature(cfg),
                  negrw_identity(cfg), _routeb_provenance(a.workflow), a.folds)
        source = (MergedSlimInputs(merged_dir(a.workflow, era, a.input_root), *common) if a.input_root
                  else SlimInputs(manifest, *common))
        if a.input_root:
            # coverage was proven, and recorded, when run_postprocess.py --mode train merged this era
            exclusions[era] = json.loads((merged_dir(a.workflow, era, a.input_root) / 'coverage.json').read_text())['excluded']
        else:
            mc = {s for s in source.output['samples'] if sample_kind(s, source.datasets[s]) == 'mc'}
            check_dataset_coverage(a.workflow, era, mc, source.output['execution_checks']['files'],
                                   exclusions.get(era, {}), filesets.get(era))
        sources.append(source)
    alternatives = None
    if a.card_policy:
        from scripts.combine.template_prescriptions import load_card_policy
        from scripts.combine.alternative_templates import alternative_sample_names
        alternatives = alternative_sample_names(load_card_policy(cfg, a.card_policy).combine)
    info = prepare_split(sources, cfg, routeb, a.arm, a.output, a.folds, alternative_names=alternatives)
    # identity of the training inputs: the frozen inventory, or every merged era's inventory
    inputs_sha = (hashlib.sha256(Path(a.input_manifest).read_bytes()).hexdigest() if a.input_manifest else
                  hashlib.sha256(json.dumps({s.year: s.inventory_sha256 for s in sources}, sort_keys=True).encode()).hexdigest())
    info.update(workflow=a.workflow, exclusions=exclusions, input_manifest_sha256=inputs_sha,
                input_root=str(Path(a.input_root).resolve()) if a.input_root else None)
    (Path(a.output) / 'split_manifest.json').write_text(json.dumps(info, indent=2) + '\n')
    print(Path(a.output) / 'split_manifest.json')


if __name__ == '__main__':main()
