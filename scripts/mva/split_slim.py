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
from analysis.features.hww import signature, selection_signature
from analysis.filesets.utils import get_dataset_config
from analysis.processing_checks import check_dataset_coverage, sample_kind
from analysis.processors.base import _routeb_provenance
from analysis.sinks.slim_inputs import SlimInputs
from analysis.stitching.hplusc_routeb import RouteBConfig
from analysis.stitching.routeb_io import sink_scale_factors
from analysis.workflows.config import WorkflowConfigBuilder
from scripts.combine.build_cards_from_templates import load_lumi, negrw_identity
from scripts.mva.split_folds import check_label_order, load_year_exclusions, write_split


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


def prepare_split(sources, cfg, routeb, arm, output, k=5, luminosities=None):
    check_label_order(cfg)
    if arm not in ('A', 'B') or not routeb.defer_selection:
        raise ValueError('Choose A or B on inclusive slim inputs')
    tables, paths = [], []
    for source in sources:
        if any('hdamp' in s.lower() for s in source.output['samples']):
            raise ValueError('Alternative hDamp samples must not enter nominal training')
        scales = physics_scales(source, routeb, arm,
                  load_lumi(source.year) if luminosities is None else luminosities[source.year])
        selected = []
        raw, corrected = {}, {}
        for table, md, applied in source.tables(routeb, arm, nominal_only=True):
            if sample_kind(md['sample'], source.datasets[md['sample']]) == 'data' or not len(table):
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
    first = tables[0][1].schema.metadata
    metadata = [(first[b'features_hash'], first[b'selection_hash'], first[b'folds'])]
    info = write_split(tables, metadata, paths, output, k)
    info.update(source_mode='legacy_slim', legacy_slim_schema_version=3, signal_arm=arm,
                eras=[s.year for s in sources], negrw_policy='already applied; no rescoring')
    info['weight_column']['definition'] = 'schema-3 corrected nominal weight * full-generated physics scale * sample/era selected-yield negrw renormalization'
    (Path(output) / 'split_manifest.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-w', '--workflow', required=True)
    p.add_argument('--input_manifest', required=True)
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--eras', nargs='+', required=True)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--output', required=True)
    p.add_argument('--exclusions')
    p.add_argument('--fileset_json', help='JSON map era -> frozen fileset JSON path')
    a = p.parse_args()
    if a.folds < 3 or len(set(a.eras)) != len(a.eras):
        p.error('Use at least 3 folds and distinct eras')
    cfg = WorkflowConfigBuilder(a.workflow).build_workflow_config()
    routeb = RouteBConfig.from_workflow(a.workflow)
    if routeb is None or not routeb.defer_selection:
        p.error('Use the inclusive A/B legacy-slim workflow')
    manifest = json.loads(Path(a.input_manifest).read_text())
    exclusions = load_year_exclusions(a.exclusions)
    filesets = json.loads(Path(a.fileset_json).read_text()) if a.fileset_json else {}
    sources = []
    for era in a.eras:
        source = SlimInputs(manifest, a.workflow, era, cfg, get_dataset_config(era), signature(cfg),
                            selection_signature(cfg), negrw_identity(cfg), _routeb_provenance(a.workflow), a.folds)
        mc = {s for s in source.output['samples'] if sample_kind(s, source.datasets[s]) == 'mc'}
        check_dataset_coverage(a.workflow, era, mc, source.output['execution_checks']['files'],
                               exclusions.get(era, {}), filesets.get(era))
        sources.append(source)
    info = prepare_split(sources, cfg, routeb, a.arm, a.output, a.folds)
    info.update(workflow=a.workflow, exclusions=exclusions,
                input_manifest_sha256=hashlib.sha256(Path(a.input_manifest).read_bytes()).hexdigest())
    (Path(a.output) / 'split_manifest.json').write_text(json.dumps(info, indent=2) + '\n')
    print(Path(a.output) / 'split_manifest.json')


if __name__ == '__main__':main()
