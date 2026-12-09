#!/usr/bin/env python3
"""Score the merged train-mode trees of one era with the registered model of a signal arm.

    python3 scripts/mva/run_inference.py -w hww_legacy_slim_ab -y 2022postEE --arm A --input_root $ROOT

Reads <root>/outputs/<wf>__train_merged/<era>/<shift>/<sample>.parquet (run_postprocess.py
--mode train), applies the arm's signal selection, scores every event with the fold
model that did not train on it (fold = event % k), and writes
<root>/outputs/<wf>__train_merged/<era>/mva_<arm>[_STALE]/<shift>/<sample>.parquet
holding event plus mva_score_<class> in the row order of the arm-selected tree.
Weights and features are not copied; make_combine_inputs.py joins them back.

Model: --model_manifest, else workflow YAML inference.models.<arm>, else
<root>/registered_<arm>/meta.yaml (scripts/mva/register_folds.py). A model flagged
`stale` in the YAML is used with a warning and its outputs are labelled STALE.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def inputs_sha256(workflow, eras, root):
    """The split's input identity (split_slim.py --input_root) over the model's training eras."""
    from analysis.sinks.slim_inputs import merged_dir
    shas = {}
    for era in eras:
        summary = merged_dir(workflow, era, root) / 'summary.json'
        if not summary.is_file():
            return None
        shas[era] = json.loads(summary.read_text())['inventory_sha256']
    return hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest()


def score_dir(workflow, year, arm, root, stale):
    from analysis.sinks.slim_inputs import merged_dir
    return merged_dir(workflow, year, root) / (f'mva_{arm}' + ('_STALE' if stale else ''))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-w', '--workflow', required=True)
    p.add_argument('-y', '--year', required=True)
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--input_root', '--output_root', dest='input_root', required=True, help='output root of the train production / postprocess')
    p.add_argument('--model_manifest', help='registered meta.yaml (default: workflow YAML, then <root>/registered_<arm>)')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--rescore', action='store_true', help='replace existing scores of this arm/era')
    p.add_argument('--allow_diagnostic_model', action='store_true', help='isolated software checks only')
    a = p.parse_args()

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from analysis.features.hww import FEATURES, matrix, signature, selection_signature
    from analysis.filesets.utils import get_dataset_config
    from analysis.models.registry import FoldModels, resolve_model
    from analysis.processors.base import _routeb_provenance
    from analysis.sinks.slim_inputs import MergedSlimInputs, merged_dir
    from analysis.stitching.hplusc_routeb import RouteBConfig
    from analysis.workflows.config import WorkflowConfigBuilder
    from scripts.combine.build_cards_from_templates import negrw_identity
    from scripts.combine.slim_templates import arm_config, check_model_binding

    cfg = arm_config(WorkflowConfigBuilder(a.workflow).build_workflow_config(), a.arm)
    routeb = RouteBConfig.from_workflow(a.workflow)
    if routeb is None or not routeb.defer_selection:
        p.error('Use an inclusive A/B workflow (stitching.hplusc_routeb.defer_selection)')
    manifest, stale = resolve_model(a.workflow, a.arm, a.model_manifest, a.input_root)
    models = FoldModels(manifest, signature(cfg), selection_signature(cfg), cfg.combine['classes'], a.folds,
                        a.allow_diagnostic_model, year=a.year, slim_arm=a.arm, stale=stale)
    source = MergedSlimInputs(merged_dir(a.workflow, a.year, a.input_root), a.workflow, a.year, cfg,
                              get_dataset_config(a.year), signature(cfg), selection_signature(cfg),
                              negrw_identity(cfg), _routeb_provenance(a.workflow), a.folds)
    if not stale:
        eras = models.meta.get('training_data', {}).get('split_eras', [])
        check_model_binding(models, a.arm, source, input_manifest_sha256=inputs_sha256(a.workflow, eras, a.input_root))
    dest = score_dir(a.workflow, a.year, a.arm, a.input_root, stale)
    if dest.exists():
        if not a.rescore:
            p.error(f'{dest} exists; pass --rescore to replace it')
        shutil.rmtree(dest)
    tmp = dest.parent / (dest.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    classes = list(cfg.combine['classes'])
    rows = {}
    for table, md, _ in source.tables(routeb, a.arm):
        event = table['event'].to_numpy()
        scores = (models.score(matrix({k: table[k].to_numpy() for k in FEATURES}), event) if len(table)
                  else np.empty((0, len(classes)), dtype=np.float32))
        out = pa.table({'event': event, **{f'mva_score_{c}': scores[:, i] for i, c in enumerate(classes)}})
        meta = dict(sample=md['sample'], shift=md['shift'], year=a.year, arm=a.arm,
                    model_manifest_sha256=models.manifest_hash, stale_model=stale or '',
                    inventory_sha256=source.inventory_sha256)
        path = tmp / md['shift'] / f'{md["sample"]}.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out.replace_schema_metadata({k.encode(): str(v).encode() for k, v in meta.items()}), path)
        rows[f'{md["sample"]}/{md["shift"]}'] = len(table)
    provenance = dict(workflow=a.workflow, year=a.year, arm=a.arm, model_manifest=str(models.path),
                      model_manifest_sha256=models.manifest_hash, stale_model=stale,
                      diagnostic_model=bool(models.meta.get('diagnostic_only', False)), folds=a.folds,
                      classes=classes, inventory_sha256=source.inventory_sha256, rows=rows)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / 'provenance.json').write_text(json.dumps(provenance, indent=1, sort_keys=True) + '\n')
    tmp.rename(dest)
    print(f'{dest}: {len(rows)} trees, {sum(rows.values())} events' + (f'  [STALE MODEL: {stale}]' if stale else ''))


if __name__ == '__main__':
    main()
