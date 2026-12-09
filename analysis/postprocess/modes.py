"""run_postprocess.py --mode train|run: completeness checks and merging of job outputs.

train: every prepared job (condor/<workflow>__train/<era>/*/partitions.json) must have
       its marker and trees; per-chunk/shift row coverage is proven against the
       markers (SlimInputs), then the trees are merged per sample and shift into
       <root>/outputs/<workflow>__train_merged/<era>/<shift>/<sample>.parquet.
run:   every prepared job's .coffea must exist; the job outputs are accumulated
       (refusing mixed provenance or duplicate chunks) into
       <root>/outputs/<workflow>__run_<arm>_merged/<era>/run.coffea.
"""
import hashlib
import json
import logging
import shutil
from pathlib import Path


def _job_dirs(condor_dir, job_workflow, era):
    era_dir = Path(condor_dir) / job_workflow / era
    jobs = sorted(p for p in era_dir.iterdir() if p.is_dir()) if era_dir.is_dir() else []
    if not jobs:
        raise SystemExit(f'No prepared jobs under {era_dir}; prepare them with runner.py')
    return jobs


def _checked_output_path(arguments, output_root=None):
    from analysis.sinks.slim_inputs import canonical
    path = Path(canonical(arguments['output_path'])).resolve()
    if output_root is not None:
        root = Path(canonical(output_root)).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            raise ValueError(f'Prepared job output {path} is outside --output_root {root}')
        if len(path.parents) < 4 or path.parents[2].parent != root:
            raise ValueError(f'Prepared job output {path} has a different campaign root than {root}')
    return path


def _replace(dest, remerge):
    dest = Path(dest)
    if dest.exists():
        if not remerge:
            raise SystemExit(f'{dest} exists; pass --remerge to rebuild it from the job outputs')
        shutil.rmtree(dest)
    tmp = dest.parent / (dest.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return tmp


def merge_train(workflow, era, condor_dir='condor', folds=5, exclusions=None, fileset_json=None, remerge=False, output_root=None):
    from analysis.features.hww import signature, selection_signature
    from analysis.filesets.utils import get_dataset_config
    from analysis.processing_checks import check_dataset_coverage, load_exclusions, sample_kind
    from analysis.processors.base import _routeb_provenance
    from analysis.sinks.slim_inputs import SlimInputs, write_merged
    from analysis.stitching.hplusc_routeb import RouteBConfig
    from analysis.workflows.config import WorkflowConfigBuilder
    from scripts.combine.build_cards_from_templates import negrw_identity
    from scripts.mva.build_slim_input_manifest import freeze
    cfg = WorkflowConfigBuilder(workflow).build_workflow_config()
    jobs = _job_dirs(condor_dir, f'{workflow}__train', era)
    paths = [_checked_output_path(json.loads((job / 'arguments.json').read_text()), output_root) for job in jobs]
    output_path = paths[0]
    root = output_path.parents[2].parent  # <root>/outputs/<workflow>__train/<era>/<dataset>
    inventory = freeze(workflow, [era], condor_dir, cfg, output_root)
    raw = json.dumps(inventory, sort_keys=True).encode()
    routeb = RouteBConfig.from_workflow(workflow)
    datasets = get_dataset_config(era)
    source = SlimInputs(inventory, workflow, era, cfg, datasets, signature(cfg), selection_signature(cfg),
                        negrw_identity(cfg), _routeb_provenance(workflow) if routeb is not None else None, folds)
    mc = {s for s in source.output['samples'] if sample_kind(s, datasets[s]) == 'mc'}
    coverage = check_dataset_coverage(workflow, era, mc, source.output['execution_checks']['files'],
                                      load_exclusions(exclusions), fileset_json)
    from analysis.sinks.slim_inputs import merged_dir
    dest = merged_dir(workflow, era, root)
    tmp = _replace(dest, remerge)
    (tmp / 'inputs.json').write_bytes(raw)
    summary = write_merged(source, tmp, hashlib.sha256(raw).hexdigest())
    (tmp / 'coverage.json').write_text(json.dumps(coverage, indent=1, sort_keys=True, default=sorted) + '\n')
    tmp.rename(dest)
    logging.info(f'{era}: {source.marker_count} jobs, {len(summary["rows"])} merged trees -> {dest}')
    return dest, summary


def merge_run(workflow, era, arm=None, condor_dir='condor', remerge=False, exclusions=None, fileset_json=None, output_root=None):
    from coffea.util import save
    from analysis.utils.output_dir_maker import output_workflow_name
    from scripts.combine.build_cards_from_templates import merge_outputs
    job_workflow = output_workflow_name(workflow, 'run', arm)
    jobs = _job_dirs(condor_dir, job_workflow, era)
    files, missing = [], []
    for job in jobs:
        arguments = json.loads((job / 'arguments.json').read_text())
        if arguments.get('mode') != 'run' or arguments.get('arm') != arm or arguments.get('year') != era:
            raise SystemExit(f'{job}: prepared for {arguments.get("mode")}/{arguments.get("arm")}, not run/{arm}')
        _checked_output_path(arguments, output_root)
        partitions = json.loads((job / 'partitions.json').read_text())
        for jobid in partitions:
            marker = Path(arguments['output_path']) / f'{job.name}_{jobid}.coffea'
            (files if marker.is_file() else missing).append(marker)
    if missing:
        raise SystemExit(f'{len(missing)} RUN job outputs missing, e.g. {[str(m) for m in missing[:5]]}')
    output = merge_outputs(files)
    if arm is not None and output['provenance'].get('signal_arm') != {arm}:
        raise SystemExit(f'RUN outputs are not all arm {arm}')
    from analysis.filesets.utils import get_dataset_config
    from analysis.processing_checks import check_dataset_coverage, load_exclusions, sample_kind
    datasets = get_dataset_config(era)
    mc = {s for s in output['samples'] if sample_kind(s, datasets[s]) == 'mc'}
    coverage = check_dataset_coverage(workflow, era, mc, output['execution_checks']['files'],
                                      load_exclusions(exclusions), fileset_json)
    root = Path(json.loads((jobs[0] / 'arguments.json').read_text())['output_path']).parents[2].parent
    dest = root / 'outputs' / f'{job_workflow}_merged' / era
    tmp = _replace(dest, remerge)
    save(output, str(tmp / 'run.coffea'))
    (tmp / 'coverage.json').write_text(json.dumps(coverage, indent=1, sort_keys=True, default=sorted) + '\n')
    tmp.rename(dest)
    logging.info(f'{era}: {len(files)} RUN job outputs -> {dest / "run.coffea"}')
    return dest / 'run.coffea'
