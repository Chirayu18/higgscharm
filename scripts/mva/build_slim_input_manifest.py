#!/usr/bin/env python3
"""Build (freeze) the complete legacy-slim input manifest for split_slim.py / score_slim.py.

Reads the condor job directories written by submit_condor.py
(<condor_dir>/<workflow>__legacy_slim/<era>/<dataset>/{partitions,arguments}.json),
and lists for every partition its expected coffea marker and input files. Every
expected marker must exist; nothing is inferred from which outputs happen to be
present. Parquet shards are enumerated under each partition's own directory; the
readers then prove per-marker/shift row coverage and refuse orphans/duplicates.
The configured MC object shifts are frozen per era (required_object_shifts), so
a shift missing from every sample cannot shrink the card silently.

Writes one new JSON (refuses to overwrite). Never submits or deletes anything.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real(path):
    """Canonical EOS spelling, then symlinks resolved: aliases must not double-count."""
    from analysis.sinks.slim_inputs import canonical
    return str(Path(canonical(path)).resolve())


def freeze(workflow, eras, condor_dir, cfg, output_root=None):
    from analysis.sinks.slim_inputs import required_object_shifts, canonical
    job_workflow = f'{workflow}__legacy_slim'
    inventory = dict(workflow=workflow, coffea=[], parquets=[], expected_partitions=[],
                     required_object_shifts={}, job_records=[])
    missing = []
    for era in eras:
        inventory['required_object_shifts'][era] = required_object_shifts(cfg, era)
        era_dir = Path(condor_dir) / job_workflow / era
        datasets = sorted(p for p in era_dir.iterdir() if p.is_dir()) if era_dir.is_dir() else []
        listed_dirs, parquet_root = set(), None
        if not datasets:
            raise ValueError(f'{era_dir}: no job directories')
        for job in datasets:
            partitions_file, arguments_file = job / 'partitions.json', job / 'arguments.json'
            partitions = json.loads(partitions_file.read_text())
            arguments = json.loads(arguments_file.read_text())
            if (arguments.get('workflow') != workflow or arguments.get('year') != era
                    or arguments.get('mode') != 'legacy_slim' or arguments.get('dataset') != job.name):
                raise ValueError(f'{arguments_file}: job arguments differ from {workflow}/{era}/{job.name}/legacy_slim')
            inventory['job_records'].append(dict(partitions=str(partitions_file), partitions_sha256=sha256(partitions_file),
                                                 arguments=str(arguments_file), arguments_sha256=sha256(arguments_file)))
            output_path = Path(canonical(arguments['output_path']))
            if output_root is not None and not str(output_path).startswith(canonical(output_root).rstrip('/') + '/'):
                raise ValueError(f'{arguments_file}: output_path {output_path} is outside --output_root {output_root}')
            listed = set()
            listed_dirs.add(real(output_path))  # marker directory shares the era level with shard dirs
            location = arguments['output_location']
            if location.startswith('root:'):
                location = '/' + location.split('//', 2)[-1].lstrip('/')  # xrootd URL -> fuse path
            root = Path(canonical(location))
            if parquet_root is not None and root != parquet_root:
                raise ValueError(f'{era}: jobs write parquet under different roots ({parquet_root}, {root})')
            parquet_root = root
            for jobid, files in sorted(partitions.items(), key=lambda kv: int(kv[0])):
                (key, lfns), = files.items()
                name = f'{job.name}_{jobid}'  # condor/submit.sh always runs --dataset <name>_<jobid>
                marker = output_path / f'{name}.coffea'
                listed.add(real(marker))
                shard_dir = parquet_root / job_workflow / era / name
                listed_dirs.add(real(shard_dir))
                if not marker.is_file():
                    missing.append(str(marker))
                    continue
                inventory['coffea'].append(canonical(marker))
                inventory['expected_partitions'].append(dict(marker=canonical(marker), era=era,
                                                             sample=job.name, lfns=list(lfns)))
                if shard_dir.is_dir():
                    inventory['parquets'] += sorted(canonical(p) for p in shard_dir.rglob('*.parquet'))
            # Orphans: a marker in this job's output directory that no frozen partition lists.
            orphans = sorted(str(p) for p in output_path.glob(f'{job.name}_*.coffea') if real(p) not in listed)
            if orphans:
                raise ValueError(f'Orphan markers not in frozen partitions: {orphans[:5]}')
        era_parquets = parquet_root / job_workflow / era if datasets else None
        if era_parquets is not None and era_parquets.is_dir():
            stray = sorted(str(p) for p in era_parquets.iterdir() if p.is_dir() and real(p) not in listed_dirs)
            if stray:
                raise ValueError(f'Orphan parquet directories not in frozen partitions: {stray[:5]}')
    if missing:
        raise ValueError(f'{len(missing)} expected markers are missing, e.g. {missing[:5]}')
    for what in ('parquets', 'coffea'):
        resolved = [real(p) for p in inventory[what]]
        if len(set(resolved)) != len(resolved):
            raise ValueError(f'Duplicate {what} paths (after EOS alias/symlink resolution)')
    lfns = [(e['era'], e['sample'], l) for e in inventory['expected_partitions'] for l in e['lfns']]
    if len(set(lfns)) != len(lfns):
        raise ValueError('An input file appears in two frozen partitions')
    return inventory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-w', '--workflow', required=True)
    p.add_argument('--eras', nargs='+', required=True)
    p.add_argument('--jobs_dir', '--condor_dir', dest='condor_dir', required=True,
                   help='frozen condor/ directory written when the campaign was prepared')
    p.add_argument('--output_root', required=True, help='campaign --output_root; every marker must lie below it')
    p.add_argument('--output', required=True, help='new inventory JSON')
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    from analysis.workflows.config import WorkflowConfigBuilder
    cfg = WorkflowConfigBuilder(a.workflow).build_workflow_config()
    inventory = freeze(a.workflow, a.eras, a.condor_dir, cfg, a.output_root)
    with out.open('x') as f:
        json.dump(inventory, f, indent=1, sort_keys=True)
        f.write('\n')
    Path(str(out) + '.sha256').write_text(f'{sha256(out)}  {out.name}\n')
    print(out, len(inventory['coffea']), 'markers', len(inventory['parquets']), 'parquets')


if __name__ == '__main__':
    main()
