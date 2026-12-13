"""Shared, read-only helpers for the schema-3 legacy-slim plotting/diagnostic tools.

Nothing here re-derives normalization: it calls the existing reader
(analysis.sinks.slim_inputs.SlimInputs), the full-generated physics scale
(scripts.mva.split_slim.physics_scales, which already uses Route-B
sink_scale_factors for arm B) and reproduces the selected-yield negrw
renormalization convention of scripts/combine/slim_templates.py +
build_cards_from_templates.normalize_record:
  * nominal and physical weight variations: sum(signed_weight_nominal)/sum(weight_nominal)
  * the negrw ensemble nuisance Up/Down: sum(signed_weight_nominal)/sum(weight_<nuis><dir>)
  * object shifts: the shifted tree's own signed/corrected nominal sums
all per (era, sample) over the arm-selected rows. The functions only read.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from analysis.processing_checks import sample_kind

CERNBOX = 'https://cernbox.cern.ch/files/spaces'


def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def cernbox(path):
    p = str(Path(path).absolute()).replace('/eos/home-c/', '/eos/user/c/')
    return CERNBOX + p if p.startswith('/eos/user/') else None


def new_dir(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    path.mkdir(parents=True)
    return path


def write_json(path, obj):
    with open(path, 'x') as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=_jsonable)
        f.write('\n')


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


def output_manifest(outdir, inputs, extra=None):
    """sha256 of every written file (except the manifest) plus pinned inputs."""
    outdir = Path(outdir)
    files = {str(p.relative_to(outdir)): dict(sha256=sha256(p), size=p.stat().st_size)
             for p in sorted(outdir.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    body = dict(outputs=files, inputs=inputs, **(extra or {}))
    write_json(outdir / 'manifest.json', body)
    return body


def is_mc(source, sample):
    return sample_kind(sample, source.datasets[sample]) == 'mc'


def class_of(cfg, source, sample):
    """Unique card class of a sample (same rule as make_process_hists)."""
    proc = source.datasets[sample]['process'].strip()
    combine = cfg.combine
    names = [p for p, procs in combine['process_map'].items() if proc in procs and p in combine['classes']]
    if len(names) != 1:
        raise ValueError(f'{sample}: process {proc!r} has no unique card mapping')
    return names[0]


def negrw_renorm(source, routeb, arm, nuisance):
    """(sample, shift) -> {'nominal': raw/corr, '<nuis>Up': ..., '<nuis>Down': ...} for negrw-applied MC.

    One full read of the arm-selected tables. Samples without negrw get no entry (factor 1)."""
    sums = {}
    for table, md, applied in source.tables(routeb, arm):
        if not applied or not len(table):
            continue
        s = sums.setdefault((md['sample'], md['shift']), {'raw': 0., 'corr': 0., 'up': 0., 'down': 0.})
        s['raw'] += float(table['signed_weight_nominal'].to_numpy().sum())
        s['corr'] += float(table['weight_nominal'].to_numpy().sum())
        for d, k in (('Up', 'up'), ('Down', 'down')):
            col = f'weight_{nuisance}{d}'
            if col in table.column_names:
                s[k] += float(table[col].to_numpy().sum())
    out = {}
    for key, s in sums.items():
        if s['corr'] == 0:
            raise ValueError(f'{key}: zero selected negrw normalization')
        f = {'nominal': s['raw'] / s['corr']}
        for d, k in (('Up', 'up'), ('Down', 'down')):
            if s[k] != 0:
                f[nuisance + d] = s['raw'] / s[k]
        out[key] = f
    return out
