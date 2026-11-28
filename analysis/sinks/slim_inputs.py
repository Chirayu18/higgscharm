"""Validated schema-3 slim inputs shared by fold preparation and offline scoring."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from coffea import processor
from coffea.util import load

from analysis.features.hww import FEATURES, event_folds, matrix
from analysis.sinks.hww import labels
from analysis.processing_checks import sample_kind, store_path
from analysis.processors.base import _dataset_matches
from analysis.stitching.slim_ab import arm_mask


def canonical(path):
    return str(Path(str(path).replace('/eos/home-c/cgupta/', '/eos/user/c/cgupta/')).absolute())


# Object shifts each correction emits when `object_shifts` is on (MC only). The
# names are frozen here and in the input inventory: correction code that silently
# drops a shift (e.g. a missing JES field) must fail coverage, not shrink the card.
SHIFT_SOURCES = (('jet', ('CMS_scale_j', 'CMS_res_j', 'CMS_met_unclustered')),
                 ('muon', ('CMS_scale_m', 'CMS_res_m')),
                 ('electron', ('CMS_scale_e', 'CMS_res_e')),
                 ('met_phi', ('met_xy',)))


def required_object_shifts(cfg, year):
    """Sorted MC object-shift names the configured corrections must evaluate."""
    corrections = cfg.corrections_config
    if not corrections.get('object_shifts'):
        return []
    objects = corrections.get('object') or []
    names = [n for key, group in SHIFT_SOURCES if key in objects
             and (key != 'electron' or year.startswith('202')) for n in group]
    return sorted(f'{n}_{year[:4]}{d}' for n in names for d in ('Up', 'Down'))


def distinct(paths, what):
    paths = [canonical(p) for p in paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Empty or duplicate ' + what)
    return paths


class SlimInputs:
    """Prove per-partition/file/chunk/shift row coverage before consuming trees.

    Inventories contain workflow, coffea, parquets and expected_partitions with
    marker/era/sample/lfns. Zero-selected chunks remain in the marker inventory.
    No directory glob or selected-event sum substitutes for this full inventory.
    """
    def __init__(self, inventory, workflow, year, cfg, datasets, feature_hash,
                 selection_hash, negrw_hash, routeb_provenance, folds=5):
        if inventory.get('workflow') != workflow:
            raise ValueError('Input inventory workflow differs')
        self.year, self.cfg, self.datasets, self.folds = year, cfg, datasets, folds
        self.feature_hash, self.selection_hash = feature_hash, selection_hash
        self.negrw_hash, self.routeb_provenance = negrw_hash, routeb_provenance
        if len(cfg.event_selection['categories']) != 1:
            raise ValueError('Slim trees carry no category key; exactly one category is supported')
        self.required_shifts = required_object_shifts(cfg, year)
        frozen = (inventory.get('required_object_shifts') or {}).get(year)
        if frozen is None or sorted(frozen) != self.required_shifts or len(set(frozen)) != len(frozen):
            raise ValueError(f'{year}: inventory required_object_shifts {frozen} differ from the '
                             f'configured corrections {self.required_shifts}; freeze them explicitly')
        self.output = {'samples': {}, 'execution_checks': {'files': {}}}
        # Coverage is proven per partition marker and shift, never only per sample.
        self.expected, self.actual = Counter(), Counter()
        self.owners, self.paths, self.weight_variations = {}, [], {}
        markers = distinct(inventory['coffea'], 'slim markers')
        specs = {canonical(s['marker']): s for s in inventory['expected_partitions']}
        if len(specs) != len(inventory['expected_partitions']) or set(specs) != set(markers):
            raise ValueError('Markers differ from expected partition inventory')
        self.marker_count = 0
        for path in markers:
            spec = specs[path]
            if spec['era'] != year:
                continue
            sample = spec['sample']
            if sample not in datasets:
                raise ValueError('Unknown inventory sample: ' + sample)
            out = load(path)
            wants = dict(mode='legacy_slim', year=year, features_hash=feature_hash,
                         selection_hash=selection_hash, folds=folds,
                         legacy_slim_schema_version=3, negrw_policy='applied_to_weights',
                         signal_retention='inclusive_4fs_3fs',
                         negrw_model_sha256=negrw_hash, routeb_stitching=routeb_provenance)
            for key, want in wants.items():
                got = out.get('provenance', {}).get(key)
                # A workflow without a stitching block records no routeb provenance.
                if got != ({want} if want is not None else None):
                    raise ValueError(f'{path}: incompatible slim {key}')
            ec = out.get('execution_checks', {})
            if (ec.get('expected_entries') is None or ec['expected_entries'] != ec.get('processed_entries')
                    or set(out.get('samples', {})) != {sample} or set(ec.get('files', {})) != {sample}):
                raise ValueError(f'{path}: incomplete partition entry/sample accounting')
            lfns = {store_path(x) for x in spec['lfns']}
            if not lfns or len(lfns) != len(spec['lfns']) or set(ec['files'][sample]) != lfns:
                raise ValueError(f'{path}: partition input files differ or repeat')
            seen = self.output['execution_checks']['files'].setdefault(sample, set())
            if seen & lfns:
                raise ValueError(f'{sample}: duplicate partition input files')
            seen.update(lfns)
            entry = out['samples'][sample]
            if (entry.get('events_read') != ec['processed_entries']
                    or not np.isfinite(entry.get('sumw', np.nan))
                    or not np.isfinite(entry.get('sumw2', np.nan)) or entry['sumw2'] < 0):
                raise ValueError(f'{path}: invalid full-generated statistics')
            chunks = set(entry.get('chunks', ()))
            if not chunks or entry.get('chunks_read') != len(chunks):
                raise ValueError(f'{path}: invalid chunk accounting')
            for chunk in chunks:
                if (sample, chunk) in self.owners:
                    raise ValueError(f'{sample}: duplicate chunk {chunk}')
                self.owners[sample, chunk] = (path, lfns)
            counts = entry.get('selected_events_by_shift', {})
            shifts = entry.get('evaluated_shifts', {})
            if set(counts) != {'nominal', *shifts} or counts['nominal'] != entry.get('selected_events'):
                raise ValueError(f'{path}: invalid per-shift row accounting')
            if any(set(c) != chunks for c in shifts.values()):
                raise ValueError(f'{path}: shift not evaluated on every chunk')
            if sample_kind(sample, datasets[sample]) == 'mc' and sorted(shifts) != self.required_shifts:
                missing = sorted(set(self.required_shifts) - set(shifts))
                extra = sorted(set(shifts) - set(self.required_shifts))
                raise ValueError(f'{path}: object shifts differ from the frozen inventory '
                                 f'(missing {missing}, unexpected {extra})')
            for shift, count in counts.items():
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise ValueError('Invalid selected row count')
                self.expected[path, shift] += count
            fields = {k: deepcopy(entry[k]) for k in ('sumw', 'sumw2', 'events_read', 'chunks_read',
                      'chunks', 'selected_events', 'selected_events_by_shift', 'evaluated_shifts', 'routeb_stitch') if k in entry}
            old = self.output['samples'].get(sample)
            self.output['samples'][sample] = fields if old is None else processor.accumulate([old, fields])
            self.marker_count += 1
        if not self.marker_count:
            raise ValueError('No slim partitions for requested era')
        keys = set()
        for path in distinct(inventory['parquets'], 'slim parquet inputs'):
            pf = pq.ParquetFile(path)
            md = {k.decode(): v.decode() for k, v in (pf.schema_arrow.metadata or {}).items()}
            if md.get('year') != year:
                if md.get('year') not in {s['era'] for s in specs.values()}:
                    raise ValueError(f'{path}: orphan parquet era')
                continue
            wants = dict(processing_mode='legacy_slim', features_hash=feature_hash,
                         selection_hash=selection_hash, folds=str(folds), legacy_slim_schema_version='3',
                         negrw_policy='applied_to_weights', signal_retention='inclusive_4fs_3fs', negrw_model_sha256=negrw_hash,
                         routeb_stitching=routeb_provenance)
            for key, want in wants.items():
                if md.get(key) != want:
                    raise ValueError(f'{path}: incompatible parquet {key}')
            sample, shift, chunk = md.get('sample'), md.get('shift'), md.get('chunk')
            if (sample, chunk) not in self.owners:
                raise ValueError(f'{path}: orphan sample/chunk/shift')
            marker, lfns = self.owners[sample, chunk]
            if (marker, shift) not in self.expected:
                raise ValueError(f'{path}: orphan sample/chunk/shift')
            if store_path(md.get('source_file', '')) not in lfns:
                raise ValueError(f'{path}: source file not in owning partition')
            key = sample, chunk, shift
            if key in keys:
                raise ValueError(f'{path}: duplicate chunk/shift tree')
            keys.add(key)
            applied = bool(cfg.negrw and sample_kind(sample, datasets[sample]) == 'mc'
                           and _dataset_matches(sample, cfg.negrw.get('datasets')))
            if md.get('negrw_applied') != ('true' if applied else 'false'):
                raise ValueError(f'{path}: negrw applicability differs')
            variations = json.loads(md.get('weight_variations', 'null'))
            actual_vars = sorted(k[7:] for k in pf.schema_arrow.names if k.startswith('weight_') and k != 'weight_nominal')
            if variations != (actual_vars if shift == 'nominal' else []):
                raise ValueError(f'{path}: weight variation metadata differs from columns')
            if shift != 'nominal' and actual_vars:
                raise ValueError(f'{path}: crossed weight/object variations are unsupported')
            if shift == 'nominal' and pf.metadata.num_rows:
                # Every selected nominal chunk of a sample carries the same weight variations.
                if self.weight_variations.setdefault(sample, actual_vars) != actual_vars:
                    raise ValueError(f'{path}: weight variations differ between chunks of {sample}')
            self.actual[marker, shift] += pf.metadata.num_rows
            md['path'], md['rows'] = path, str(pf.metadata.num_rows)
            self.paths.append((path, md, applied))
        bad = {k: (n, self.actual[k]) for k, n in self.expected.items() if self.actual[k] != n}
        if bad or set(self.actual) - set(self.expected):
            raise ValueError(f'Slim row coverage mismatch (marker, shift): (expected, actual) {bad}')

    def tables(self, routeb, arm, nominal_only=False):
        """Validated (arm-selected) tables. routeb=None only for workflows without
        signal samples (dedicated alternative workflows); signal rows are refused there."""
        for path, md, applied in self.paths:
            if nominal_only and md['shift'] != 'nominal':
                continue
            table = pq.read_table(path)
            required = FEATURES + ['event', 'run', 'luminosityBlock', 'fold', 'label', 'sample', 'process', 'weight_nominal']
            if set(required) - set(table.column_names):
                raise ValueError(f'{path}: incomplete slim columns')
            cols = {k: table[k].to_numpy() for k in FEATURES + ['event', 'fold']}
            if not np.all(np.isfinite(matrix(cols))) or not np.array_equal(event_folds(cols['event'], self.folds), cols['fold']):
                raise ValueError(f'{path}: invalid features/fold identity')
            sample = md['sample']
            if table.num_rows != int(md['rows']):
                raise ValueError(f'{path}: row count changed after inventory')
            if set(table['sample'].to_pylist()) != {sample} or set(table['process'].to_pylist()) != {self.datasets[sample]['process']}:
                raise ValueError(f'{path}: sample/process differs')
            want = labels(self.datasets[sample]['process'].strip(), self.cfg.mva['labels']['process_groups'], 1)
            for k, v in want.items():
                if k not in table.column_names or not np.all(table[k].to_numpy() == v[0]):
                    raise ValueError(f'{path}: training label {k} differs from the class order')
            weight_names = [k for k in table.column_names if k.startswith('weight_')]
            if any(not np.all(np.isfinite(table[k].to_numpy())) for k in weight_names):
                raise ValueError(f'{path}: nonfinite weights')
            if applied:
                for k in ['signed_weight_nominal', 'negrw_score', 'negrw_std']:
                    if k not in table.column_names or not np.all(np.isfinite(table[k].to_numpy())):
                        raise ValueError(f'{path}: missing/nonfinite negrw input {k}')
                g, std = table['negrw_score'].to_numpy(), table['negrw_std'].to_numpy()
                if np.any(np.abs(g) > 1) or np.any(std < 0):
                    raise ValueError('Invalid stored negrw score/spread')
                nuisance = self.cfg.combine.get('negrw_shape_name', 'CMS_negrw_vjets')
                for k in weight_names:
                    if k in ('weight_' + nuisance + 'Up', 'weight_' + nuisance + 'Down'):
                        varied = np.clip(g + (std if k.endswith('Up') else -std), -1, 1)
                        expected = np.abs(table['signed_weight_nominal'].to_numpy()) * varied
                    else:
                        raw = 'signed_' + k
                        if raw not in table.column_names:
                            raise ValueError(f'{path}: missing signed original {raw}')
                        expected = np.abs(table[raw].to_numpy()) * g
                    if not np.allclose(table[k].to_numpy(), expected, rtol=1e-12, atol=1e-12):
                        raise ValueError(f'{path}: negrw already-applied weight contract differs')
            if routeb is None:
                signal = self.cfg.mva['labels']['process_groups'].get(self.cfg.combine['signal'], [])
                if self.datasets[sample]['process'].strip() in signal:
                    raise ValueError(f'{path}: signal rows need an explicit A/B stitching block')
                yield table, md, applied
                continue
            if routeb.scheme_of(sample):
                for k in ('gen_routeb_cjet_multiplicity', 'routeb_keep'):
                    if k not in table.column_names:
                        raise ValueError(f'{path}: missing A/B columns')
                    cols[k] = table[k].to_numpy()
            mask = arm_mask(sample, cols, routeb, arm)
            yield table.filter(pa.array(mask)), md, applied
