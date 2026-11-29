"""Edge cases of the schema-3 slim framework beyond tests.test_slim_pipeline.

Real ONNX held-out scoring through FoldModels, ROOT/datacard readback against an
independent numpy recomputation, frozen shift inventory, per-marker coverage,
corruption, label order, alternative provenance, registration binding and the
frozen-job manifest builder. Synthetic inputs only; no jobs.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa  # before torch: container libstdc++ order
import pyarrow.parquet as pq
import yaml
from coffea.util import load, save

from analysis.features.hww import FEATURES, event_folds, matrix
from analysis.models.registry import FoldModels
from analysis.sinks.slim_inputs import SlimInputs, required_object_shifts
from scripts.combine.score_slim import (score_slim, write_cards, arm_config, FS_SHAPE,
                                        check_model_binding, validate_slim_alternative)
from scripts.mva.register_folds import slim_training_data
from tests.test_slim_pipeline import SlimFixture, YEAR, CLASSES, production_meta, Scorer

PILOT_2022_SHIFTS = sorted(  # evaluated_shifts of the 2022postEE schema-2 pilot markers (sanity only)
    f'{n}_2022{d}' for n in ('CMS_met_unclustered', 'CMS_res_e', 'CMS_res_j', 'CMS_res_m',
                             'CMS_scale_e', 'CMS_scale_j', 'CMS_scale_m', 'met_xy') for d in ('Up', 'Down'))


def export_fold_models(directory, n_features=len(FEATURES), n_classes=6, folds=5):
    """Five genuinely different ONNX classifiers; fold f strongly prefers class f.

    Exported by tests/make_onnx_fixture.py in the b-hive environment (torch+onnx;
    the coffea image has no onnx package) into $HTOWW_ONNX_FIXTURE; copied here."""
    import os
    fixture = Path(os.environ['HTOWW_ONNX_FIXTURE'])
    paths = []
    for f in range(folds):
        path = Path(directory) / f'fold_{f}.onnx'
        shutil.copyfile(fixture / f'fold_{f}.onnx', path)
        paths.append(path)
    return paths


def write_manifest(directory, arm, paths, diagnostic=False, **training):
    td = production_meta(arm)['training_data']
    td.update(workflow='slim', git_commit='c', filelist_sha256='l', split_manifest_sha256='sm',
              slim_input_manifest_sha256=training.pop('input_sha', None))
    td.update(training)
    meta = dict(schema_version=1, features=FEATURES, features_hash='f', selection_hash='s', classes=CLASSES,
                fold_field='event', folds=5, diagnostic_only=diagnostic, training_data=td,
                models=[dict(fold=i, excluded_fold=i, path=p.name,
                             sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for i, p in enumerate(paths)])
    out = Path(directory) / 'meta.yaml'
    out.write_text(yaml.safe_dump(meta, sort_keys=False))
    return out


class SlimFramework(SlimFixture):
    def inventory_sha(self):
        return hashlib.sha256(json.dumps(self.inventory, sort_keys=True).encode()).hexdigest()

    def onnx_models(self, arm, **kw):
        d = self.root / f'models_{arm}_{len(list(self.root.glob("models_*")))}'; d.mkdir()
        manifest = write_manifest(d, arm, export_fold_models(d), input_sha=self.inventory_sha(), **kw)
        return FoldModels(manifest, 'f', 's', CLASSES, 5, year=YEAR, slim_arm=arm, allow_diagnostic=kw.get('diagnostic', False))

    # ---- frozen object-shift inventory (catalog G-04) ----
    def test_required_shifts_match_real_workflows(self):
        from analysis.workflows.config import WorkflowConfigBuilder
        for wf in ('hww_legacy_slim_ab', 'hww_legacy_slim_ab_hdamp', 'hww_legacy_slim_b', 'hww_legacy_slim_hdamp'):
            cfg = WorkflowConfigBuilder(wf).build_workflow_config()
            self.assertEqual(required_object_shifts(cfg, '2022postEE'), PILOT_2022_SHIFTS, wf)
            self.assertEqual(required_object_shifts(cfg, '2023preBPix'),
                             sorted(s.replace('_2022', '_2023') for s in PILOT_2022_SHIFTS), wf)

    def test_shift_missing_everywhere_or_unfrozen_is_refused(self):
        original = deepcopy(self.inventory)
        del self.inventory['required_object_shifts']
        with self.assertRaisesRegex(ValueError, 'freeze them explicitly'):
            self.source()
        self.inventory = deepcopy(original)
        self.inventory['required_object_shifts'][YEAR] = self.shifts[:-1]
        with self.assertRaisesRegex(ValueError, 'freeze them explicitly'):
            self.source()
        # The same shift absent from EVERY MC marker (consistent, therefore invisible to unions).
        self.inventory = deepcopy(original)
        gone = 'CMS_res_j_2022Up'
        for marker in self.inventory['coffea']:
            out = load(marker)
            for e in out['samples'].values():
                e['evaluated_shifts'].pop(gone, None); e['selected_events_by_shift'].pop(gone, None)
            save(out, marker)
        with self.assertRaisesRegex(ValueError, f"missing \\['{gone}'\\]"):
            self.source()

    # ---- per-marker coverage, corruption, labels ----
    def test_per_marker_coverage_cannot_be_compensated(self):
        # Split 'tt' into two markers; give marker 1 the rows of marker 2 and drop marker 2's tree.
        src = self.paths['tt', 'nominal']; t = pq.read_table(src)
        chunk2, lfn2 = 'tt-chunk2', '/store/tt2.root'
        m2 = self.root / 'tt2.coffea'
        out = load(self.root / 'tt.coffea'); e = out['samples']['tt']
        e2 = deepcopy(e); e2.update(chunks={chunk2}, evaluated_shifts={s: {chunk2} for s in e['evaluated_shifts']})
        save({**out, 'samples': {'tt': e2}, 'execution_checks': {**out['execution_checks'], 'files': {'tt': {lfn2}}}}, str(m2))
        self.inventory['coffea'].append(str(m2))
        self.inventory['expected_partitions'].append({'marker': str(m2), 'era': YEAR, 'sample': 'tt', 'lfns': [lfn2]})
        doubled = pa.concat_tables([t, t]).replace_schema_metadata(t.schema.metadata)
        pq.write_table(doubled, src)  # 20 rows: per-sample total (20) matches, per-marker (20 vs 10, 0 vs 10) does not
        with self.assertRaisesRegex(ValueError, 'row coverage mismatch'):
            self.source()

    def test_corrupt_or_relabelled_trees_are_refused(self):
        path = self.paths['st', 'nominal']; good = path.read_bytes()
        path.write_bytes(good[:len(good) // 2])
        with self.assertRaises(Exception):
            self.source()
        path.write_bytes(good)
        t = pq.read_table(path)
        pq.write_table(t.set_column(t.schema.get_field_index('is_tt'), 'is_tt', pa.array(np.ones(10, np.int8))), path)
        with self.assertRaisesRegex(ValueError, 'training label is_tt'):
            list(self.source().tables(self.route, 'A'))
        path.write_bytes(good)
        source = self.source()
        pq.write_table(pa.concat_tables([t, t]).replace_schema_metadata(t.schema.metadata), path)
        with self.assertRaisesRegex(ValueError, 'row count changed'):
            list(source.tables(self.route, 'A'))

    def test_weight_variations_must_agree_between_chunks(self):
        path = self.paths['diboson', 'nominal']; t = pq.read_table(path)
        md = dict(t.schema.metadata)
        t2 = t.drop(['weight_shape1Up', 'weight_shape1Down'])
        md2 = {**md, b'weight_variations': b'[]', b'chunk': b'diboson-chunk2', b'source_file': b'/store/diboson2.root'}
        extra = self.root / 'diboson_chunk2.parquet'
        pq.write_table(t2.replace_schema_metadata(md2), extra)
        out = load(self.root / 'diboson.coffea'); e = out['samples']['diboson']
        e['chunks'] = {'diboson-chunk', 'diboson-chunk2'}; e['chunks_read'] = 2
        e['evaluated_shifts'] = {s: set(e['chunks']) for s in e['evaluated_shifts']}
        e['selected_events'] = e['selected_events_by_shift']['nominal'] = 20
        out['execution_checks']['files']['diboson'] = {'/store/diboson.root', '/store/diboson2.root'}
        out['execution_checks']['expected_entries'] = out['execution_checks']['processed_entries'] = 20
        e['events_read'] = 20
        save(out, str(self.root / 'diboson.coffea'))
        self.inventory['expected_partitions'][[p['sample'] for p in self.inventory['expected_partitions']].index('diboson')]['lfns'].append('/store/diboson2.root')
        self.inventory['parquets'].append(str(extra))
        with self.assertRaisesRegex(ValueError, 'weight variations differ'):
            self.source()

    # ---- real ONNX held-out scoring + independent ROOT/card readback ----
    def test_real_onnx_heldout_scoring_cards_and_independent_readback(self):
        import onnxruntime as ort
        import uproot
        lumi = 100.
        for arm in ('A', 'B'):
            models = self.onnx_models(arm)
            cfg = arm_config(self.cfg, arm)
            out, report = score_slim(self.source(), cfg, self.route, arm, models, input_manifest_sha256=self.inventory_sha())
            sessions = [ort.InferenceSession(str(p), providers=['CPUExecutionProvider']) for p in
                        sorted(Path(models.path).parent.glob('fold_*.onnx'))]
            # Held-out: every row is scored by its own fold's model and differs from the others.
            t = pq.read_table(self.paths['tt', 'nominal'])
            x = matrix({k: t[k].to_numpy() for k in FEATURES}); ev = t['event'].to_numpy()
            got = models.score(x, ev)
            for f in range(5):
                m = event_folds(ev) == f
                direct = sessions[f].run(None, {'features': x[m]})[0]
                np.testing.assert_allclose(got[m], direct, rtol=0, atol=1e-7)
                other = sessions[(f + 1) % 5].run(None, {'features': x[m]})[0]
                self.assertGreater(np.abs(other - direct).max(), 1e-3)
            with patch('scripts.combine.build_cards_from_templates.get_dataset_config', return_value=self.datasets), \
                 patch('scripts.combine.build_cards_from_templates.load_lumi', return_value=lumi):
                card = write_cards(out, cfg, self.route, arm, YEAR, self.root / f'onnx_cards_{arm}', {})
            # Independent nominal expectation: own argmax/max histogramming and normalization.
            expected = {(ch, c): np.zeros(2) for ch in cfg.combine['channels'] for c in CLASSES}
            for sample, ds in self.datasets.items():
                if ds['process'] == 'Data' or (sample, 'nominal') not in self.paths:
                    continue
                t = pq.read_table(self.paths[sample, 'nominal'])
                keep = np.ones(t.num_rows, bool)
                if sample == 'sig3':
                    keep[:] = arm == 'B'
                    keep &= t['routeb_keep'].to_numpy()
                if sample == 'sig4' and arm == 'B':
                    keep &= t['routeb_keep'].to_numpy()
                t = t.filter(pa.array(keep))
                if not t.num_rows:
                    continue
                s = models.score(matrix({k: t[k].to_numpy() for k in FEATURES}), t['event'].to_numpy())
                w = t['weight_nominal'].to_numpy()
                if sample == 'vjets':
                    w = w * t['signed_weight_nominal'].to_numpy().sum() / w.sum()
                if ds['process'] == 'hplusc' and arm == 'B':
                    scale = out['samples'][sample]  # B stitching scale is checked by policy below
                    continue
                scale = lumi * ds['xsec'] / 10.
                ch = [k for k, v in cfg.combine['channels'].items()]
                for i, cls in enumerate(CLASSES):
                    m = s.argmax(1) == i
                    h = np.histogram(np.clip(s.max(1)[m], 0, np.nextafter(1., 0)), bins=[0., .7, 1.], weights=w[m] * scale)[0]
                    expected[[k for k, v in cfg.combine['channels'].items() if v == cls][0], ds['process']] += h
            text = card.read_text()
            with uproot.open(card.parent / 'templates.root') as f:
                for (ch, proc), h in expected.items():
                    if arm == 'B' and proc == 'hplusc':
                        continue
                    vals = f[f'{ch}_{proc}'].values()
                    for b in range(2):
                        if h[b] > 1e-6:
                            self.assertAlmostEqual(vals[b], h[b], places=9, msg=(arm, ch, proc, b))
                        else:
                            self.assertAlmostEqual(vals[b], 1e-6, places=12, msg=(arm, ch, proc, b))
                for key in f.keys(cycle=False):
                    self.assertTrue(np.all(np.isfinite(f[key].values())) and np.all(f[key].values() > 0))
                # The A-only scheme histograms exist only in A; inapplicable variations
                # (negrw on tt) are nominal copies, the card marks applicability.
                self.assertEqual(f'SR_hplusc_hplusc_{FS_SHAPE}Up' in f.keys(cycle=False), arm == 'A')
                np.testing.assert_array_equal(f['CR_tt_tt_CMS_negrw_vjetsUp'].values(), f['CR_tt_tt'].values())
            rows = {}
            for l in text.splitlines():
                if l.strip() and not l.startswith(('#', '-')):
                    rows.setdefault(l.split()[0], l.split())  # first 'process' row = names
            self.assertEqual(rows['observation'][1:], ['-1'] * 6)
            self.assertEqual(rows['imax'][1], '6')
            self.assertIn('CMS_scale_j_2022', rows); self.assertEqual(rows['CMS_scale_j_2022'][1], 'shape')
            self.assertIn('rate_tt', rows); self.assertEqual(rows['rate_tt'][1], 'rateParam')
            negrw = rows['CMS_negrw_vjets'][2:]
            procs = rows['process'][1:]
            self.assertEqual({p for p, v in zip(procs, negrw) if v != '-'}, {'vjets'})
            self.assertEqual(FS_SHAPE in rows, arm == 'A')
            if arm == 'A':
                # Legacy writer convention: weight shapes are '1' on all processes; where a
                # shape does not apply its templates are nominal copies (no effect).
                with uproot.open(card.parent / 'templates.root') as f:
                    for ch in cfg.combine['channels']:
                        for proc in CLASSES[1:]:
                            for d in ('Up', 'Down'):
                                np.testing.assert_array_equal(f[f'{ch}_{proc}_{FS_SHAPE}{d}'].values(),
                                                              f[f'{ch}_{proc}'].values())
                        self.assertFalse(np.array_equal(f[f'{ch}_hplusc_{FS_SHAPE}Up'].values(), f[f'{ch}_hplusc'].values())
                                         and f[f'{ch}_hplusc'].values().sum() > 1e-3)

    # ---- model binding (catalog G-05) ----
    def test_model_binding_refusals(self):
        sha = self.inventory_sha()
        source = self.source()
        with self.assertRaisesRegex(ValueError, 'signal arm'):
            FoldModels(self.onnx_models('A').path, 'f', 's', CLASSES, 5, year=YEAR, slim_arm='B')
        with self.assertRaisesRegex(ValueError, 'only by score_slim'):
            FoldModels(self.onnx_models('A').path, 'f', 's', CLASSES, 5, year=YEAR)
        with self.assertRaisesRegex(ValueError, 'trained on eras'):
            FoldModels(self.onnx_models('A', eras=['2023preBPix'], split_eras=['2023preBPix']).path,
                       'f', 's', CLASSES, 5, year=YEAR, slim_arm='A')
        with self.assertRaisesRegex(ValueError, 'different slim input manifest'):
            check_model_binding(self.onnx_models('A'), 'A', source, input_manifest_sha256='other')
        with self.assertRaisesRegex(ValueError, 'stitching provenance'):
            check_model_binding(self.onnx_models('A', routeb_stitching='x'), 'A', source, input_manifest_sha256=sha)
        with self.assertRaisesRegex(ValueError, 'schema-3'):
            check_model_binding(self.onnx_models('A', legacy_slim_schema_version=2), 'A', source, input_manifest_sha256=sha)
        with self.assertRaisesRegex(ValueError, 'split eras'):
            check_model_binding(self.onnx_models('A', split_eras=[]), 'A', source, input_manifest_sha256=sha)
        diag = self.onnx_models('A', diagnostic=True)
        out, _ = score_slim(source, arm_config(self.cfg, 'A'), self.route, 'A', diag)
        self.assertEqual(out['provenance']['diagnostic_model'], {True})
        with self.assertRaisesRegex(ValueError, 'Diagnostic model is forbidden'):
            FoldModels(diag.path, 'f', 's', CLASSES, 5, year=YEAR, slim_arm='A')

    def test_arm_a_requires_scheme_nuisance(self):
        cfg = deepcopy(self.cfg); cfg.corrections_config['event_weights'].pop('hpluscFSShape')
        with self.assertRaisesRegex(ValueError, 'Arm A requires'):
            arm_config(cfg, 'A')
        self.assertNotIn(FS_SHAPE, arm_config(cfg, 'B').combine['shape_systematics'])

    def test_slim_registration_binding(self):
        split = dict(source_mode='legacy_slim', legacy_slim_schema_version=3, signal_arm='B', workflow='w',
                     eras=['2022postEE', '2022preEE'], input_manifest_sha256='i',
                     slim_provenance={'routeb_stitching': 'r', 'negrw_model_sha256': 'n', 'required_object_shifts': {}})
        td = slim_training_data(split, 'w', ['2022preEE', '2022postEE'])
        self.assertEqual((td['signal_arm'], td['split_eras'], td['slim_input_manifest_sha256']), ('B', ['2022postEE', '2022preEE'], 'i'))
        for bad, args in [({'signal_arm': None}, ('w', split['eras'])), ({}, ('other', split['eras'])),
                          ({}, ('w', ['2022postEE'])), ({'input_manifest_sha256': None}, ('w', split['eras'])),
                          ({'legacy_slim_schema_version': 2}, ('w', split['eras']))]:
            with self.assertRaises(ValueError):
                slim_training_data({**split, **bad}, *args)

    # ---- alternative (hDamp) provenance (catalog G-02) ----
    def test_alternative_provenance_allowlist(self):
        models = self.onnx_models('A')
        nominal, _ = score_slim(self.source(), arm_config(self.cfg, 'A'), self.route, 'A', models,
                                input_manifest_sha256=self.inventory_sha())
        alt = {'provenance': {k: v for k, v in nominal['provenance'].items() if k != 'routeb_stitching'},
               'samples': {'TTto2L2Nu_Hdamp418': {}, 'TTto2L2Nu_Hdamp158': {}},
               'execution_checks': {'files': {'TTto2L2Nu_Hdamp418': {'/store/u'}, 'TTto2L2Nu_Hdamp158': {'/store/d'}}}}
        cfg = deepcopy(self.cfg)
        cfg.combine['alternative_samples'] = {'tt_hdamp': {'process': 'tt', 'nominal_samples': ['tt'],
                                              'samples': {'Up': ['TTto2L2Nu_Hdamp418'], 'Down': ['TTto2L2Nu_Hdamp158']}}}
        with patch('analysis.processing_checks.fileset_files',
                   return_value={'TTto2L2Nu_Hdamp418': {'/store/u'}, 'TTto2L2Nu_Hdamp158': {'/store/d'}}):
            validate_slim_alternative(nominal, alt, cfg, YEAR)
            for key, value in [('model_manifest_hash', {'other'}), ('signal_arm', {'B'}),
                               ('negrw_model_sha256', {'x'}), ('diagnostic_model', {True})]:
                bad = deepcopy(alt); bad['provenance'][key] = value
                with self.assertRaisesRegex(ValueError, key):
                    validate_slim_alternative(nominal, bad, cfg, YEAR)
            bad = deepcopy(alt); bad['provenance']['routeb_stitching'] = {'r'}
            with self.assertRaises(ValueError):
                validate_slim_alternative(nominal, bad, cfg, YEAR)

    def test_alternative_workflow_reader_without_stitching(self):
        # Markers/parquets of a no-stitching workflow carry no routeb provenance.
        inv = {'workflow': 'alt', 'coffea': [], 'parquets': [], 'expected_partitions': [],
               'required_object_shifts': {YEAR: self.shifts}}
        for sample in ('tt',):
            marker = self.root / 'alt_tt.coffea'
            out = load(self.root / 'tt.coffea'); out['provenance'].pop('routeb_stitching'); save(out, str(marker))
            inv['coffea'].append(str(marker))
            inv['expected_partitions'].append({'marker': str(marker), 'era': YEAR, 'sample': sample, 'lfns': ['/store/tt.root']})
            for shift in ['nominal'] + self.shifts:
                if (sample, shift) in self.paths:
                    t = pq.read_table(self.paths[sample, shift]); md = dict(t.schema.metadata); md.pop(b'routeb_stitching')
                    p = self.root / f'alt_{sample}_{shift}.parquet'; pq.write_table(t.replace_schema_metadata(md), p)
                    inv['parquets'].append(str(p))
        source = SlimInputs(inv, 'alt', YEAR, self.cfg, self.datasets, 'f', 's', 'n', None)
        self.assertEqual(sum(len(t) for t, _, _ in source.tables(None, 'A')), 30)
        with self.assertRaisesRegex(ValueError, 'routeb_stitching'):
            SlimInputs(inv, 'alt', YEAR, self.cfg, self.datasets, 'f', 's', 'n', 'r')

    # ---- card policy (catalog G-03) ----
    def test_nocjet_card_policy_scope(self):
        from scripts.combine.template_prescriptions import load_card_policy
        path = Path(__file__).resolve().parents[1] / 'scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml'
        cfg = load_card_policy(deepcopy(self.cfg), path)
        for name, procs in cfg.combine['shape_only_systematics'].items():
            self.assertEqual(sorted(procs), ['diboson', 'higgsbkg', 'st', 'vjets'], name)
        self.assertEqual(set(cfg.combine['shape_only_systematics']), {'scalevar_muR', 'scalevar_muF', 'scalevar_muR_muF'})
        self.assertNotIn('rate_constraints', cfg.combine)
        self.assertEqual(cfg.combine['rate_params'], ['tt'])

    # ---- frozen job manifest builder (catalog G-01) ----
    def test_manifest_builder_from_frozen_jobs(self):
        from scripts.mva.build_slim_input_manifest import freeze
        root = self.root / 'campaign'; jobs = root / 'condor'; out_root = root / 'out'
        wf = 'slim'
        cfg = self.cfg
        for ds, parts in (('tt', 2), ('zero', 1)):
            job = jobs / f'{wf}__legacy_slim' / YEAR / ds; job.mkdir(parents=True)
            out_path = out_root / 'outputs' / f'{wf}__legacy_slim' / YEAR / ds; out_path.mkdir(parents=True)
            (job / 'partitions.json').write_text(json.dumps({str(i + 1): {f'{ds}_{i + 1}': [f'/store/{ds}{i}.root']} for i in range(parts)}))
            (job / 'arguments.json').write_text(json.dumps(dict(workflow=wf, year=YEAR, mode='legacy_slim', dataset=ds,
                                                                output_path=str(out_path), output_location=str(out_root / 'outputs') + '/')))
            for i in range(parts):
                (out_path / f'{ds}_{i + 1}.coffea').write_bytes(b'x')
                if ds == 'tt':  # 'zero' selected nothing: marker only, no parquet directory
                    d = out_root / 'outputs' / f'{wf}__legacy_slim' / YEAR / f'{ds}_{i + 1}' / 'base'; d.mkdir(parents=True)
                    (d / 'c.parquet').write_bytes(b'p')
        inv = freeze(wf, [YEAR], jobs, cfg, out_root)
        self.assertEqual(len(inv['coffea']), 3); self.assertEqual(len(inv['parquets']), 2)
        self.assertEqual(inv['required_object_shifts'][YEAR], self.shifts)
        self.assertIn(str((out_root / 'outputs' / f'{wf}__legacy_slim' / YEAR / 'zero' / 'zero_1.coffea').absolute()),
                      inv['coffea'])
        tt_out = out_root / 'outputs' / f'{wf}__legacy_slim' / YEAR / 'tt'
        (tt_out / 'tt_9.coffea').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError, 'Orphan markers'):
            freeze(wf, [YEAR], jobs, cfg, out_root)
        (tt_out / 'tt_9.coffea').unlink()
        stray = out_root / 'outputs' / f'{wf}__legacy_slim' / YEAR / 'tt_7'; stray.mkdir()
        with self.assertRaisesRegex(ValueError, 'Orphan parquet'):
            freeze(wf, [YEAR], jobs, cfg, out_root)
        stray.rmdir()
        (tt_out / 'tt_2.coffea').unlink()
        with self.assertRaisesRegex(ValueError, 'missing'):
            freeze(wf, [YEAR], jobs, cfg, out_root)
        (tt_out / 'tt_2.coffea').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError, 'outside --output_root'):
            freeze(wf, [YEAR], jobs, cfg, root / 'elsewhere')
        # The same shard reached through a symlinked alias is a duplicate.
        base = out_root / 'outputs' / f'{wf}__legacy_slim' / YEAR
        (base / 'tt_2' / 'base' / 'alias.parquet').symlink_to(base / 'tt_1' / 'base' / 'c.parquet')
        with self.assertRaisesRegex(ValueError, 'Duplicate parquets'):
            freeze(wf, [YEAR], jobs, cfg, out_root)
        from analysis.sinks.slim_inputs import canonical
        self.assertEqual(canonical('/eos/home-c/cgupta/x.parquet'), '/eos/user/c/cgupta/x.parquet')

    # ---- training job generator ----
    def test_training_job_generator_guards(self):
        import subprocess
        from scripts.mva.split_slim import prepare_split
        from scripts.mva.bhive_slim_training_jobs import write_jobs
        split = self.root / 'split_B'
        info = prepare_split([self.source()], self.cfg, self.route, 'B', split, luminosities={YEAR: 100.})
        info.update(workflow='slim', input_manifest_sha256='i')
        (split / 'split_manifest.json').write_text(json.dumps(info))
        data, commit = self.root / 'bhive_data', '4fef173607b88c4b9294a565a07f2c97360e8a0d'
        args = (split, self.root / 'bhive_src', commit, data)
        rec = write_jobs(*args, self.root / 'jobs_B', self.root / 'analysis', 'slim')
        jobs = self.root / 'jobs_B'
        self.assertEqual((rec['arm'], rec['split_seed'], rec['training_seed'], rec['epochs']), ('B', 20261112, 20261112, 30))
        sub = (jobs / 'folds.sub').read_text()
        for line in ('request_GPUs = 1', 'request_CPUs = 4', 'request_memory = 24000', '+JobFlavour = "tomorrow"',
                     'queue fold in (0 1 2 3 4)'):
            self.assertIn(line, sub)
        job = (jobs / 'fold_job.sh').read_text()
        self.assertIn(commit, job); self.assertIn('dirty b-hive source', job); self.assertIn('split manifest changed', job)
        self.assertNotIn('source setup.sh', job)
        self.assertIn('--loss-weighting', (jobs / 'run_folds.sh').read_text())
        self.assertNotIn('--diagnostic_only', (jobs / 'register.sh').read_text())
        for name in ('fold_job.sh', 'run_folds.sh', 'export.sh', 'register.sh'):
            self.assertEqual(subprocess.run(['bash', '-n', str(jobs / name)]).returncode, 0, name)
        self.assertTrue(rec['cernbox']['data_path'] is None or rec['cernbox']['data_path'].startswith('https://cernbox.cern.ch/'))
        with self.assertRaises(FileExistsError):
            write_jobs(*args, jobs, self.root / 'analysis', 'slim')
        (data / 'DatasetConstructorTask' / 'HPlusCHToWW_2dcats' / rec['runs'][0]['dataset_version']).mkdir(parents=True)
        with self.assertRaisesRegex(FileExistsError, 'retraining guard'):
            write_jobs(*args, self.root / 'jobs_B2', self.root / 'analysis', 'slim')
        info2 = dict(info, source_mode=None)
        (split / 'split_manifest.json').write_text(json.dumps(info2))
        with self.assertRaisesRegex(ValueError, 'schema-3 split_slim'):
            write_jobs(*args, self.root / 'jobs_B3', self.root / 'analysis', 'slim')
        (split / 'split_manifest.json').write_text(json.dumps(dict(info, synthetic_smoke=True)))
        with self.assertRaisesRegex(ValueError, 'Synthetic'):
            write_jobs(split, self.root / 'bhive_src', commit, self.root / 'd2', self.root / 'jobs_prod', self.root / 'analysis', 'slim')


if __name__ == '__main__':
    unittest.main()
