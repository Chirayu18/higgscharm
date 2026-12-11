"""legacy mode (restored 2026-12-11): cut-based histograms / per-event parquet of every
histogram_config variable, any number of categories, inclusive A/B arm in the job."""
import argparse
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import yaml
from coffea.analysis_tools import Weights

from analysis.processing_modes import add_arguments, forwarded, validate
from analysis.processors.base import BaseProcessor
from analysis.stitching.hplusc_routeb import RouteBConfig, chunk_sums
from analysis.utils.output_dir_maker import output_workflow_name
from analysis.workflows.config import WorkflowConfigBuilder

CR = 'hww_legacy_slim_ab_cr'
AB = 'hww_legacy_slim_ab'
YEAR = '2022preEE'
WH = 'WplusH_WtoLNu_Hto2Wto2L2Nu'


def config(workflow):
    return WorkflowConfigBuilder(workflow).build_workflow_config()


class Events:
    """Minimal NanoEvents stand-in: metadata, partition key, field access, masking."""

    def __init__(self, arrays, dataset, key='file.root/Events/0-4'):
        self.a = {k: np.asarray(v) for k, v in arrays.items()}
        self.metadata = {'dataset': dataset, 'filename': 'file.root'}
        self.behavior = {'__events_factory__': SimpleNamespace(_partition_key=key)}
        self.dataset, self.key = dataset, key

    def __len__(self):
        return len(next(iter(self.a.values())))

    def __getattr__(self, k):
        if k == 'a':
            raise AttributeError(k)
        if k in self.a:
            return ak.Array(self.a[k])
        raise AttributeError(k)

    def __setitem__(self, k, v):
        self.a[k] = np.asarray(v)

    def __getitem__(self, m):
        return Events({k: v[np.asarray(m)] for k, v in self.a.items()}, self.dataset, self.key)


def weights(n, w):
    c = Weights(n, storeIndividual=True)
    c.add('genweight', np.asarray(w, dtype=float))
    c.add('pileup', np.full(n, 0.9), weightUp=np.full(n, 1.0), weightDown=np.full(n, 0.8))
    return c


def bare_processor(workflow, mode='legacy', arm=None, output_format='parquet', location=None):
    """A BaseProcessor without __init__ side effects (no negrw/model loading)."""
    cfg = config(workflow)
    p = BaseProcessor.__new__(BaseProcessor)
    p.mode, p.arm, p.year, p.folds, p.workflow = mode, arm, YEAR, 5, workflow
    p.output_format, p.output_location, p.nominal_only = output_format, location, False
    p.workflow_config, p.histogram_config = cfg, cfg.histogram_config
    from analysis.histograms import HistBuilder
    p.histograms = HistBuilder(cfg).build_histogram()
    p._legacy_name = output_workflow_name(workflow, 'legacy', arm)
    p._routeb = RouteBConfig.from_workflow(workflow)
    p._routeb_provenance, p._routeb_scheme_cache, p._models = None, {}, None
    p._feature_hash = p._selection_hash = 'h'
    p._alternatives, p._negrw_sha256 = set(), 'disabled'
    p.is_mc = True
    return p


def variables_for(cfg, n):
    rng = np.random.default_rng(1)
    out = {v: ak.Array(rng.uniform(0, 100, n)) for v in cfg.histogram_config.axes}
    for v, axis in cfg.histogram_config.axes.items():
        if axis.type in ('IntCategory',):
            out[v] = ak.Array(np.full(n, 4))
        elif axis.type in ('Integer',):
            out[v] = ak.Array(np.ones(n, dtype=int))
        elif axis.type == 'Boolean':
            out[v] = ak.Array(np.ones(n, dtype=bool))
    return out


class ArgumentPlumbing(unittest.TestCase):
    def test_cli_accepts_and_forwards_legacy(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        args = parser.parse_args(['--mode', 'legacy', '--arm', 'B', '--nominal_only'])
        self.assertEqual(forwarded(args), ['--mode', 'legacy', '--folds', '5', '--arm', 'B', '--nominal_only'])
        # train/run forwarding is unchanged
        args = parser.parse_args(['--mode', 'run', '--arm', 'A'])
        self.assertEqual(forwarded(args), ['--mode', 'run', '--folds', '5', '--arm', 'A'])

    def test_output_names(self):
        self.assertEqual(output_workflow_name(CR, 'legacy', 'A'), CR + '__legacy_A')
        self.assertEqual(output_workflow_name('hww', 'legacy'), 'hww__legacy')
        self.assertEqual(output_workflow_name(AB, 'train', 'A'), AB + '__train')
        self.assertEqual(output_workflow_name(AB, 'run', 'B'), AB + '__run_B')
        with self.assertRaises(ValueError):
            output_workflow_name(AB, 'legacy_slim')

    def test_condor_wrapper_forwards_legacy_options(self):
        script = (Path(__file__).resolve().parents[1] / 'condor' / 'submit.sh').read_text()
        helper = re.search(r"<<'PYMODE'\n(.*?)\nPYMODE", script, re.S).group(1)
        with tempfile.TemporaryDirectory() as d:
            argsfile, out = Path(d) / 'arguments.json', Path(d) / 'mode.bin'
            argsfile.write_text(json.dumps({'mode': 'legacy', 'folds': 5, 'arm': 'A', 'nominal_only': True,
                                            'output_location': 'root://x//eos/o/outputs/'}))
            subprocess.run(['python3', '-c', helper, str(argsfile), str(out)], check=True)
            items = out.read_bytes().split(b'\0')[:-1]
            self.assertEqual([x.decode() for x in items],
                             ['--mode', 'legacy', '--folds', '5', '--arm', 'A', '--nominal_only',
                              '--output_location', 'root://x//eos/o/outputs/'])
            argsfile.write_text(json.dumps({'folds': 5}))
            self.assertNotEqual(subprocess.run(['python3', '-c', helper, str(argsfile), str(out)]).returncode, 0)

    def test_legacy_refuses_models_and_bad_formats(self):
        cfg = config(CR)
        with self.assertRaisesRegex(ValueError, 'does not score a model'):
            validate(cfg, 'legacy', 5, manifest='m.yaml', arm='A', workflow=CR)
        with self.assertRaisesRegex(ValueError, 'coffea or parquet'):
            validate(cfg, 'legacy', 5, arm='A', workflow=CR, output_format='root')
        with self.assertRaisesRegex(ValueError, 'only to legacy'):
            validate(config(AB), 'train', 5, workflow=AB, nominal_only=True)


class Categories(unittest.TestCase):
    def test_multi_category_only_in_legacy(self):
        cfg = config(CR)
        self.assertEqual(list(cfg.event_selection['categories']), ['base', 'top_CR', 'highmass_CR'])
        self.assertIsNone(validate(cfg, 'legacy', 5, year=YEAR, arm='A', workflow=CR, output_format='parquet'))
        for mode in ('train', 'run'):
            with self.assertRaisesRegex(ValueError, 'one exclusive preselection category'):
                validate(cfg, mode, 5, year=YEAR, arm='A' if mode == 'run' else None, workflow=CR)

    def test_arm_required_for_inclusive_workflow(self):
        cfg = config(CR)
        with self.assertRaisesRegex(ValueError, 'needs --arm A or --arm B'):
            validate(cfg, 'legacy', 5, year=YEAR, workflow=CR, output_format='coffea')
        other = config('hww_routeb_3fs4fs')
        with self.assertRaisesRegex(ValueError, 'only to inclusive'):
            validate(other, 'legacy', 5, year=YEAR, arm='A', workflow='hww_routeb_3fs4fs')
        self.assertIsNone(validate(other, 'legacy', 5, year=YEAR, workflow='hww_routeb_3fs4fs'))

    def test_cr_workflow_matches_ab_except_categories_and_hdamp(self):
        root = Path(__file__).resolve().parents[1] / 'analysis' / 'workflows'
        ab = yaml.safe_load((root / f'{AB}.yaml').read_text())
        cr = yaml.safe_load((root / f'{CR}.yaml').read_text())
        base = ab['event_selection']['categories']['base']
        self.assertEqual(cr['event_selection']['categories'],
                         {'base': base, 'top_CR': base + ['transverse_mass_top_CR'],
                          'highmass_CR': base + ['dilepton_mass_top_CR']})
        self.assertEqual(cr['datasets']['mc'], [d for d in ab['datasets']['mc'] if d != 'tt_hdamp'])
        for block in (cr, ab):
            block['event_selection'].pop('categories')
            block['datasets']['mc'] = [d for d in block['datasets']['mc'] if d != 'tt_hdamp']
        self.assertEqual(cr, ab)
        # the CR cuts are the hww_2dcat_nocjet definitions
        old = yaml.safe_load((root / 'hww_2dcat_nocjet.yaml').read_text())['event_selection']['selections']
        for cut in ('transverse_mass_top_CR', 'dilepton_mass_top_CR'):
            self.assertEqual(cr['event_selection']['selections'][cut], old[cut])


class LegacySinks(unittest.TestCase):
    def test_parquet_has_every_variable_and_weight_per_category(self):
        with tempfile.TemporaryDirectory() as d:
            p = bare_processor(CR, arm='A', location=d + '/')
            n, w = 4, np.array([1., -2., 3., 4.])
            ev = Events({'event': np.arange(n), 'run': np.full(n, 1), 'luminosityBlock': np.full(n, 7),
                         'genWeight': w}, WH + '_3')
            out = {}
            for category in p.workflow_config.event_selection['categories']:
                variables = variables_for(p.workflow_config, n)
                variables['event'] = ev.event
                p._legacy_sink(out, ev, ev, weights(n, w), variables, category, None)
            for category in ('base', 'top_CR', 'highmass_CR'):
                f = Path(d) / (CR + '__legacy_A') / YEAR / (WH + '_3') / category / 'file.root_Events_0-4.parquet'
                table = pq.read_table(f)
                cols = set(table.column_names)
                missing = set(p.histogram_config.axes) - cols
                self.assertFalse(missing, f'{category}: missing {sorted(missing)}')
                self.assertTrue({'event', 'run', 'luminosityBlock', 'weight_nominal', 'weight_genweight',
                                 'weight_pileup', 'weight_pileupUp', 'weight_pileupDown'} <= cols)
                np.testing.assert_allclose(table['weight_nominal'].to_numpy(), w * 0.9)
                np.testing.assert_allclose(table['weight_pileupUp'].to_numpy(), w * 1.0)
                self.assertEqual(table.schema.metadata[b'sumw'], str(w.sum()).encode())
            self.assertEqual(out['samples'][WH]['selected_events_by_category'],
                             {'base': 4, 'top_CR': 4, 'highmass_CR': 4})

    def test_object_shift_parquet_goes_to_shift_subdir(self):
        with tempfile.TemporaryDirectory() as d:
            p = bare_processor(CR, arm='A', location=d + '/')
            n, w = 2, np.array([1., 1.])
            ev = Events({'event': np.arange(n), 'run': np.ones(n), 'luminosityBlock': np.ones(n), 'genWeight': w}, WH)
            variables = variables_for(p.workflow_config, n)
            p._legacy_sink({}, ev, ev, weights(n, w), variables, 'top_CR', 'JES_TotalUp')
            f = Path(d) / (CR + '__legacy_A') / YEAR / WH / 'top_CR' / 'JES_TotalUp' / 'file.root_Events_0-4.parquet'
            cols = set(pq.read_table(f).column_names)
            self.assertIn('weight_nominal', cols)
            self.assertNotIn('weight_pileupUp', cols)

    def test_coffea_fills_every_category(self):
        p = bare_processor(CR, arm='A', output_format='coffea')
        n, w = 3, np.array([1., 2., 3.])
        ev = Events({'event': np.arange(n), 'run': np.ones(n), 'luminosityBlock': np.ones(n), 'genWeight': w}, WH)
        out = {}
        for category in ('base', 'top_CR', 'highmass_CR'):
            p._legacy_sink(out, ev, ev, weights(n, w), variables_for(p.workflow_config, n), category, None)
        self.assertEqual(set(out['histograms']), set(p.histograms))
        h = next(iter(out['histograms'].values()))
        for category in ('base', 'top_CR', 'highmass_CR'):
            nominal = h[{'category': category, 'variation': 'nominal'}].sum(flow=True)
            self.assertAlmostEqual(float(getattr(nominal, 'value', nominal)), 0.9 * w.sum())
        self.assertIn('pileupUp', list(h.axes['variation']))


class ChunkSumw(unittest.TestCase):
    def _process(self, p, ev, scheme=None, n_cjets=None):
        seen = []
        extra = []
        if scheme is not None:
            sums, keep = chunk_sums(ev.a['genWeight'], n_cjets, scheme)
            extra.append(patch('analysis.stitching.hplusc_routeb.event_sums', return_value=(sums, keep, n_cjets)))
            p._routeb_scheme = lambda dataset: (scheme, ev.dataset)
        else:
            p._routeb_scheme = lambda dataset: (None, ev.dataset)
        with patch('analysis.processors.base.object_corrector_manager',
                   side_effect=lambda **kw: (kw['events'], [({}, None), ({}, 'JES_TotalUp')])), \
                patch('analysis.processors.base.update', side_effect=lambda e, c: e):
            for x in extra:
                x.start()
            try:
                # zero-selection chunk: process_shift selects nothing and writes nothing
                p.process_shift = lambda e, sh: seen.append((sh, np.asarray(e.event))) or {}
                out = p.process(ev)
            finally:
                for x in extra:
                    x.stop()
        return out, seen

    def test_zero_selection_chunk_still_writes_full_sumw(self):
        with tempfile.TemporaryDirectory() as d:
            p = bare_processor(CR, arm='A', location=d + '/')
            w = np.array([2., -1., 5.])
            ev = Events({'event': np.arange(3), 'genWeight': w}, WH + '_1')
            out, seen = self._process(p, ev)
            rec = Path(d) / (CR + '__legacy_A') / YEAR / (WH + '_1') / 'sumw_records' / 'file.root_Events_0-4.parquet'
            self.assertEqual(pq.read_table(rec)['sumw'].to_pylist(), [w.sum()])
            self.assertEqual(out['samples'][WH]['sumw'], w.sum())
            self.assertEqual([s for s, _ in seen], [None, 'JES_TotalUp'])
            self.assertEqual(out['provenance']['mode'], {'legacy'})
            self.assertEqual(out['provenance']['signal_arm'], {'A'})

    def test_nominal_only_skips_object_shifts(self):
        with tempfile.TemporaryDirectory() as d:
            p = bare_processor(CR, arm='A', location=d + '/')
            p.nominal_only = True
            ev = Events({'event': np.arange(2), 'genWeight': np.ones(2)}, WH)
            _, seen = self._process(p, ev)
            self.assertEqual([s for s, _ in seen], [None])

    def test_routeb_arm_applied_in_job_with_pre_veto_sumw_and_stitch_record(self):
        n_cjets = np.array([0, 1, 2, 0])
        w = np.array([1., 2., 3., 4.])
        for arm, scheme, kept in (('A', '4FS', [0, 1, 2, 3]), ('A', '3FS', []),
                                  ('B', '4FS', [0, 3]), ('B', '3FS', [1, 2])):
            sample = 'HplusCharm_4FS_HToWWTo2L2Nu' if scheme == '4FS' else 'HplusCharm_3FS_HToWW'
            with tempfile.TemporaryDirectory() as d:
                p = bare_processor(CR, arm=arm, location=d + '/')
                ev = Events({'event': np.arange(4), 'genWeight': w}, sample + '_2')
                out, seen = self._process(p, ev, scheme, n_cjets)
                np.testing.assert_array_equal(seen[0][1], kept)
                base = Path(d) / (CR + f'__legacy_{arm}') / YEAR / (sample + '_2')
                self.assertEqual(pq.read_table(base / 'sumw_records' / 'file.root_Events_0-4.parquet')['sumw']
                                 .to_pylist(), [w.sum()])
                rec = pq.read_table(base / 'stitch_records' / 'file.root_Events_0-4.parquet')
                self.assertEqual(rec['full_sumw'].to_pylist(), [w.sum()])
                self.assertEqual(rec['kept_sumw'].to_pylist(),
                                 [w[n_cjets == 0].sum() if scheme == '4FS' else w[n_cjets >= 1].sum()])

    def test_train_and_run_write_no_legacy_records(self):
        with tempfile.TemporaryDirectory() as d:
            p = bare_processor(AB, mode='run', arm='A', location=d + '/')
            ev = Events({'event': np.arange(2), 'genWeight': np.ones(2)}, WH)
            self._process(p, ev)
            self.assertEqual(list(Path(d).rglob('*')), [])


class RouteBNormalisation(unittest.TestCase):
    def test_legacy_postprocess_scale_matches_cards(self):
        from analysis.postprocess.utils import legacy_routeb_weights
        from analysis.stitching import routeb_io
        cfg = RouteBConfig.from_workflow(CR)
        rng = np.random.default_rng(3)
        lumi, X = 8000., 0.0016626
        dsconf = {d: {'xsec': X} for d in cfg.datasets}
        with tempfile.TemporaryDirectory() as d:
            era = Path(d) / 'wf' / YEAR
            samples = {}
            for i, (ds, scheme) in enumerate(cfg.datasets.items()):
                w = rng.normal(1, 0.5, 200)
                n = rng.integers(0, 3, 200)
                sums, _ = chunk_sums(w, n, scheme)
                key = f'f{i}.root/Events/0-200'
                payload = routeb_io.record_payload(sums, ds, YEAR, key)
                routeb_io.write_record(payload, 'wf', YEAR, d + '/')  # -> <era>/<ds>/stitch_records
                from analysis.utils.parquet_writer import dump_pa_table
                dump_pa_table({'sumw': [float(w.sum())]}, key.replace('/', '_') + '.parquet', str(era) + '/',
                              [ds, 'sumw_records'])
                samples[ds] = {'sumw': float(w.sum()), 'chunks': {key},
                               'routeb_stitch': {key: json.dumps(payload, sort_keys=True)}}
            glob = lambda pattern: [str(x) for x in sorted(Path('/').glob(pattern.lstrip('/')))]
            got_b = legacy_routeb_weights(cfg, 'B', YEAR, era, lumi, dsconf, glob=glob)
            want, _ = routeb_io.sink_scale_factors(cfg, samples, lumi, {s: X for s in samples})
            for ds in cfg.datasets:
                self.assertAlmostEqual(got_b[ds], want[ds]['scale'], delta=1e-12 * abs(want[ds]['scale']))
            got_a = legacy_routeb_weights(cfg, 'A', YEAR, era, lumi, dsconf, glob=glob)
            F4 = sum(samples[s]['sumw'] for s, sch in cfg.datasets.items() if sch == '4FS')
            for ds, scheme in cfg.datasets.items():
                self.assertAlmostEqual(got_a[ds], lumi * X / F4 if scheme == '4FS' else 0.0)


if __name__ == '__main__':
    unittest.main()
