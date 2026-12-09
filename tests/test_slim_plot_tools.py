"""Synthetic software checks for the slim plotting/performance/comparison/closure/publication tools.

Uses the existing schema-3 fixture (tests/test_slim_pipeline.SlimFixture). These are
software tests on synthetic trees, not physics validation.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'plots'))
sys.path.insert(0, str(ROOT / 'scripts' / 'negrw'))
from tests.test_slim_pipeline import SlimFixture, Scorer, YEAR, CLASSES
from scripts.mva.split_slim import physics_scales, prepare_split
from scripts.combine.slim_templates import score_slim, write_cards, arm_config
from scripts.combine.build_cards_from_templates import make_process_hists, configure_era
from analysis.features.hww import FEATURES, matrix

import slim_datamc
from scripts.mva import model_performance
from scripts.combine import compare_arms
import slim_closure
from negrw_stats import shape_cov
from scripts import publish_artifacts

LUMI = 100.


class Plots(SlimFixture):

    def scales(self, arm):
        return physics_scales(self.source(), self.route, arm, LUMI)

    def test_scheme_shape_and_shift_only_sample_are_retained(self):
        source = self.source()
        cfg = configure_era(arm_config(self.cfg, 'A'), YEAR)
        variables = {FEATURES[0]: np.array([0., 1.5, 3.])}
        region = slim_datamc.Region('preselection', cfg)
        per_sample, *_ = slim_datamc.fill(source, cfg, self.route, 'A', self.scales('A'),
                                         variables, region, syst_band=True)
        hs, *_ = slim_datamc.assemble(per_sample, source, cfg, 'A', variables, True, {})
        sig = hs[FEATURES[0]]['hplusc']
        np.testing.assert_allclose(sig['xsec_hplusc_3FS_4FSUp'][0], 1.2 * sig['nominal'][0])
        np.testing.assert_allclose(sig['xsec_hplusc_3FS_4FSDown'][0], .8 * sig['nominal'][0])
        # The fixture's `enter` sample has no nominal rows but real JES-Up rows.
        var = 'CMS_scale_j_2022Up'
        want = sum(r[FEATURES[0]][var][0].sum() for smp, r in per_sample.items()
                   if self.datasets[smp]['process'] == 'st' and var in r[FEATURES[0]])
        self.assertAlmostEqual(hs[FEATURES[0]]['st'][var][0].sum(), want)

    def test_datamc_normalization_parity_with_cards_and_blinding(self):
        for arm in ('A', 'B'):
            source = self.source()
            var = {FEATURES[0]: np.array([0., 1.5, 3.])}
            region = slim_datamc.Region('preselection', self.cfg)
            out = self.root / f'datamc_{arm}'
            slim_datamc.run(source, self.cfg, self.route, arm, self.scales(arm), var, region, out,
                            syst_band=True, partial_label='SYNTHETIC')
            numbers = json.loads((out / 'numbers.json').read_text())
            self.assertEqual(numbers['row_log']['data_rows_not_read_blind'], 10)
            self.assertEqual(numbers['row_log']['data_rows_plotted'], 0)
            self.assertTrue((out / f'{FEATURES[0]}.png').stat().st_size > 0)
            # Same totals as the card templates (pre-floor) built by the existing code.
            cfg = arm_config(self.cfg, arm)
            scored, _ = score_slim(self.source(), cfg, self.route, arm, Scorer(arm), input_manifest_sha256='i')
            with patch('scripts.combine.build_cards_from_templates.get_dataset_config', return_value=self.datasets), \
                 patch('scripts.combine.build_cards_from_templates.load_lumi', return_value=LUMI):
                na = {smp: ['xsec_hplusc_3FS_4FS'] for smp in scored['samples'] if smp != 'sig4'}
                hists, *_ = make_process_hists(scored, configure_era(cfg, YEAR), YEAR, na, {},
                                               self.route if arm == 'B' else None)
            for p in CLASSES:
                card = sum(hists[ch][p]['nominal'][0].sum() for ch in hists)
                mine = sum(numbers['variables'][FEATURES[0]]['per_class'][p]['yield'])
                self.assertAlmostEqual(card, mine, places=9, msg=(arm, p))
            comps = numbers['variables'][FEATURES[0]]['band_components']
            expected_obj = {x[:-2] for x in self.shifts if x.endswith('Up')}
            self.assertEqual({k for k in comps if k.startswith(('CMS_scale', 'CMS_res', 'CMS_met'))}, expected_obj)
            self.assertFalse([k for k in comps if k.endswith('Do')])
            hs = numbers['variables'][FEATURES[0]]['per_class']
            tot = np.array(numbers['variables'][FEATURES[0]]['mc_total'])
            self.assertAlmostEqual(tot.sum(), sum(sum(h['yield']) for h in hs.values()))
            self.assertIn('CMS_scale_j_2022', comps)
            self.assertIn('shape1', comps)
            self.assertIn('mc_stat', comps)
        with self.assertRaisesRegex(ValueError, 'Blinding'):
            slim_datamc.run(self.source(), self.cfg, self.route, 'A', self.scales('A'), var,
                            slim_datamc.Region('preselection', self.cfg), self.root / 'x', show_data=True)
        with self.assertRaisesRegex(ValueError, 'Blinding'):
            slim_datamc.run(self.source(), self.cfg, self.route, 'A', self.scales('A'), var,
                            slim_datamc.Region('SR_hplusc', self.cfg, Scorer('A')), self.root / 'y', show_data=True)
        with self.assertRaises(FileExistsError):
            slim_datamc.run(self.source(), self.cfg, self.route, 'A', self.scales('A'), var,
                            slim_datamc.Region('preselection', self.cfg), self.root / 'datamc_A')

    def test_datamc_cr_union_excludes_signal_argmax_data(self):
        var = {FEATURES[0]: np.array([0., 1.5, 3.])}
        scorer = Scorer('A')
        out = self.root / 'cr'
        slim_datamc.run(self.source(), self.cfg, self.route, 'A', self.scales('A'), var,
                        slim_datamc.Region('cr_union', self.cfg, scorer), out, show_data=True, syst_band=False)
        numbers = json.loads((out / 'numbers.json').read_text())
        t = pq.read_table(self.paths['data', 'nominal'])
        s = Scorer('A').score(matrix({k: t[k].to_numpy() for k in FEATURES}), t['event'].to_numpy())
        expect = int((np.argmax(s, axis=1) != CLASSES.index('hplusc')).sum())
        self.assertGreater(10, expect)
        self.assertEqual(numbers['row_log']['data_rows_plotted'], expect)
        self.assertEqual(sum(numbers['variables'][FEATURES[0]]['data']), expect)

    def test_closure_uses_shared_event_covariance_and_fitbin_map(self):
        checked = 0
        for binning in (slim_closure.VarBins(FEATURES[0], [0., 1.5, 3.]),
                        slim_closure.FitBins(arm_config(self.cfg, 'B'), Scorer('B'))):
            out = self.root / f'closure_{type(binning).__name__}'
            slim_closure.run([self.source()], self.route, 'B', binning, out, {}, 'synthetic', 'x', min_events=1)
            res = json.loads((out / 'closure.json').read_text())['samples']
            self.assertEqual(list(res), ['vjets'])
            t = pq.read_table(self.paths['vjets', 'nominal'])
            w, g = t['signed_weight_nominal'].to_numpy(), t['negrw_score'].to_numpy()
            idx = binning.index(t)
            S = shape_cov(idx, binning.size, w, g, [np.ones(len(w), bool)],
                          g_up=np.clip(g + t['negrw_std'].to_numpy(), -1, 1), min_events=1)
            if S is None:
                self.assertIsInstance(res['vjets']['shape'], str)
                continue
            sh = res['vjets']['shape']
            self.assertAlmostEqual(sh['chi2'], S['chi2'])
            np.testing.assert_allclose(sh['covariance'], S['C'])
            k = w.sum() / (np.abs(w) * g).sum()
            Nb = np.bincount(idx, weights=w, minlength=binning.size)
            Ab = np.bincount(idx, weights=np.abs(w) * g, minlength=binning.size)
            np.testing.assert_allclose(sh['residual_kA_minus_N'], k * Ab - Nb, atol=1e-12)
            self.assertAlmostEqual(res['vjets']['inclusive_ratio'], (np.abs(w) * g).sum() / w.sum())
            checked += 1
        self.assertGreaterEqual(checked, 1)

    def test_fitbin_map_refuses_mismatch(self):
        fb = slim_closure.FitBins(arm_config(self.cfg, 'B'), Scorer('B'))
        t = pq.read_table(self.paths['vjets', 'nominal'])
        fake = {'nominal': {'counts': {ch: np.full(fb.nb, 99.) for ch in fb.channels}}}
        with patch('analysis.sinks.hww.make_templates', return_value=fake):
            with self.assertRaisesRegex(ValueError, 'differs from make_templates'):
                fb.index(t)

    def test_compare_arms_yields_and_source_composition(self):
        dirs = {}
        for arm in ('A', 'B'):
            cfg = arm_config(self.cfg, arm)
            scored, _ = score_slim(self.source(), cfg, self.route, arm, Scorer(arm), input_manifest_sha256='i')
            d = self.root / f'scored_{arm}'
            d.mkdir()
            from coffea.util import save
            save(scored, str(d / 'scored.coffea'))
            (d / 'scoring_policy.json').write_text(json.dumps(dict(signal_arm=arm, source_mode='legacy_slim',
                                                                   input_manifest_sha256='i', diagnostic_model=False)))
            with patch('scripts.combine.build_cards_from_templates.get_dataset_config', return_value=self.datasets), \
                 patch('scripts.combine.build_cards_from_templates.load_lumi', return_value=LUMI):
                write_cards(scored, self.cfg, self.route, arm, YEAR, d / 'cards', {})
            dirs[arm] = d
        A, B = (compare_arms.read_arm(dirs[x], x, YEAR) for x in 'AB')
        res = compare_arms.compare(A, B, self.cfg, YEAR, self.route, self.datasets, LUMI)
        compare_arms.run_and_write(res, self.root / 'cmp', 'synthetic', {})
        comp = json.loads((self.root / 'cmp' / 'compare_arms.json').read_text())['composition']
        # arm A keeps no 3FS row: the sample is reported with zero yield, never dropped silently
        self.assertTrue(all(v['total'] == 0 for v in comp['A']['samples']['sig3']['per_channel'].values()))
        self.assertGreater(sum(v['total'] for v in comp['A']['samples']['sig4']['per_channel'].values()), 0)
        # synthetic 3FS GEN>=1 rows all carry weight -1: a signed, negative yield (floored only in the card)
        self.assertNotEqual(sum(v['total'] for v in comp['B']['samples']['sig3']['per_channel'].values()), 0)
        self.assertEqual(set(comp['B']['samples']), {'sig4', 'sig3'})
        self.assertEqual(set(comp['B']['by_source_scheme']), {'4FS', '3FS'})
        for arm in 'AB':
            for ch, c in comp[arm]['check_vs_card'].items():
                self.assertLess(c['max_abs_bin_diff_positive_bins'], 1e-9 + 1e-9 * abs(c['card_template']), (arm, ch, c))
        self.assertTrue((self.root / 'cmp' / 'yields.png').exists())
        B['policy']['input_manifest_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'different slim input'):
            compare_arms.compare(A, B, self.cfg, YEAR, self.route, self.datasets, LUMI)
        with self.assertRaisesRegex(ValueError, 'signal_arm'):
            compare_arms.read_arm(dirs['A'], 'B', YEAR)


class Performance(SlimFixture):

    def make_training(self, epochs=3, corrupt=False):
        split = self.root / 'split'
        prepare_split([self.source()], self.cfg, self.route, 'A', split, luminosities={YEAR: LUMI})
        man = json.loads((split / 'split_manifest.json').read_text())
        data, runs = self.root / 'bhive', {}
        rng = np.random.default_rng(1)
        for f in range(5):
            run = dict(config='cfg', model_name='M', dataset_version=f'd{f}', test_dataset_version=f't{f}',
                       training_version=f'v{f}')
            runs[str(f)] = run
            tr, inf = model_performance.fold_paths(data, run, epochs)
            tr.mkdir(parents=True); inf.mkdir(parents=True)
            truth = np.concatenate([pq.read_table(p, columns=['label'])['label'].to_numpy()
                                    for p in (split / man['models'][str(f)]['test_list']).read_text().split()])
            if corrupt and f == 2:
                truth = np.roll(np.where(truth == truth[0], (truth[0] + 1) % 6, truth), 1)
            logits = rng.normal(size=(len(truth), 6)) + 3 * np.eye(6)[truth]
            np.save(inf / 'prediction.npy', logits.astype(np.float32)); np.save(inf / 'truth.npy', truth)
            (tr / 'training_provenance.json').write_text(json.dumps({'status': 'completed'}))
            for role in ('training', 'validation'):
                np.savez(tr / f'{role}_metrics.npz', loss=np.linspace(1, .5, epochs), acc=np.linspace(.3, .6, epochs))
        return split, runs, data, man

    def test_heldout_rows_fold_coverage_balance_and_outputs(self):
        split, runs, data, man = self.make_training()
        rep = model_performance.compute(split, runs, data, 3, CLASSES)
        self.assertEqual(rep['rows'], sum(man['models'][str(f)]['rows']['test'] for f in range(5)))
        self.assertEqual(rep['fold_coverage'], [0, 1, 2, 3, 4])
        self.assertEqual(rep['prediction_transform'], 'row-wise softmax of saved logits')
        self.assertIn('UNWEIGHTED', rep['weighting'])
        self.assertTrue(all(b['max_abs_z'] < 5 for b in rep['class_balance']))
        from sklearn.metrics import roc_auc_score
        p = np.concatenate([model_performance.to_probabilities(np.load(model_performance.fold_paths(data, runs[str(f)], 3)[1] / 'prediction.npy'))[0] for f in range(5)])
        t = np.concatenate([np.load(model_performance.fold_paths(data, runs[str(f)], 3)[1] / 'truth.npy') for f in range(5)])
        for i, c in enumerate(CLASSES):
            self.assertAlmostEqual(rep['one_vs_rest'][c]['auc'], roc_auc_score(t == i, p[:, i]), places=10)
        out = self.root / 'perf'
        out.mkdir()
        slim_common = sys.modules['slim_common']
        slim_common.write_json(out / 'performance.json', rep)
        model_performance.render(json.loads((out / 'performance.json').read_text()), out, 'synthetic')
        for f in ('roc.png', 'confusion.png', 'learning_curves.png'):
            self.assertTrue((out / f).stat().st_size > 0)

    def test_cli_writes_new_directory_with_manifest(self):
        split, runs, data, _ = self.make_training()
        (self.root / 'runs.json').write_text(json.dumps(runs))
        (self.root / 'bhive.yml').write_text('truths: [' + ', '.join('is_' + c for c in CLASSES) + ']\n')
        out = self.root / 'perf_cli'
        argv = ['model_performance.py', '--split', str(split), '--bhive_runs', str(self.root / 'runs.json'),
                '--bhive_output', str(data), '--bhive_config', str(self.root / 'bhive.yml'), '--epochs', '3',
                '--label', 'synthetic', '--output', str(out)]
        with patch.object(sys, 'argv', argv):
            model_performance.main()
        man = json.loads((out / 'manifest.json').read_text())
        self.assertEqual(set(man['outputs']), {'performance.json', 'roc.png', 'confusion.png', 'learning_curves.png'})
        for f, v in man['outputs'].items():
            self.assertEqual(sys.modules['slim_common'].sha256(out / f), v['sha256'])
        self.assertEqual(json.loads((out / 'performance.json').read_text())['signal_arm'], 'A')
        with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit):
            model_performance.main()

    def test_refuses_wrong_rows_counts_and_incomplete_epochs(self):
        split, runs, data, _ = self.make_training(corrupt=True)
        with self.assertRaisesRegex(ValueError, 'class counts'):
            model_performance.compute(split, runs, data, 3, CLASSES)
        with self.assertRaises((ValueError, FileNotFoundError)):
            model_performance.compute(split, runs, data, 30, CLASSES)
        runs.pop('4')
        with self.assertRaisesRegex(ValueError, 'cover folds'):
            model_performance.compute(split, runs, data, 3, CLASSES)


class Publish(unittest.TestCase):

    def test_copy_verify_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / 'afs' / 'registered'
            (src / 'sub').mkdir(parents=True)
            (src / 'meta.yaml').write_text('a: 1\n')
            (src / 'fold_0.onnx').write_bytes(os.urandom(1000))
            (src / 'sub' / 'x.json').write_text('{}')
            os.symlink(src / 'meta.yaml', src / 'link.yaml')
            single = tmp / 'afs' / 'summary.json'
            single.write_text('{"r": 1}')
            root = tmp / 'eos'
            root.mkdir()
            before = {p: p.read_bytes() for p in src.rglob('*') if p.is_file()}
            rec = publish_artifacts.publish([str(src) + '=registered_A', str(single)], root / 'pub_v1', root, 'test')
            self.assertEqual(rec['status'], 'verified')
            self.assertTrue((root / 'pub_v1' / 'registered_A' / 'fold_0.onnx').exists())
            self.assertTrue((root / 'pub_v1' / 'registered_A' / 'meta.yaml').exists())
            self.assertEqual((root / 'pub_v1' / 'summary.json').read_text(), '{"r": 1}')
            sums = (root / 'pub_v1' / 'SHA256SUMS').read_text().splitlines()
            self.assertEqual(len(sums), 5)
            for line in sums:
                h, rel = line.split('  ')
                self.assertEqual(publish_artifacts.sha256(root / 'pub_v1' / rel), h)
            self.assertEqual(before, {p: p.read_bytes() for p in src.rglob('*') if p.is_file()})
            self.assertEqual(os.stat(src / 'meta.yaml').st_mtime, os.stat(root / 'pub_v1/registered_A/meta.yaml').st_mtime)
            with self.assertRaises(FileExistsError):
                publish_artifacts.publish([str(single)], root / 'pub_v1', root)
            with self.assertRaisesRegex(ValueError, 'not under'):
                publish_artifacts.publish([str(single)], tmp / 'elsewhere', root)
            with self.assertRaisesRegex(ValueError, 'exceed'):
                publish_artifacts.publish([str(src)], root / 'pub_v2', root, max_bytes=10)
            self.assertFalse((root / 'pub_v2').exists())
            dry = publish_artifacts.publish([str(src)], root / 'pub_v3', root, dry_run=True)
            self.assertEqual(dry['status'], 'dry_run')
            self.assertFalse((root / 'pub_v3').exists())
            # an existing destination file inside a fresh dest can only come from a race: exclusive create refuses
            with self.assertRaises(FileExistsError):
                (root / 'race').mkdir(); (root / 'race' / 'f').write_text('x')
                publish_artifacts.copy_one(single, root / 'race' / 'f')


if __name__ == '__main__':
    unittest.main()
