"""Tests for the blind inference tools (G-08 limits, G-09 impacts, G-12 audit).

Unit tests run in the coffea 0.7.30 / py3.10 container (uproot, matplotlib,
the repository writer). TestCombineToy runs only where Combine is on PATH
(cmsenv) and HTOWW_TOY_CARDS points at cards from tests/make_toy_slim_cards.py;
otherwise it is skipped and reported as skipped. All templates are synthetic.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'combine'))
sys.path.insert(0, str(ROOT / 'tests'))

import inference_common as ic  # noqa: E402

try:
    import uproot  # noqa: F401
    import make_combine_inputs  # noqa: F401
    HAVE_WRITER = True
except Exception:  # pragma: no cover - environment dependent
    HAVE_WRITER = False

GOOD_ROWS = [(0.025, 1.0, 0), (0.16, 1.4, 0), (0.5, 2.0, 0), (0.84, 2.9, 0), (0.975, 4.0, 0)]
TOY_POLICY = {'shape_only_systematics': {'scalevar_muR': ['higgsbkg', 'st', 'diboson', 'vjets']},
              'alternative_samples': {'tt_hdamp': {'process': 'tt'}}}


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='slim_inference_test_'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestQuantiles(unittest.TestCase):
    def test_good(self):
        q = ic.validate_expected_limits(GOOD_ROWS, r_max=100)
        self.assertEqual(q['0.5'], 2.0)
        self.assertEqual(list(q), ['0.025', '0.16', '0.5', '0.84', '0.975'])

    def test_refusals(self):
        bad = {
            'missing': GOOD_ROWS[:4],
            'nan': GOOD_ROWS[:2] + [(0.5, float('nan'), 0)] + GOOD_ROWS[3:],
            'inf': GOOD_ROWS[:4] + [(0.975, math.inf, 0)],
            'zero': [(0.025, 0.0, 0)] + GOOD_ROWS[1:],
            'unordered': GOOD_ROWS[:2] + [(0.5, 1.2, 0)] + GOOD_ROWS[3:],
            'observed': GOOD_ROWS + [(-1, 2.2, 0)],
            'duplicate': GOOD_ROWS + [(0.5, 2.0, 0)],
            'stray': GOOD_ROWS + [(0.3, 2.0, 0)],
        }
        for name, rows in bad.items():
            with self.subTest(name), self.assertRaises(ic.InferenceError):
                ic.validate_expected_limits(rows, r_max=100)
        with self.assertRaises(ic.InferenceError):
            ic.validate_expected_limits(GOOD_ROWS, r_max=4.0)  # at the boundary

    def test_mass_token(self):
        self.assertEqual(ic.mass_token(125.0), '125')
        self.assertEqual(ic.mass_token(125.09), '125.09')
        for bad in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                ic.mass_token(bad)


class TestReceipts(Tmp):
    def test_argv_only_and_records(self):
        r = ic.Receipts(self.tmp)
        with self.assertRaises(TypeError):
            r.run('s', 'echo hi', cwd=self.tmp)
        marker = self.tmp / 'pwned'
        rec = r.run('lit', [sys.executable, '-c', 'import sys;print(sys.argv[1])', f'$(touch {marker}); `touch {marker}`'],
                    cwd=self.tmp)
        self.assertFalse(marker.exists(), 'argument must not reach a shell')
        self.assertEqual(rec['returncode'], 0)
        self.assertEqual(rec['log_sha256'], ic.sha256(rec['log']))
        cmds = json.loads((self.tmp / 'commands.json').read_text())
        self.assertEqual(cmds[0]['argv'][0], sys.executable)
        self.assertEqual(json.loads((self.tmp / 'exit_codes.json').read_text()), {'lit': 0})

    def test_nonzero_and_failure_lines(self):
        r = ic.Receipts(self.tmp)
        with self.assertRaises(ic.InferenceError):
            r.run('bad', [sys.executable, '-c', 'raise SystemExit(3)'], cwd=self.tmp)
        with self.assertRaises(ic.InferenceError):
            r.run('warn', [sys.executable, '-c', 'print("Minimization failed for r")'], cwd=self.tmp)
        codes = json.loads((self.tmp / 'exit_codes.json').read_text())
        self.assertEqual(codes, {'bad': 3, 'warn': 0})
        with self.assertRaises(ValueError):
            r.run('bad', [sys.executable, '-c', 'pass'], cwd=self.tmp)  # duplicate id
        with self.assertRaises(ValueError):
            r.run('a;b', [sys.executable, '-c', 'pass'], cwd=self.tmp)

    def test_new_dir_refuses(self):
        with self.assertRaises(FileExistsError):
            ic.new_dir(self.tmp)
        (self.tmp / 'link').symlink_to(self.tmp / 'nowhere')
        with self.assertRaises(FileExistsError):
            ic.new_dir(self.tmp / 'link')


@unittest.skipUnless(HAVE_WRITER, 'needs uproot and the repository writer (coffea container)')
class TestCards(Tmp):
    def setUp(self):
        super().setUp()
        import make_toy_slim_cards as toy
        self.toy = toy
        self.cards = {}
        for arm in ('A', 'B'):
            out = self.tmp / f'toy_{arm}'
            toy.main(['--arm', arm, '--output', str(out), '--eras', '2022preEE,2023preBPix'])
            self.cards[arm] = {e: out / e / 'datacard.txt' for e in ('2022preEE', '2023preBPix')}

    def card(self, arm='A', era='2022preEE'):
        return ic.parse_datacard(self.cards[arm][era])

    def test_parse_matches_writer(self):
        dc = self.card()
        self.assertEqual(dc.bins, list(self.toy.CHANNELS))
        self.assertEqual(dc.signal_processes, ['hplusc'])
        self.assertIn('xsec_hplusc_3FS_4FS', dc.systs)
        self.assertNotIn('xsec_hplusc_3FS_4FS', self.card('B').systs)
        self.assertEqual(ic.check_free_rate_param(dc, 'tt'), ['rate_tt'])
        self.assertEqual(sorted(dc.automc), sorted(dc.bins))

    def test_derive_modes(self):
        dc = self.card()
        lnn = {n for n, (t, _, _) in dc.systs.items() if t == 'lnN'}
        shp = {n for n, (t, _, _) in dc.systs.items() if t == 'shape'}
        for mode, keep in (('full', lnn | shp), ('rate_only', lnn), ('stat_only', set())):
            dest = self.tmp / f'{mode}.txt'
            rec = ic.derive_card(dc, mode, dest)
            d2 = ic.parse_datacard(dest)
            self.assertEqual(set(d2.systs), keep, mode)
            self.assertEqual(d2.rates, dc.rates)
            self.assertEqual(d2.col_procs, dc.col_procs)
            self.assertEqual(sorted(d2.automc), sorted(dc.automc))
            self.assertEqual(ic.check_free_rate_param(d2, 'tt'), ['rate_tt'])
            ic.check_absolute_shapes(d2)
            self.assertEqual(rec['card_sha256'], ic.sha256(dest))
            with self.assertRaises(FileExistsError):
                ic.derive_card(dc, mode, dest)
        with self.assertRaises(ValueError):
            ic.derive_card(dc, 'freeze_everything', self.tmp / 'x.txt')

    def _edited(self, transform, name='edited.txt'):
        src = self.cards['A']['2022preEE']
        dest = src.parent / name
        dest.write_text(transform(src.read_text()))
        return dest

    def test_refuse_unsupported_and_constrained_rate(self):
        dc = ic.parse_datacard(self._edited(lambda s: s + '\nrate_tt param 1.0 0.1\n'))
        with self.assertRaises(ic.InferenceError):
            ic.check_free_rate_param(dc, 'tt')
        with self.assertRaises(ic.InferenceError):
            ic.derive_card(dc, 'stat_only', self.tmp / 'v.txt')
        dc = ic.parse_datacard(self._edited(lambda s: s.replace('rate_tt rateParam', '#'), 'norate.txt'))
        with self.assertRaises(ic.InferenceError):
            ic.check_free_rate_param(dc, 'tt')
        dc = ic.parse_datacard(self._edited(lambda s: s.replace('templates.root', 'missing.root'), 'miss.txt'))
        with self.assertRaises(ic.InferenceError):
            ic.derive_card(dc, 'full', self.tmp / 'm.txt')

    def test_limits_driver_input_checks(self):
        import run_expected_limits as rel
        a = self.cards['A']['2022preEE']
        rel.check_input_card('2022preEE', a, 'A', 'synthetic_toy', 'tt')
        with self.assertRaises(ic.InferenceError):
            rel.check_input_card('2022preEE', a, 'B', 'synthetic_toy', 'tt')     # arm mismatch
        with self.assertRaises(ic.InferenceError):
            rel.check_input_card('2022preEE', a, 'A', 'analysis', 'tt')          # diagnostic toy
        with self.assertRaises(ic.InferenceError):
            rel.check_input_card('2022preEE', self.cards['B']['2022preEE'], 'A', 'synthetic_toy', 'tt')

    def test_limits_cli_refusals_before_output(self):
        import run_expected_limits as rel
        out = self.tmp / 'lim'
        a = f'2022preEE={self.cards["A"]["2022preEE"]}'
        for argv in (['--modes', 'full,bogus'], ['--group', 'g=2099x'], ['--r_min', '5', '--r_max', '1']):
            with self.subTest(argv), self.assertRaises(SystemExit):
                rel.main(['--card', a, '--arm', 'A', '--input_kind', 'synthetic_toy', '--output', str(out)] + argv)
        if shutil.which('combine') is None:
            with self.assertRaises(ic.InferenceError):
                rel.main(['--card', a, '--arm', 'A', '--input_kind', 'synthetic_toy', '--output', str(out)])
        self.assertFalse(out.exists())

    def audit(self, arm, cards, extra=(), policy=TOY_POLICY):
        import audit_cards
        import yaml
        pol = self.tmp / f'pol_{len(list(self.tmp.iterdir()))}.yaml'
        pol.write_text(yaml.safe_dump(policy))
        out = self.tmp / f'audit_{len(list(self.tmp.iterdir()))}'
        argv = ['--arm', arm, '--policy', str(pol), '--output', str(out)] + list(extra)
        for e, c in cards.items():
            argv += ['--card', f'{e}={c}']
        rc = audit_cards.main(argv)
        rep = json.loads((out / 'audit.json').read_text())
        return rc, {(c['id'], c['era']): c for c in rep['checks']}

    def test_audit_toy_passes(self):
        for arm in ('A', 'B'):
            rc, checks = self.audit(arm, self.cards[arm], ['--plots'])
            fails = [k for k, c in checks.items() if c['status'] == 'fail']
            self.assertEqual(rc, 0, fails)
            self.assertEqual(checks[('data_obs_is_background_asimov', '2022preEE')]['status'], 'pass')
            self.assertEqual(checks[('migrations_event_level', '2022preEE')]['status'], 'not_checked')
            self.assertEqual(checks[('dead_shape_cells', '2022preEE')]['status'], 'warn')  # writer: top_pt '1' everywhere

    def test_audit_catches_defects(self):
        import uproot
        import numpy as np
        A = self.cards['A']
        # wrong arm
        rc, checks = self.audit('B', A)
        self.assertEqual(checks[('arm_fs_shape', '2022preEE')]['status'], 'fail')
        # rate parity + lumi on tt + wrong-year name, by editing the card text
        txt = A['2022preEE'].read_text()
        lines = txt.splitlines()
        i = next(k for k, l in enumerate(lines) if l.startswith('rate '))
        toks = lines[i].split()
        toks[1] = str(float(toks[1]) * 1.1)
        lines[i] = ' '.join(toks)
        bad = '\n'.join(lines).replace('CMS_eff_m_id_2022', 'CMS_eff_m_id_2023')
        j = next(k for k, l in enumerate(bad.splitlines()) if l.startswith('lumi_13p6TeV'))
        procs = next(l for l in bad.splitlines() if l.startswith('process') and 'hplusc' in l).split()[1:]
        ll = bad.splitlines()
        cells = ll[j].split()
        cells[2:] = ['1.014'] * len(procs)
        ll[j] = ' '.join(cells)
        card = A['2022preEE'].parent / 'bad.txt'
        card.write_text('\n'.join(ll) + '\n')
        rc, checks = self.audit('A', {'2022preEE': card})
        self.assertEqual(rc, 1)
        for cid in ('nominal_parity_card_root', 'tt_no_lumi', 'year_names', 'shape_templates'):
            self.assertEqual(checks[(cid, '2022preEE')]['status'], 'fail', cid)
        # nonfinite template, signal in data_obs, broken shape-only
        root = A['2023preBPix'].parent / 'templates.root'
        with uproot.open(root) as f:
            hs = {k: (f[k].values(), f[k].variances(), f[k].axis().edges()) for k in f.keys(cycle=False)}
        from make_combine_inputs import to_uproot_th1
        v, w2, e = hs['SR_hplusc_vjets_CMS_pileup_2023Up']
        hs['SR_hplusc_vjets_CMS_pileup_2023Up'] = (np.where(np.arange(len(v)) == 0, np.nan, v), w2, e)
        v, w2, e = hs['CR_tt_data_obs']
        hs['CR_tt_data_obs'] = (v + hs['CR_tt_hplusc'][0], w2, e)
        v, w2, e = hs['CR_st_st_scalevar_muRUp']
        hs['CR_st_st_scalevar_muRUp'] = (v * 1.05, w2, e)
        with uproot.recreate(root) as f:
            for k, (v, w2, e) in hs.items():
                f[k] = to_uproot_th1(np.asarray(v), np.asarray(w2), e, k)
        rc, checks = self.audit('A', {'2023preBPix': A['2023preBPix']})
        for cid in ('shape_templates', 'data_obs_is_background_asimov', 'policy_shape_only'):
            self.assertEqual(checks[(cid, '2023preBPix')]['status'], 'fail', cid)

    def test_audit_root_check_modes(self):
        try:
            import ROOT  # noqa
            have_root = True
        except ImportError:
            have_root = False
        A = {'2022preEE': self.cards['A']['2022preEE']}
        rc, checks = self.audit('A', A)                      # auto
        st = checks[('root_readability', '2022preEE')]['status']
        self.assertEqual(st, 'pass' if have_root else 'not_checked')
        if not have_root:
            rc, checks = self.audit('A', A, ['--root_check', 'require'])
            self.assertEqual((rc, checks[('root_readability', '2022preEE')]['status']), (1, 'fail'))
        rc, checks = self.audit('A', A, ['--root_check', 'off'])
        self.assertNotIn(('root_readability', '2022preEE'), checks)

    def test_audit_compare(self):
        A = self.cards['A']
        rc, checks = self.audit('A', {'2022preEE': A['2022preEE']}, ['--compare', f'2022preEE={A["2022preEE"]}'])
        self.assertEqual(checks[('compare_nominal_parity', '2022preEE')]['status'], 'pass')
        other = self.tmp / 'other'
        self.toy.main(['--arm', 'A', '--output', str(other), '--eras', '2022preEE', '--seed', '8'])
        rc, checks = self.audit('A', {'2022preEE': A['2022preEE']},
                                ['--compare', f'2022preEE={other / "2022preEE" / "datacard.txt"}'])
        self.assertEqual(checks[('compare_nominal_parity', '2022preEE')]['status'], 'fail')


class TestImpactsChecks(unittest.TestCase):
    def data(self):
        par = lambda n: {'name': n, 'r': [0.8, 1.0, 1.2], 'fit': [-1.0, 0.0, 1.0], 'impact_r': 0.2}
        return {'POIs': [{'name': 'r', 'fit': [0.5, 1.0, 1.6]}],
                'params': [par('lumi'), par('top_pt'), par('prop_binSR_hplusc_bin0')]}

    def test_check_and_rank(self):
        import run_impacts as ri
        chk = ri.check_impacts(self.data(), ['lumi', 'top_pt'], (-10, 10))
        self.assertEqual((chk['n_params'], chk['n_mcstat'], chk['n_ranked']), (3, 1, 2))
        self.assertEqual([p['name'] for p in ri.ranked_copy(self.data())['params']], ['lumi', 'top_pt'])

    def test_refusals(self):
        import run_impacts as ri
        with self.assertRaises(ic.InferenceError):
            ri.check_impacts(self.data(), ['lumi', 'top_pt', 'missing_np'], (-10, 10))
        d = self.data()
        d['params'][0]['r'][1] = float('nan')
        with self.assertRaises(ic.InferenceError):
            ri.check_impacts(d, ['lumi'], (-10, 10))
        with self.assertRaises(ic.InferenceError):
            ri.check_impacts(self.data(), ['lumi'], (1.0, 10))          # best fit at boundary
        with self.assertRaises(ic.InferenceError):
            ri.check_impacts(self.data(), ['lumi'], (-10, 10), free_params=['rate_tt'])
        d = self.data()
        d['POIs'] = []
        with self.assertRaises(ic.InferenceError):
            ri.check_impacts(d, [], (-10, 10))


class TestRender(Tmp):
    def summary(self, validated=True, median=2.0):
        q = dict(zip(['0.025', '0.16', '0.5', '0.84', '0.975'], [1.0, 1.4, median, 2.9, 4.0]))
        s = dict(validated=validated, input_kind='synthetic_toy', arm='A', mass=125.0, modes=['full'],
                 results={'full': {'all': dict(quantiles=q)}})
        p = self.tmp / f's{len(list(self.tmp.iterdir()))}.json'
        p.write_text(json.dumps(s))
        return p

    def test_render_and_refuse(self):
        import render_limits as rl
        out = self.tmp / 'plot'
        self.assertEqual(rl.main(['--summary', str(self.summary()), '--output', str(out)]), 0)
        for f in ('expected_limits.png', 'expected_limits.pdf', 'numbers.json'):
            self.assertTrue((out / f).stat().st_size > 0, f)
        nums = json.loads((out / 'numbers.json').read_text())
        self.assertEqual(nums['rows'][0]['quantiles'][2], 2.0)
        self.assertEqual(rl.main(['--summary', str(self.summary(False)), '--output', str(self.tmp / 'p2')]), 2)
        self.assertEqual(rl.main(['--summary', str(self.summary(median=float('nan'))),
                                  '--output', str(self.tmp / 'p3')]), 2)
        self.assertFalse((self.tmp / 'p2').exists())
        with self.assertRaises(FileExistsError):
            rl.main(['--summary', str(self.summary()), '--output', str(out)])


@unittest.skipUnless(shutil.which('combine') and os.environ.get('HTOWW_TOY_CARDS'),
                     'needs cmsenv Combine and HTOWW_TOY_CARDS (synthetic toy cards)')
class TestCombineToy(Tmp):
    """Real Combine on SYNTHETIC toy cards: software check of the drivers only."""

    def cards(self, arm):
        base = Path(os.environ['HTOWW_TOY_CARDS']) / os.environ.get(f'HTOWW_TOY_{arm}', f'toy_{arm}')
        return {e.name: e / 'datacard.txt' for e in sorted(base.iterdir())}

    def run_limits(self, extra, arm='A'):
        out = self.tmp / f'lim_{len(list(self.tmp.iterdir()))}'
        argv = [sys.executable, str(ROOT / 'scripts/combine/run_expected_limits.py'), '--arm', arm,
                '--input_kind', 'synthetic_toy', '--output', str(out)] + extra
        for e, c in self.cards(arm).items():
            argv += ['--card', f'{e}={c}']
        p = subprocess.run(argv, capture_output=True, text=True)
        return p, out

    def test_limits_modes_and_groups(self):
        p, out = self.run_limits(['--modes', 'full,rate_only,stat_only', '--group', 'y2022=2022preEE,2022postEE',
                                  '--no_per_era'])
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        s = json.loads((out / 'summary.json').read_text())
        med = {m: s['results'][m]['all']['median'] for m in s['modes']}
        self.assertLessEqual(med['stat_only'], med['rate_only'] * 1.0001)
        self.assertLessEqual(med['rate_only'], med['full'] * 1.0001)
        for m in s['modes']:
            for g, r in s['results'][m].items():
                self.assertTrue(r['stability']['checked'])
                self.assertLessEqual(r['stability']['max_relative_deviation'], 0.01)
        comb = ic.parse_datacard(s['results']['full']['all']['combined_card'])
        ic.check_absolute_shapes(comb)
        self.assertEqual(ic.check_free_rate_param(comb, 'tt'), ['rate_tt'])

    def test_audit_with_pyroot(self):
        import audit_cards
        out = self.tmp / 'audit_root'
        argv = ['--arm', 'A', '--root_check', 'require', '--output', str(out)]
        for e, c in self.cards('A').items():
            argv += ['--card', f'{e}={c}']
        audit_cards.main(argv)
        checks = json.loads((out / 'audit.json').read_text())['checks']
        st = {c['status'] for c in checks if c['id'] == 'root_readability'}
        self.assertTrue(st and st <= {'pass', 'fail'}, st)   # ran with PyROOT; verdict is per file

    @unittest.skipUnless(os.environ.get('HTOWW_DEGENERATE_CARD'),
                         'needs HTOWW_DEGENERATE_CARD (a toy card unstable at rMax 1e5)')
    def test_rmax_instability_refused(self):
        # Combine AsymptoticLimits at rMax 1e5 gave wrong quantiles with no warning (toy v1 2023postBPix:
        # 2.489 vs 0.538; toy v2 A seed 7 eras 2022preEE,2022postEE, card 2022preEE: 2.089 vs 0.583).
        # The stability rerun must refuse it; rMax is set explicitly (the default is now 1000).
        out = self.tmp / 'lim_unstable'
        p = subprocess.run([sys.executable, str(ROOT / 'scripts/combine/run_expected_limits.py'), '--arm', 'A',
                            '--input_kind', 'synthetic_toy', '--modes', 'full', '--output', str(out),
                            '--r_max', '100000', '--card', 'unstable=' + os.environ['HTOWW_DEGENERATE_CARD']],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stdout[-1000:] + p.stderr[-1000:])
        self.assertIn('depends on rMax', json.loads((out / 'failure.json').read_text())['error'])
        self.assertFalse((out / 'summary.json').exists())

    def test_boundary_refused(self):
        p, out = self.run_limits(['--modes', 'stat_only', '--no_per_era', '--r_max', '0.01'])
        self.assertEqual(p.returncode, 2)
        self.assertFalse((out / 'summary.json').exists())
        self.assertFalse(json.loads((out / 'failure.json').read_text())['validated'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
