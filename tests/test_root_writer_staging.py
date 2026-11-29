#!/usr/bin/env python3
"""Shared ROOT writer (make_combine_inputs.write_root / write_data_obs) builds the file on local scratch
and only copies it to the destination: uproot must never open the destination itself (in-place uproot
writes onto EOS FUSE left stale bytes in the EOS server copy). Content must round-trip exactly.

  python3 tests/test_root_writer_staging.py -v      (repository root, coffea container)
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import uproot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts' / 'combine'))
import make_combine_inputs as mci  # noqa: E402


class TestRootWriterStaging(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.edges = np.array([0.0, 0.2, 0.35, 0.5, 0.8, 1.0])
        self.ch, self.procs, self.bkg = ['SR_a', 'CR_b'], ['sig', 'b1', 'b2'], ['b1', 'b2']
        self.vars = [('nominal', ''), ('sUp', ''), ('sDown', '')]
        self.h = {c: {p: {v: (rng.uniform(0.1, 50, 5), rng.uniform(0.01, 2, 5)) for v, _ in self.vars}
                      for p in self.procs} for c in self.ch}

    def test_stage_then_copy_and_exact_roundtrip(self):
        with tempfile.TemporaryDirectory() as dest_dir, tempfile.TemporaryDirectory() as scratch:
            dest = Path(dest_dir) / 'cards' / 'templates.root'
            opened = []
            real_recreate, real_update = uproot.recreate, uproot.update
            rec = lambda p, *a, **k: (opened.append(str(p)), real_recreate(p, *a, **k))[1]
            upd = lambda p, *a, **k: (opened.append(str(p)), real_update(p, *a, **k))[1]
            with mock.patch.dict(os.environ, {'TMPDIR': scratch}), \
                 mock.patch.object(tempfile, 'tempdir', None), \
                 mock.patch.object(mci.uproot, 'recreate', rec), mock.patch.object(mci.uproot, 'update', upd):
                n = mci.write_root(dest, self.h, self.ch, self.procs, self.vars, self.edges)
                obs = mci.write_data_obs(dest, self.h, self.ch, self.bkg, self.edges)
            self.assertEqual(n, len(self.ch) * len(self.procs) * len(self.vars))
            self.assertEqual(len(opened), 2)
            for p in opened:   # uproot only ever touched local scratch
                self.assertTrue(p.startswith(scratch), p)
            self.assertEqual(sorted(os.listdir(dest.parent)), ['templates.root'])   # no .partial left
            f = uproot.open(dest)
            names = sorted(k.split(';')[0] for k in f.keys())
            want = sorted([f'{c}_{p}' if v == 'nominal' else f'{c}_{p}_{v}' for c in self.ch for p in self.procs
                           for v, _ in self.vars] + [f'{c}_data_obs' for c in self.ch])
            self.assertEqual(names, want)
            z = lambda a: np.concatenate([[0.0], a, [0.0]])
            for c in self.ch:
                for p in self.procs:
                    for v, _ in self.vars:
                        h = f[f'{c}_{p}' if v == 'nominal' else f'{c}_{p}_{v}']
                        np.testing.assert_array_equal(h.values(flow=True), z(self.h[c][p][v][0]))
                        np.testing.assert_array_equal(h.variances(flow=True), z(self.h[c][p][v][1]))
                        np.testing.assert_array_equal(h.axis().edges(), self.edges)
                d = f[f'{c}_data_obs']
                cnt = np.sum([self.h[c][b]['nominal'][0] for b in self.bkg], axis=0)
                s2 = np.sum([self.h[c][b]['nominal'][1] for b in self.bkg], axis=0)
                np.testing.assert_array_equal(d.values(flow=True), z(cnt))
                np.testing.assert_array_equal(d.variances(flow=True), z(s2))
                self.assertEqual(obs[c], cnt.sum())

    def test_failed_write_leaves_destination_untouched(self):
        with tempfile.TemporaryDirectory() as dest_dir:
            dest = Path(dest_dir) / 'templates.root'
            dest.write_bytes(b'previous')
            with self.assertRaises(RuntimeError):
                with mci._local_stage(dest) as local:
                    local.write_bytes(b'half-written')
                    raise RuntimeError('writer failed mid-file')
            self.assertEqual(dest.read_bytes(), b'previous')
            self.assertEqual(sorted(os.listdir(dest_dir)), ['templates.root'])

if __name__ == '__main__':
    unittest.main()
