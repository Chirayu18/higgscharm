"""split_slim.write_split_mixed: shards mix samples/classes, events/weights/folds unchanged, lists consistent."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def table(sample, label, n, extra):
    ev = np.arange(n) * 7 + label * 100003
    cols = {'f1': np.random.default_rng(label).normal(size=n), 'event': ev, 'fold': ev % 5,
            'label': np.full(n, label), 'sample': [sample] * n, 'weight': np.full(n, 0.5 + label)}
    cols[extra] = np.ones(n)   # sample-specific column (e.g. a theory weight) must be dropped
    t = pa.table(cols)
    return t.replace_schema_metadata({b'features_hash': b'fh', b'selection_hash': b'sh', b'folds': b'5', b'sample': sample.encode()})


class MixedSplit(unittest.TestCase):
    def test_mixed_layout(self):
        from scripts.mva.split_slim import write_split_mixed
        tabs = [(f'in_{i}.parquet', table(f's{i}', i % 3, 4000 + 300 * i, f'only_{i}')) for i in range(6)]
        with tempfile.TemporaryDirectory() as d:
            ins = []
            for name, t in tabs:
                p = Path(d) / name; pq.write_table(t, p); ins.append(p)
            out = Path(d) / 'split'
            info = write_split_mixed(tabs, [(b'fh', b'sh', b'5')], ins, out, 5, rows_per_shard=1000, seed=1)
            shards = sorted(out.glob('shard_*_fold_*.parquet'))
            got = pa.concat_tables([pq.read_table(s) for s in shards]).to_pandas()
            ref = pa.concat_tables([t.select(['event', 'fold', 'label', 'sample', 'weight']).replace_schema_metadata(None)
                                    for _, t in tabs]).to_pandas()
            key = ['sample', 'event']
            # same multiset of events with identical weight/fold/label
            self.assertEqual(len(got), len(ref))
            m = got.merge(ref, on=key, suffixes=('', '_ref'))
            self.assertEqual(len(m), len(ref))
            for c in ('fold', 'label', 'weight'):
                self.assertTrue((m[c] == m[c + '_ref']).all(), c)
            # each shard holds one fold, and full-size shards mix several classes
            for s in shards:
                t = pq.read_table(s).to_pandas()
                f = int(s.stem.rsplit('_', 1)[1])
                self.assertTrue((t['fold'] == f).all())
                if len(t) == 1000:
                    self.assertGreater(t['label'].nunique(), 1)
                self.assertNotIn('only_0', t.columns)
            # file lists: model i tests on fold i only; counts add up
            for i in range(5):
                test = (out / f'model_{i}' / 'test.txt').read_text().split()
                self.assertTrue(all(p.endswith(f'_fold_{i}.parquet') for p in test))
                self.assertEqual(info['models'][i]['rows']['test'] + info['models'][i]['rows']['train'], len(ref))
            self.assertEqual(info['shard_layout']['mode'], 'mixed_shuffled')
            self.assertEqual(json.loads((out / 'split_manifest.json').read_text())['shard_layout']['seed'], 1)


if __name__ == '__main__':
    unittest.main()
