"""In-job merge of per-chunk slim shards (analysis/utils/slim_job_merge.py)."""
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from analysis.utils.slim_job_merge import merge_job_shards


def shard(path, chunk, rows, **md):
    meta = dict(dict(sample='tt', shift='nominal'), chunk=chunk, source_file=f'/store/{chunk}.root')
    meta.update(md)
    t = pa.table({'event': list(range(rows)), 'x': [None] * rows if rows == 1 else [1.0] * rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t.replace_schema_metadata({k.encode(): v.encode() for k, v in meta.items()}), path)


class JobMerge(unittest.TestCase):
    def test_one_file_per_tree_with_chunk_bookkeeping(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            local, dest = t / 'shards', t / 'eos'
            tree = local / 'wf__train' / '2022postEE' / 'tt_3' / 'base'
            shard(tree / 'b.parquet', 'f-b', 2)
            shard(tree / 'a.parquet', 'f-a', 1)        # all-null column in this chunk: type promoted
            shard(tree / 'jUp' / 'a.parquet', 'f-a', 3, shift='jUp')
            published = merge_job_shards(local, 'tt_3', str(dest))
            self.assertEqual(published, {'wf__train/2022postEE/tt_3/base': 3,
                                         'wf__train/2022postEE/tt_3/base/jUp': 3})
            out = dest / 'wf__train/2022postEE/tt_3/base/tt_3.parquet'
            self.assertEqual(sorted(p.name for p in out.parent.glob('*.parquet')), ['tt_3.parquet'])
            table = pq.read_table(out)
            md = {k.decode(): v.decode() for k, v in table.schema.metadata.items()}
            self.assertEqual([c['chunk'] for c in json.loads(md['chunks'])], ['f-a', 'f-b'])
            self.assertEqual([c['rows'] for c in json.loads(md['chunks'])], [1, 2])
            self.assertEqual(table['event'].to_pylist(), [0, 0, 1])   # chunk order, rows kept
            self.assertEqual(md['sample'], 'tt')

    def test_disagreeing_chunks_are_refused_before_publishing(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            local, dest = t / 'shards', t / 'eos'
            tree = local / 'wf__train' / '2022postEE' / 'tt_3' / 'base'
            shard(tree / 'a.parquet', 'f-a', 2, weight_variations='["a"]')
            shard(tree / 'b.parquet', 'f-b', 2, weight_variations='["b"]')
            with self.assertRaisesRegex(ValueError, 'weight_variations'):
                merge_job_shards(local, 'tt_3', str(dest))
            self.assertFalse(dest.exists())


if __name__ == '__main__':
    unittest.main()
