"""Merge one train job's per-chunk slim shards into one parquet per tree before publishing.

The processor writes one parquet per (chunk, shift) into job-local scratch. A job
covers several chunks, so publishing those directly would put ~17 files per chunk
on EOS. Here every leaf directory (<workflow>__train/<era>/<partition>/<category>[/<shift>])
becomes ONE file <partition>.parquet at the same relative path under the real
output location. Per-chunk identity is kept in the `chunks` metadata (chunk, source
file, rows, in row order), so readers still prove per-chunk/shift row coverage
against the job marker. Nothing is published unless every tree merged cleanly.
"""
import json
import os
import shutil
from pathlib import Path

# metadata that legitimately differs between the chunks of one tree
PER_CHUNK_KEYS = ('chunk', 'source_file')


def _metadata(table):
    return {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}


def _concat(tables):
    import pyarrow as pa
    plain = [t.replace_schema_metadata(None) for t in tables]
    try:
        return pa.concat_tables(plain, promote_options='default')
    except TypeError:  # pyarrow < 14
        return pa.concat_tables(plain, promote=True)


def merge_tree(files):
    """(table, metadata) for the shard files of one tree, in deterministic chunk order."""
    import pyarrow.parquet as pq
    shards = []
    for f in files:
        t = pq.read_table(f)
        md = _metadata(t)
        if 'chunk' not in md:
            raise ValueError(f'{f}: slim shard without chunk metadata')
        shards.append((md['chunk'], t, md))
    shards.sort(key=lambda x: x[0])
    chunks = [c for c, _, _ in shards]
    if len(set(chunks)) != len(chunks):
        raise ValueError(f'Duplicate chunk shards in {Path(files[0]).parent}')
    common = {k: v for k, v in shards[0][2].items() if k not in PER_CHUNK_KEYS}
    for _, _, md in shards[1:]:
        other = {k: v for k, v in md.items() if k not in PER_CHUNK_KEYS}
        if other != common:
            diff = sorted(k for k in set(common) | set(other) if common.get(k) != other.get(k))
            raise ValueError(f'{Path(files[0]).parent}: chunk metadata differs in {diff}')
    table = _concat([t for _, t, _ in shards])
    common['chunks'] = json.dumps([dict(chunk=c, source_file=md['source_file'], rows=t.num_rows)
                                   for c, t, md in shards])
    common['chunk'] = 'merged'
    common['source_file'] = 'merged'
    return table.replace_schema_metadata({k.encode(): v.encode() for k, v in common.items()}), common


def merge_job_shards(local_root, partition, location):
    """Merge every leaf directory below local_root and publish to `location` (path or xrootd URL).

    Returns {relative tree directory: rows}. Raises before publishing anything if a
    tree cannot be merged consistently.
    """
    import pyarrow.parquet as pq
    from analysis.utils.parquet_writer import _xrd_copy
    local_root = Path(local_root)
    trees = {}
    for f in sorted(local_root.rglob('*.parquet')):
        trees.setdefault(f.parent, []).append(str(f))
    merged_dir = local_root.parent / (local_root.name + '_merged')
    merged_dir.mkdir(exist_ok=True)
    staged = []
    for i, (directory, files) in enumerate(sorted(trees.items())):
        table, _ = merge_tree(files)
        out = merged_dir / f'{i}.parquet'
        pq.write_table(table, out)
        if pq.ParquetFile(out).metadata.num_rows != table.num_rows:
            raise IOError(f'Merged tree {directory} did not read back')
        staged.append((directory.relative_to(local_root), out, table.num_rows))
    published = {}
    for rel, out, rows in staged:
        name = f'{partition}.parquet'
        if location.startswith('root://'):
            _xrd_copy(str(out), location.rstrip('/') + '/' + '/'.join(rel.parts + (name,)))
        else:
            dest = Path(location) / rel / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(out, dest)
            if os.path.getsize(dest) != os.path.getsize(out):
                raise IOError(f'Incomplete copy {dest}')
        published[str(rel)] = rows
    return published
