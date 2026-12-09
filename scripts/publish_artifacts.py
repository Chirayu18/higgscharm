#!/usr/bin/env python3
"""Copy-only publication of small artifacts to a NEW versioned EOS directory.

  publish_artifacts.py --dest /eos/user/c/cgupta/HToWW/<new_versioned_dir> \
      --src PATH[=LABEL] ... [--label TEXT] [--max_bytes N] [--exclude GLOB ...] [--dry_run]

Rules: the destination must not exist and must lie under --root (default
/eos/user/c/cgupta/HToWW/); every file is written with exclusive create (never
overwrites); each --src keeps its own relative tree under dest/<LABEL or
basename>/ (so registered fold_i.onnx stay next to meta.yaml); the source is
hashed before and after the copy and the destination is re-read and hashed;
mtimes are preserved; nothing is ever deleted (a failed run leaves its partial
copy and an 'incomplete' manifest for inspection). Symlinks are recorded with
their target and copied as the target's content only when the target is a
regular file. Writes dest/publication_manifest.json and dest/SHA256SUMS
(sha256sum -c compatible, paths relative to dest). CERNBox browse URLs are
derived from the path; access/sharing is NOT tested by this tool.
Python standard library only (runs with plain python3 on lxplus).
"""
import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

CERNBOX = 'https://cernbox.cern.ch/files/spaces'
BLOCK = 1 << 22


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(BLOCK), b''):
            h.update(b)
    return h.hexdigest()


def cernbox(path):
    p = str(path).replace('/eos/home-c/', '/eos/user/c/')
    return CERNBOX + p if p.startswith('/eos/user/') else None


def inventory(sources, excludes):
    items, labels = [], set()
    for spec in sources:
        src, _, label = spec.partition('=')
        src = Path(src).absolute()
        label = label or src.name
        if label in labels or '/' in label or label in ('', '.', '..'):
            raise ValueError(f'Duplicate or invalid label {label!r}')
        labels.add(label)
        if not src.exists() and not src.is_symlink():
            raise FileNotFoundError(src)
        files = [src] if not src.is_dir() else sorted(p for p in src.rglob('*') if not p.is_dir())
        for f in files:
            rel = Path(label) if f == src else Path(label) / f.relative_to(src)
            if any(fnmatch.fnmatch(str(rel), g) or fnmatch.fnmatch(f.name, g) for g in excludes):
                continue
            entry = dict(source=str(f), dest_rel=str(rel), source_label=label)
            if f.is_symlink():
                target = os.path.realpath(f)
                entry['symlink_target'] = target
                if not Path(target).is_file():
                    entry['skipped'] = 'symlink to non-regular file'
                    items.append(entry)
                    continue
            if not f.is_file():
                entry['skipped'] = 'not a regular file'
            else:
                st = f.stat()
                entry.update(size=st.st_size, mtime=dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc)
                             .strftime('%Y-%m-%dT%H:%M:%SZ'), _mtime=st.st_mtime)
            items.append(entry)
    return items


def copy_one(src, dst):
    """Exclusive-create copy; returns sha256 of the bytes written."""
    h = hashlib.sha256()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, 'rb') as fi, open(dst, 'xb') as fo:
        for b in iter(lambda: fi.read(BLOCK), b''):
            h.update(b)
            fo.write(b)
        fo.flush()
        os.fsync(fo.fileno())
    return h.hexdigest()


def publish(sources, dest, root, label='', max_bytes=2 * 1024 ** 3, excludes=(), dry_run=False):
    dest, root = Path(dest).absolute(), Path(root).absolute()
    if root not in dest.parents:
        raise ValueError(f'{dest} is not under {root}')
    if dest.exists():
        raise FileExistsError(f'Refusing to publish into existing {dest}')
    items = inventory(sources, list(excludes))
    total = sum(i.get('size', 0) for i in items if 'skipped' not in i)
    if total > max_bytes:
        raise ValueError(f'{total} bytes exceed --max_bytes {max_bytes}; publish fewer/smaller artifacts')
    for i in items:
        if 'skipped' not in i:
            i['sha256_source_before'] = sha256(i['source'])
    record = dict(schema=1, label=label, created_utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  host=socket.gethostname(), user=os.environ.get('USER'), tool=Path(__file__).name,
                  tool_sha256=sha256(__file__), dest=str(dest), dest_cernbox=cernbox(dest),
                  cernbox_access='derived URL only; access/sharing not tested', total_bytes=total,
                  files=len([i for i in items if 'skipped' not in i]), status='dry_run' if dry_run else 'incomplete',
                  policy='copy only, exclusive create, no overwrite, nothing deleted; historical labels kept')
    if dry_run:
        for i in items:
            i.pop('_mtime', None)
        record['items'] = items
        return record
    dest.mkdir(parents=True)
    mpath = dest / 'publication_manifest.json'
    bad = []
    try:
        for i in items:
            if 'skipped' in i:
                continue
            out = dest / i['dest_rel']
            written = copy_one(i['source'], out)
            os.utime(out, (i['_mtime'], i['_mtime']))
            i['sha256_written'] = written
            i['sha256_dest_reread'] = sha256(out)
            i['sha256_source_after'] = sha256(i['source'])
            i['dest'] = str(out)
            i['cernbox'] = cernbox(out)
            i['verified'] = (i['sha256_source_before'] == written == i['sha256_dest_reread'] == i['sha256_source_after'])
            if not i['verified']:
                bad.append(i['dest_rel'])
        record['status'] = 'verified' if not bad else 'MISMATCH'
        record['mismatched'] = bad
    except BaseException as e:  # keep partial copy and say so
        record['status'] = f'incomplete: {type(e).__name__}: {e}'
        raise
    finally:
        for i in items:
            i.pop('_mtime', None)
        record['items'] = items
        with open(mpath, 'x') as f:
            json.dump(record, f, indent=1)
            f.write('\n')
        with open(dest / 'SHA256SUMS', 'x') as f:
            for i in items:
                if i.get('sha256_dest_reread'):
                    f.write(f'{i["sha256_dest_reread"]}  {i["dest_rel"]}\n')
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', nargs='+', required=True, help='file or directory, optionally PATH=LABEL')
    p.add_argument('--dest', required=True)
    p.add_argument('--root', default='/eos/user/c/cgupta/HToWW/')
    p.add_argument('--label', default='')
    p.add_argument('--max_bytes', type=int, default=2 * 1024 ** 3)
    p.add_argument('--exclude', nargs='*', default=[])
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--manifest_copy', help='also write the manifest here (new file)')
    a = p.parse_args()
    rec = publish(a.src, a.dest, a.root, a.label, a.max_bytes, a.exclude, a.dry_run)
    if a.manifest_copy:
        with open(a.manifest_copy, 'x') as f:
            json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ('status', 'dest', 'dest_cernbox', 'files', 'total_bytes')}, indent=1))
    if rec['status'] not in ('verified', 'dry_run'):
        sys.exit(1)


if __name__ == '__main__':
    main()
