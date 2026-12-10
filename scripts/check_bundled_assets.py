#!/usr/bin/env python3
"""Verify bundled HWW runtime bytes without loading pickle or importing ML libraries."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    root = Path(root)
    manifest = json.loads((ROOT / 'docs/HWW_BUNDLED_ASSETS.json').read_text())
    errors = []
    for asset in manifest['assets']:
        path = root / asset['path']
        if not path.is_file():
            errors.append(f"Missing {path}")
            continue
        data = path.read_bytes()
        if len(data) != asset['bytes'] or hashlib.sha256(data).hexdigest() != asset['sha256']:
            errors.append(f"Size/SHA256 mismatch: {path}")
    if errors:
        raise ValueError('\n'.join(errors))
    return len(manifest['assets'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='repository tree to verify')
    args = parser.parse_args()
    try:
        count = check(args.root)
    except ValueError as exc:
        parser.exit(1, str(exc) + '\n')
    print(f'Verified {count} bundled assets: exact size and SHA256')


if __name__ == '__main__':
    main()
