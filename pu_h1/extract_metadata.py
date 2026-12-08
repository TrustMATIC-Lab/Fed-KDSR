#!/usr/bin/env python3
"""Safely extract and hash-check the frozen PU profile metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-parent', required=True, help='Parent of new H1_MODERATE80 directory')
    args = parser.parse_args()
    parent = Path(args.output_parent).expanduser().resolve()
    target = parent / 'H1_MODERATE80'
    if target.exists():
        parser.error('Destination exists: %s; choose a new parent directory' % target)
    spec = json.loads((HERE / 'profile_manifest.json').read_text(encoding='utf-8-sig'))
    archive = HERE / 'H1_MODERATE80_metadata.zip'
    if digest(archive.read_bytes()) != spec['archive_sha256']:
        raise RuntimeError('Archive SHA-256 mismatch')
    with zipfile.ZipFile(archive) as z:
        expected = {'H1_MODERATE80/' + n: h for n, h in spec['members_sha256'].items()}
        if set(z.namelist()) != set(expected) or len(z.namelist()) != len(expected):
            raise RuntimeError('Archive member set mismatch')
        for name, sha in expected.items():
            if digest(z.read(name)) != sha:
                raise RuntimeError('Profile member SHA-256 mismatch: ' + name)
        target.mkdir(parents=True, exist_ok=False)
        for name in expected:
            dest = target / name.split('/')[-1]
            with z.open(name) as source, dest.open('xb') as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk: break
                    output.write(chunk)
    print('Profile metadata verified and extracted to', target)


if __name__ == '__main__':
    main()
