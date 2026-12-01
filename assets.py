"""Read the paper's six companion archives from the local checkout."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'evidence'
PART_BYTES = 48 * 1024**2
BLOCK_BYTES = 1024**2


def catalog():
    data = json.loads((ROOT / 'ASSET_CATALOG.json').read_text(encoding='utf-8'))
    return {entry['release_filename']: entry for entry in data['files']
            if entry.get('bytes_reused_unchanged')}


def checked_stream(paths, entry, output=None):
    digest = hashlib.sha256()
    size = 0
    for path in paths:
        with path.open('rb') as stream:
            while block := stream.read(BLOCK_BYTES):
                digest.update(block)
                size += len(block)
                if output is not None:
                    output.write(block)
    if size != entry['bytes'] or digest.hexdigest() != entry['sha256']:
        raise ValueError(f"Unexpected size or SHA-256 for {entry['release_filename']}")


def parts(entry):
    name = entry['release_filename']
    count = (entry['bytes'] + PART_BYTES - 1) // PART_BYTES
    if count == 1:
        return [EVIDENCE / name]
    return [EVIDENCE / f'{name}.part{i:02d}' for i in range(1, count + 1)]


def materialize(filename: str, dest_dir: Path) -> Path:
    entry = catalog()[filename]
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if target.exists():
        checked_stream([target], entry)
        return target

    with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open('wb') as stream:
            checked_stream(parts(entry), entry, stream)
        try:
            os.link(temp, target)
        except FileExistsError:
            checked_stream([target], entry)
    finally:
        temp.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list', action='store_true', help='list archive names and sizes in bytes')
    mode.add_argument('--check', action='store_true', help='verify sizes and SHA-256 without writing files')
    mode.add_argument('--dest', type=Path, help='write verified archives to this directory')
    parser.add_argument('names', metavar='ARCHIVE', nargs='*', help='default: all six archives')
    args = parser.parse_args()
    entries = catalog()
    for name in args.names or entries:
        if name not in entries:
            parser.error(f'unknown archive {name!r}; see --list')
        entry = entries[name]
        if args.list:
            print(f"{name}\t{entry['bytes']}")
        elif args.check:
            checked_stream(parts(entry), entry)
            print(f'{name}: SHA-256 verified')
        else:
            print(materialize(name, args.dest))


if __name__ == '__main__':
    main()
