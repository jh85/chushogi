"""Reproducible run manifests and atomic writes."""
import hashlib
import json
import os
import subprocess
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def manifest(directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f'configuration differs from {path}')
    save(path, config)


def source_digest():
    """Identify local engine and experiment edits even in an uncommitted checkout."""
    digest = hashlib.sha256()
    files = [Path('Makefile'), *Path('src').rglob('*.cpp'), *Path('src').rglob('*.h'),
             *Path('research').glob('*.cpp'), *Path('research').glob('*.py')]
    for path in sorted(files):
        digest.update(str(path).encode() + b'\0' + bytes.fromhex(sha(path)))
    return digest.hexdigest()
