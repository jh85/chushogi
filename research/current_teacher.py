"""Resolve the designated AlphaZero teacher for new NNUE experiments by SHA-256."""
import json
from pathlib import Path

from common import sha

RESEARCH = Path(__file__).resolve().parent


def checkpoint():
    record = json.loads((RESEARCH/'models/current-teacher.json').read_text())
    for path in (RESEARCH.parent/record['frozen_path'], Path(record['source_path'])):
        if path.is_file() and sha(path)==record['sha256']:
            return path
    raise FileNotFoundError(f"No verified copy of {record['name']} with SHA-256 {record['sha256']}")


if __name__=='__main__':
    print(checkpoint())
