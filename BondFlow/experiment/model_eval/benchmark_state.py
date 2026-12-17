"""Content-addressed, atomic benchmark stage state."""
import hashlib
import json
from pathlib import Path
import os


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(settings, inputs=()):
    h = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode())
    for p in sorted({str(Path(p).resolve()) for p in inputs}):
        h.update(p.encode())
        h.update((file_hash(p) if Path(p).is_file() else 'missing').encode())
    return h.hexdigest()


def cache_valid(path, key):
    try:
        state = json.loads(Path(path).read_text())
        return (state['key'] == key and bool(state['outputs']) and
                all(Path(p).is_file() and file_hash(p) == sha for p, sha in state['outputs'].items()))
    except (OSError, ValueError, KeyError):
        return False


def save_state(path, key, outputs):
    atomic_json(path, {'key': key, 'outputs': {str(Path(p).resolve()): file_hash(p) for p in outputs}})
