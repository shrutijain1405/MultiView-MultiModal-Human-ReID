import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.writing-', delete=False) as f:
            temp = Path(f.name)
            json.dump(data, f, separators=(',', ':'), allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        temp.replace(path)
    finally:
        if temp and temp.exists(): temp.unlink()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def available_memory_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1024**2
    raise RuntimeError('Cannot determine available RAM; refusing unsafe inference')


def require_memory(minimum):
    available = available_memory_gib()
    if available < minimum:
        raise RuntimeError(f'Memory safety gate: {available:.1f} GiB available; {minimum:.1f} GiB required. No other jobs will be stopped.')


def load_config(path):
    c = read_json(path)
    if any('ground_truth' in k or k.startswith('gt_') for k in c):
        raise ValueError('Ground truth belongs in evaluation, not extraction configuration')
    if not 0 < c['overlap_seconds'] < c['minimum_chunk_seconds'] <= c['chunk_seconds']:
        raise ValueError('Require 0 < overlap < minimum chunk <= chunk duration')
    if c['crop_sampling_hz'] <= 0: raise ValueError('Crop rate must be positive')
    return c
