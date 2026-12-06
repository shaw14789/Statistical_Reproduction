import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path('assets/Llama-2-7b-hf')
OUTPUTS = Path('assets/multi_w_outputs')
CONDITIONS = ['standard_u', 'old_m_topk12', 'old_w_topk12', 'new_m_mass090', 'new_w_mass090']


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    path = Path(path)
    if path.exists():
        with path.open() as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def code_hashes():
    paths = [path for path in sorted((ROOT / 'code').rglob('*'))
             if path.is_file() and path.suffix in {'.py', '.pyx', '.c', '.sh', '.so'}]
    paths.append(ROOT / 'reproduce_expedit_transfer.py')
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def verify_lock():
    lock = load(ROOT / 'PROTOCOL_LOCKED.json')
    assert lock['status'] == 'locked'
    for name, digest in lock['code_hashes'].items():
        assert sha256(ROOT / name) == digest, f'Locked code changed: {name}'
    assert sha256(ROOT / 'data/prompts.json') == lock['dataset_sha256']
    assert sha256(ROOT / 'data/RNG_MAPPING.csv') == lock['rng_sha256']
    assert load(ROOT / 'audits/implementation.json')['passed']
    return lock
