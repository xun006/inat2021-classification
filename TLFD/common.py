"""Output confinement, immutable manifests and content identity."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def output_path(path) -> Path:
    p = Path(path).resolve()
    if ROOT not in p.parents:
        raise ValueError(f'All generated artifacts must be below {ROOT}: {p}')
    return p


def new_directory(path) -> Path:
    p = output_path(path)
    p.mkdir(parents=True, exist_ok=False)
    return p


def write_json(path, value):
    p = output_path(path)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def config(path):
    path = Path(path).resolve()
    cfg = read_json(path)
    if cfg.get('legacy_prototype_config'):
        cfg['legacy_prototype_config'] = str((path.parent/cfg['legacy_prototype_config']).resolve())
    for k in ('checkpoint', 'classifier_config', 'class_map', 'pretrained', 'data_root', 'output_root'):
        p = Path(cfg[k])
        cfg[k] = str((path.parent/p).resolve() if not p.is_absolute() else p.resolve())
    output_path(cfg['output_root'])
    return cfg


def verify_files(directory, manifest):
    for name, expected in manifest['files'].items():
        if sha256(Path(directory)/name) != expected:
            raise ValueError(f'Artifact checksum mismatch: {directory}/{name}')
