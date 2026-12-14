"""Portable paths and target configurations from the archived experiment."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'assets'


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


GROUPS = read(ASSETS/'groups.json')
MODELS = read(ASSETS/'models.json')
PAPER = {
    'cnn': ['densenet121','convnext_tiny','mobilenet_v2'],
    'transformer': ['swin_tiny_patch4_window7_224','cait_s24_224','crossvit_15_240'],
    'clip': ['clip_rn50','siglip','openclip_h14'],
    'mllm': ['qwen3_5_9b','internvl3_8b','blip2_flan_t5_xl'],
    'defense': GROUPS['EnsembleAdv'],
}
FAMILIES = {k: g for g, keys in GROUPS.items() for k in keys}


def check_hash(path, expected):
    sha = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024**2), b''):
            sha.update(block)
    if sha.hexdigest() != expected:
        raise ValueError(f'File differs from the experiment checkpoint: {Path(path).name}')


def local_weights(path):
    if not path:
        return {}
    path = Path(path).expanduser().resolve()
    result = {}
    for name, value in read(path).items():
        if name not in MODELS:
            raise ValueError(f'Unknown model in weight configuration: {name}')
        if value:
            result[name] = (path.parent / Path(value).expanduser()).resolve()
    return result


def resolve(name, weights=None):
    meta = dict(MODELS[name])
    path = (weights or {}).get(name)
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'{name}: {path}')
        if 'files' in meta:
            if not path.is_dir():
                raise ValueError(f'{name} needs a model directory')
            for file, expected in meta['files'].items():
                if file.endswith(('.safetensors', '.bin', '.json', '.model', '.txt')):
                    check_hash(path/file, expected)
        elif meta.get('checkpoint_sha256'):
            check_hash(path, meta['checkpoint_sha256'])
        path = str(path)
    elif name in GROUPS['CLIP'] and name!='siglip':
        path = meta['pretrained']
    elif name in GROUPS['MLLM'] or name=='siglip':
        raise FileNotFoundError(f'{name} needs a local model folder. See evaluation/weights.example.json.')
    meta.update(path=path, status='READY')
    return meta
