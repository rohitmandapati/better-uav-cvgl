"""Shared helpers: configuration, checksums, provenance."""
import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / 'config.json'
DEFAULT_ROOT = Path('data/Boston_CVGL')
SPLITS = ('dev', 'val', 'test')


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        return json.load(f)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str) + '\n')
    tmp.replace(path)


def git_revision():
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', str(HERE)], cwd=HERE,
                               capture_output=True, text=True, check=True).stdout.strip() != ''
        return {'commit': rev, 'dataset_code_modified': dirty}
    except (OSError, subprocess.CalledProcessError):
        return None


def software_versions():
    import rasterio
    import pyproj
    out = {'python': platform.python_version(), 'gdal': rasterio.__gdal_version__,
           'proj': pyproj.proj_version_str}
    for pkg in ('numpy', 'pandas', 'rasterio', 'pyproj', 'shapely', 'pillow', 'requests'):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out
