"""Import shim for the unmodified Bearing-UAV submodule (external/bearinguav).

Bearing-UAV is not an installable package; its modules import each other as `cvphr.*` relative
to the submodule root. This module puts that root on sys.path (unless a `cvphr` package is
already importable, e.g. because a script inserted its own --bearing path first) and re-exports
the upstream symbols the extensions build on. Nothing inside the submodule is modified.
"""
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BEARING_DIR = REPO_ROOT / 'external' / 'bearinguav'

if importlib.util.find_spec('cvphr') is None:
    sys.path.insert(0, str(BEARING_DIR))

from cvphr.models.posaglreg.models import (  # noqa: E402
    PARCASGM_v5a,
    model_kwargs_par_ca_sgm_v5a as BEARING_V5A_KWARGS,   # config of the released checkpoint
)

__all__ = ['BEARING_DIR', 'BEARING_V5A_KWARGS', 'PARCASGM_v5a', 'REPO_ROOT']
