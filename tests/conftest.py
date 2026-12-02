import pathlib
import sys

# The cross-section scripts import each other as flat modules; expose their folders like the scripts do.
_XS = pathlib.Path(__file__).resolve().parents[1] / "workflows" / "geological_cross_sections"
for _path in (_XS, *_XS.iterdir()):
    if _path.is_dir() and _path.name != "__pycache__" and str(_path) not in sys.path:
        sys.path.append(str(_path))
