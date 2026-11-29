import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('FE240_ROOT', str(ROOT / 'data/FE240'))).expanduser().resolve()
OUTPUT = Path(os.environ.get('OUTPUT_DIR', str(ROOT / 'output'))).expanduser().resolve()
COESOT_DATA = Path(os.environ.get("COESOT_ROOT", str(ROOT / "data/COESOT"))).expanduser().resolve()
