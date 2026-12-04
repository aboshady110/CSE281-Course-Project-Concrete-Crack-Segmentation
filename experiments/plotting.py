"""Configure a writable temporary Matplotlib cache for headless scripts."""
import os
import tempfile
from pathlib import Path

cache_dir = Path(tempfile.gettempdir()) / "cse281-matplotlib"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(cache_dir)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
