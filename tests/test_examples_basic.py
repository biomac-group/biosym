"""The basic examples that only load and call a model run to the end."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["01_model_loading_and_usage.py", "03_batching_and_model_functions.py"])
def test_example_runs(name, tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg", "BIOSYM_CACHE_DIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, str(ROOT / "examples" / "basic" / name)], cwd=tmp_path, env=env, capture_output=True,
                         text=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
