"""Relative tracking file paths: ``data/tier1/markers.trc`` is found from the working directory (not from the package folder)."""

import numpy as np
import pandas as pd
import pytest

from biosym.utils.segment_gait_cycles import read_tracking_objective_files, resolve_data_path
from biosym.utils.tracking_data import TrackingData
from biosym.utils.useful_functions import write_trc


def _write_markers(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(20)
    df = pd.DataFrame({f"{m}_{a}": 0.1 * t + i for i, (m, a) in enumerate((m, a) for m in ("RASI", "LASI") for a in "XYZ")})
    write_trc(df, str(path))


def test_relative_trc_path_is_found_from_the_working_directory(tmp_path, monkeypatch):
    _write_markers(tmp_path / "data" / "tier1" / "markers.trc")
    monkeypatch.chdir(tmp_path)
    assert resolve_data_path("data/tier1/markers.trc") == (tmp_path / "data" / "tier1" / "markers.trc").resolve()
    _, _, trc = read_tracking_objective_files(trc_file="data/tier1/markers.trc")
    assert {"RASI_X", "LASI_Z"} <= set(trc.columns)
    data = TrackingData.from_config(trc_file="data/tier1/markers.trc")   # what the tracking objective calls
    assert data is not None


def test_data_dir_is_used_when_given_and_only_then(tmp_path, monkeypatch):
    _write_markers(tmp_path / "elsewhere" / "markers.trc")
    monkeypatch.chdir(tmp_path)
    assert resolve_data_path("markers.trc", data_dir=tmp_path / "elsewhere").is_file()
    with pytest.raises(FileNotFoundError):
        resolve_data_path("markers.trc")           # not in the working directory


def test_missing_file_error_names_the_places_searched(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="markers.trc") as err:
        read_tracking_objective_files(trc_file="data/tier1/markers.trc")
    assert str(tmp_path.resolve()) in str(err.value)


def test_absolute_path_and_missing_none(tmp_path):
    _write_markers(tmp_path / "m.trc")
    _, _, trc = read_tracking_objective_files(trc_file=str(tmp_path / "m.trc"))
    assert trc is not None
    assert read_tracking_objective_files() == (None, None, None)
