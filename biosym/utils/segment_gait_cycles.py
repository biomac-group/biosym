import os
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from biosym.utils import read_mot, read_trc

# Source checkout only: its root and its example_data/ folder are the last places searched for a relative file.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_path(file_path, data_dir=None):
    """
    Absolute path of a tracking file.

    ``~`` is expanded and absolute paths are used as they are. A relative path is looked up, in this order, in ``data_dir``
    (if given: then only there), in the current working directory, and, for a source checkout of biosym, in its root and in
    ``example_data/``. The first existing file wins; a missing file raises ``FileNotFoundError`` that lists the places
    searched, so ``data/tier1/markers.trc`` works from the folder the script is run in.
    """
    path = Path(os.path.expanduser(str(file_path)))
    if path.is_absolute():
        return path
    if data_dir is not None:
        bases = [Path(data_dir).resolve()]
    else:
        bases = [Path.cwd(), PROJECT_ROOT, PROJECT_ROOT / "example_data"]
    candidates = [(base / path).resolve() for base in bases]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Tracking file '{file_path}' not found. Relative paths are looked up in the working directory "
        f"({Path.cwd()}) unless 'data_dir' is given. Searched:\n  {searched}"
    )


def read_tracking_objective_files(
    data_dir: str | Path | None = None,
    ik_file: str | Path | pd.DataFrame | None = None,
    grf_file: str | Path | pd.DataFrame | None = None,
    trc_file: str | Path | pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    """
    Load IK (.mot), GRF (.mot) and TRC (.trc).

    Paths can be absolute (including '~') or relative; see `resolve_data_path` (relative to ``data_dir`` if given,
    else to the working directory). A file that does not exist raises ``FileNotFoundError``; a file that is not given
    yields None.

    Can accept either file paths (str/Path) or already-loaded DataFrames.
    If a DataFrame is passed, it is returned as-is without reading from disk.
    """
    def resolve_path(file_path):
        return resolve_data_path(file_path, data_dir)

    # Handle ik_file - can be path or DataFrame
    if ik_file is not None:
        if isinstance(ik_file, pd.DataFrame):
            ik_df = ik_file
        else:
            ik_path = resolve_path(ik_file)
            ik_df = read_mot(str(ik_path))
    else:
        ik_df = None

    # Handle grf_file - can be path or DataFrame
    if grf_file is not None:
        if isinstance(grf_file, pd.DataFrame):
            grf_df = grf_file
        else:
            grf_path = resolve_path(grf_file)
            grf_df = read_mot(str(grf_path), convert_degrees=False)
    else:
        grf_df = None

    # Handle trc_file - can be path or DataFrame
    if trc_file is not None:
        if isinstance(trc_file, pd.DataFrame):
            trc_df = trc_file
        else:
            trc_path = resolve_path(trc_file)
            trc_df = read_trc(str(trc_path))
    else:
        trc_df = None

    return ik_df, grf_df, trc_df

def find_heel_strikes(vgrf, force_threshold=50, min_separation_frames=50):
    """
    Detects heel strikes when the vertical GRF signal crosses a threshold from below.

    Parameters
    ----------
    vgrf : np.ndarray
        Array of vertical ground reaction force values.
    force_threshold : float, default 50
        The force value (in N) that indicates ground contact. A heel strike is
        detected when the signal crosses this value from below.
    min_separation_frames : int, default 50
        The minimum number of frames that must pass between detected heel strikes.
        This prevents false detections from noise or small dips during the
        stance phase. At 100 Hz, 50 frames is 0.5 seconds.

    Returns
    -------
    np.ndarray
        Array of sample indices where heel strikes were detected.
    """
    # Find all points where the force crosses the threshold from below
    above_threshold = vgrf > force_threshold
    # A crossing is where the signal was False at i-1 and True at i
    # np.diff results in 1 for such a crossing. We add 1 to get the index of the True value.
    crossings = np.where(np.diff(above_threshold.astype(int)) == 1)[0] + 1

    if len(crossings) == 0:
        return np.array([])

    # Filter out crossings that are too close together (debouncing)
    validated_hs = [crossings[0]]
    for i in range(1, len(crossings)):
        if (crossings[i] - validated_hs[-1]) >= min_separation_frames:
            validated_hs.append(crossings[i])

    return np.array(validated_hs)

def detect_heel_strikes_from_grf(
    grf_df: pd.DataFrame,
    channel: str = "ground_force_vy",
    force_threshold: float = 50.0,
    min_separation_frames: int = 50,
    ):
    """Return heel strike indices detected on grf_df[channel]."""
    if channel not in grf_df.columns:
        raise KeyError(f"GRF channel '{channel}' not found in GRF dataframe.")
    vgrf = grf_df[channel].values
    return find_heel_strikes(
        vgrf,
        force_threshold=force_threshold,
        min_separation_frames=min_separation_frames
    )


def build_half_gait_segments(right_hs, left_hs):
    """
    Build right-heel-strike to next left-heel-strike segments.

    Parameters
    ----------
    right_hs : array-like of int
        Right heel-strike sample indices, such as a list, tuple, or NumPy array.
    left_hs : array-like of int
        Left heel-strike sample indices, such as a list, tuple, or NumPy array.

    Returns
    -------
    list[tuple[int, int]]
        Ordered ``(right_heel_strike_index, next_left_heel_strike_index)`` pairs
        where the left index occurs after the right index.
    """
    right_hs = np.asarray(right_hs).astype(int)
    left_hs = np.asarray(left_hs).astype(int)

    events = [(int(i), "R") for i in right_hs] + [(int(i), "L") for i in left_hs]
    events.sort(key=lambda x: x[0])

    segments = []
    start_idx = None
    for idx, foot in events:
        if foot == "R":
            start_idx = idx
        elif foot == "L" and start_idx is not None and idx > start_idx:
            segments.append((start_idx, idx))
            start_idx = None

    return segments


def _build_segment_pairs(heel_strike_index, segments=None):
    """
    Build ordered segment boundaries for gait-cycle extraction.

    Parameters
    ----------
    heel_strike_index : array-like of int
        Heel-strike sample indices used to build adjacent full-gait-cycle segments
        when ``segments`` is not provided.
    segments : iterable[tuple[int, int]] | None, default None
        Explicit ``(start, end)`` sample pairs. When provided, these pairs are used
        directly after integer normalization and invalid empty or reversed pairs are
        discarded.

    Returns
    -------
    list[tuple[int, int]]
        Valid ``(start, end)`` sample index pairs.
    """
    if segments is not None:
        segment_pairs = []
        for start, end in segments:
            start = int(start)
            end = int(end)
            if end > start:
                segment_pairs.append((start, end))
        return segment_pairs

    hs = np.asarray(heel_strike_index, dtype=int)
    if hs.size < 2:
        return []

    return [(int(start), int(end)) for start, end in zip(hs[:-1], hs[1:])]

def _create_averaged_gait_joint_angles(
    ik_data: pd.DataFrame,
    heel_strike_index,
    n_points: int = 100,
    interpolate_missing: bool = True,
    segments=None,
) -> pd.DataFrame:
    """
    Extract gait cycles from inverse kinematics data, fill NaNs, interpolate each
    cycle to a fixed length and return per-sample mean/variance for every joint.

    Parameters
    ----------
    ik_data : pd.DataFrame
        Raw inverse kinematics dataframe (columns are joint angle signals).
    heel_strike_index : array-like
        Sample indices of heel strikes delimiting cycles.
    n_points : int, default 100
        Number of samples in the normalized output gait cycle.
    interpolate_missing : bool, default True
        Retained for compatibility. Missing joint angle values are always checked;
        columns with more than 30% NaNs raise an error, and remaining NaNs are
        linearly interpolated with endpoint extension.

    Returns
    -------
    pd.DataFrame
        Columns '<joint>_mean' and '<joint>_var' (length n_points) in a canonical order
        subset matching available joints.
    """

    joint_angles = [
        col
        for col in ik_data.columns
        if any(
            s in col
            for s in (
                "angle_l",
                "flexion_l",
                "angle_r",
                "flexion_r",
                "tilt",
                "tx",
                "ty",
            )
        )
    ]

    n_rows = len(ik_data)
    if n_rows and joint_angles:
        nan_counts = ik_data[joint_angles].isna().sum()
        invalid_cols = nan_counts[nan_counts > 0.3 * n_rows].index.tolist()
        if invalid_cols:
            raise ValueError(
                "Joint angle columns contain more than 30% NaNs: "
                + ", ".join(invalid_cols)
            )
        cols_to_fill = nan_counts[nan_counts > 0].index
        if len(cols_to_fill):
            ik_data[cols_to_fill] = ik_data[cols_to_fill].interpolate(
                method="linear",
                limit_direction="both",
            )

    # Extracts individual gait cycles from raw joint angle data
    joint_angle_cycles = {col: [] for col in joint_angles}
    segment_pairs = _build_segment_pairs(heel_strike_index, segments)
    for col in joint_angles:
        data = ik_data[col].values
        for start, end in segment_pairs:
            joint_angle_cycles[col].append(data[start:end])

    # Interpolates and averages each gait cycle
    n_points = n_points  # Number of samples per normalized gait cycle
    mean_cycles = {}
    var_cycles = {}
    for col in joint_angles:
        cycles = joint_angle_cycles[col]
        interpolated = []
        for cycle in cycles:
            x_old = np.linspace(0, 1, len(cycle))
            x_new = np.linspace(0, 1, n_points)
            interpolated_cycle = np.interp(x_new, x_old, cycle)
            interpolated.append(interpolated_cycle)
        interpolated = np.array(interpolated)
        mean_cycles[col] = np.mean(interpolated, axis=0)
        var_cycles[col] = np.var(interpolated, axis=0)

    # Creates the DataFrame
    data = {}
    for col in joint_angles:
        data[f"{col}_mean"] = mean_cycles[col]
        data[f"{col}_var"] = var_cycles[col]

    data = pd.DataFrame(data)

    # Reorder columns to match model state vector
    column_order = [
        "pelvis_tx_mean",
        "pelvis_tx_var",
        "pelvis_ty_mean",
        "pelvis_ty_var",
        "pelvis_tilt_mean",
        "pelvis_tilt_var",
        "hip_flexion_r_mean",
        "hip_flexion_r_var",
        "knee_angle_r_mean",
        "knee_angle_r_var",
        "ankle_angle_r_mean",
        "ankle_angle_r_var",
        "hip_flexion_l_mean",
        "hip_flexion_l_var",
        "knee_angle_l_mean",
        "knee_angle_l_var",
        "ankle_angle_l_mean",
        "ankle_angle_l_var",
    ]

    valid_order = [col for col in column_order if col in data.columns]
    df = data[valid_order]

    return df


def _create_averaged_gait_forces(
    grf_data: pd.DataFrame,
    heel_strike_index,
    channels=None,
    n_points: int = 100,
    interpolate_missing: bool = True,
    segments=None,
) -> pd.DataFrame:
    """
    Create averaged gait-cycle mean/variance for GRF forces, points (CoP), and torques.

    Parameters
    ----------
    grf_data : pd.DataFrame
        Raw ground reaction force dataframe.
    heel_strike_index : array-like
        Sample indices of heel strikes delimiting cycles.
    channels : list[str] | None, default None
        Channels to include; if None a canonical subset is used (present columns only).
        By default includes all available forces, points, and torques.
    n_points : int, default 100
        Samples per normalized gait cycle.
    interpolate_missing : bool, default True
        If True, linearly interpolate NaNs in each channel (extending ends). Entirely
        NaN channels are zero-filled with a warning.

    Returns
    -------
    pd.DataFrame
        Columns '<channel>_mean' and '<channel>_var' ordered canonically.
        Includes forces (vx/vy/vz), points (px/py/pz), and torques (x/y/z) for both feet.
    """
    # Forces, points, and torques order for output columns. First are left foot, then right foot.
    # Format: Left foot forces, Left foot points, Left foot torques, Right foot forces, Right foot points, Right foot torques
    desired_order = [
        # Left foot (force plate 1) - Forces
        "1_ground_force_vx",
        "1_ground_force_vy",
        "1_ground_force_vz",
        # Left foot (force plate 1) - Points (Center of Pressure)
        "1_ground_force_px",
        "1_ground_force_py",
        "1_ground_force_pz",
        # Left foot (force plate 1) - Torques
        "1_ground_torque_x",
        "1_ground_torque_y",
        "1_ground_torque_z",
        # Right foot (force plate 2) - Forces
        "ground_force_vx",
        "ground_force_vy",
        "ground_force_vz",
        # Right foot (force plate 2) - Points (Center of Pressure)
        "ground_force_px",
        "ground_force_py",
        "ground_force_pz",
        # Right foot (force plate 2) - Torques
        "ground_torque_x",
        "ground_torque_y",
        "ground_torque_z",
    ]

    # If user didn't pass channels, use desired_order but keep only existing columns
    if channels is None:
        channels = [c for c in desired_order if c in grf_data.columns]
    else:
        # keep only columns that exist
        channels = [c for c in channels if c in grf_data.columns]
        # preserve canonical ordering
        channels = [c for c in desired_order if c in channels]

    # Optionally interpolate NaNs in force channels before cycle extraction
    if interpolate_missing:
        for ch in channels:
            if grf_data[ch].isna().any():
                filled = grf_data[ch].interpolate(method="linear", limit_direction="both")
                if filled.isna().any():
                    warnings.warn(
                        f"GRF channel '{ch}' all-NaN; filling with zeros.",
                        RuntimeWarning,
                    )
                    filled = filled.fillna(0.0)
                grf_data[ch] = filled

    # Extract cycles
    force_cycles = {ch: [] for ch in channels}
    segment_pairs = _build_segment_pairs(heel_strike_index, segments)
    for ch in channels:
        data = grf_data[ch].values
        for start, end in segment_pairs:
            if end - start <= 1:
                continue
            force_cycles[ch].append(data[start:end])

    # Interpolate and compute mean/var
    mean_cycles = {}
    var_cycles = {}
    x_new = np.linspace(0, 1, n_points)
    for ch in channels:
        cycles = force_cycles[ch]
        if len(cycles) == 0:
            mean_cycles[ch] = np.zeros(n_points)
            var_cycles[ch] = np.zeros(n_points)
            continue
        interpolated = []
        for cycle in cycles:
            x_old = np.linspace(0, 1, len(cycle))
            interp_cycle = np.interp(x_new, x_old, cycle)
            interpolated.append(interp_cycle)
        interpolated = np.array(interpolated)
        mean_cycles[ch] = np.mean(interpolated, axis=0)
        var_cycles[ch] = np.var(interpolated, axis=0)

    # Build DataFrame with deterministic ordering: <channel>_mean, <channel>_var
    data = {}
    for ch in channels:
        data[f"{ch}_mean"] = mean_cycles[ch]
        data[f"{ch}_var"] = var_cycles[ch]

    df = pd.DataFrame(data)

    ordered_cols = []
    for ch in channels:
        mean_col = f"{ch}_mean"
        var_col = f"{ch}_var"
        if mean_col in df.columns:
            ordered_cols.append(mean_col)
        if var_col in df.columns:
            ordered_cols.append(var_col)
    if ordered_cols:
        df = df[ordered_cols]

    return df


def _create_averaged_gait_cop(
    grf_data: pd.DataFrame,
    heel_strike_index,
    n_points: int = 100,
    interpolate_missing: bool = True,
) -> pd.DataFrame:
    """Create averaged gait-cycle mean/variance for GRF force application points (CoP).

    This targets OpenSim-style columns:
      - 1_ground_force_px/py/pz (force plate 1; typically LEFT)
      - ground_force_px/py/pz   (force plate 2; typically RIGHT)

    The returned dataframe contains '<channel>_mean' and '<channel>_var' columns
    in a canonical order matching other tracking terms.
    """

    desired_order = [
        "1_ground_force_px",
        "1_ground_force_py",
        "1_ground_force_pz",
        "ground_force_px",
        "ground_force_py",
        "ground_force_pz",
    ]
    channels = [c for c in desired_order if c in grf_data.columns]

    if interpolate_missing:
        for ch in channels:
            if grf_data[ch].isna().any():
                filled = grf_data[ch].interpolate(method="linear", limit_direction="both")
                if filled.isna().any():
                    warnings.warn(
                        f"CoP channel '{ch}' all-NaN; filling with zeros.",
                        RuntimeWarning,
                    )
                    filled = filled.fillna(0.0)
                grf_data[ch] = filled

    # Extract cycles
    cop_cycles = {ch: [] for ch in channels}
    for ch in channels:
        data = grf_data[ch].values
        for i in range(len(heel_strike_index) - 1):
            start = heel_strike_index[i]
            end = heel_strike_index[i + 1]
            if end - start <= 1:
                continue
            cop_cycles[ch].append(data[start:end])

    # Interpolate and compute mean/var
    mean_cycles = {}
    var_cycles = {}
    x_new = np.linspace(0, 1, n_points)
    for ch in channels:
        cycles = cop_cycles[ch]
        if len(cycles) == 0:
            mean_cycles[ch] = np.zeros(n_points)
            var_cycles[ch] = np.zeros(n_points)
            continue
        interpolated = []
        for cycle in cycles:
            x_old = np.linspace(0, 1, len(cycle))
            interp_cycle = np.interp(x_new, x_old, cycle)
            interpolated.append(interp_cycle)
        interpolated = np.array(interpolated)
        mean_cycles[ch] = np.mean(interpolated, axis=0)
        var_cycles[ch] = np.var(interpolated, axis=0)

    data = {}
    for ch in channels:
        data[f"{ch}_mean"] = mean_cycles[ch]
        data[f"{ch}_var"] = var_cycles[ch]

    df = pd.DataFrame(data)

    ordered_cols = []
    for ch in channels:
        mean_col = f"{ch}_mean"
        var_col = f"{ch}_var"
        if mean_col in df.columns:
            ordered_cols.append(mean_col)
        if var_col in df.columns:
            ordered_cols.append(var_col)
    if ordered_cols:
        df = df[ordered_cols]

    return df


def _create_averaged_markers(
    trc_data: pd.DataFrame,
    heel_strike_index,
    n_points: int = 100,
    interpolate_missing: bool = True,
    segments=None,
) -> pd.DataFrame:
    """
    Average all markers' Cartesian coordinates over gait cycles.

    Detects markers via columns named '<Marker>_X', '<Marker>_Y', '<Marker>_Z'.
    Returns columns '<Marker>_<Axis>_mean' and '<Marker>_<Axis>_var' for each marker/axis.

    Parameters
    ----------
    trc_data : pd.DataFrame
        TRC dataframe with marker columns named
        '<Marker>_X', '<Marker>_Y', '<Marker>_Z'.
    heel_strike_index : array-like
        Sample indices of heel strikes that delimit gait cycles.
    n_points : int, default 100
        Number of samples per normalized gait cycle output.
    interpolate_missing : bool, default True
        Retained for compatibility. Missing marker axis values are always checked;
        columns with more than 30% NaNs raise an error, and remaining NaNs are
        linearly interpolated with endpoint extension.
    """
    axes = ("X", "Y", "Z")

    # Detect markers present as <name>_(X|Y|Z); preserve first-seen order
    marker_axes = {}
    marker_order = []
    for col in trc_data.columns:
        m = re.match(r"^(?P<name>.+)_(?P<ax>[XYZ])$", col)
        if not m:
            continue
        name = m.group("name")
        ax = m.group("ax")
        if name not in marker_axes:
            marker_axes[name] = set()
            marker_order.append(name)
        marker_axes[name].add(ax)
    markers = [m for m in marker_order if set(axes).issubset(marker_axes[m])]
    if not markers:
        raise KeyError("No markers with X/Y/Z columns found in TRC data.")

    n_rows = len(trc_data)
    marker_cols = [f"{name}_{ax}" for name in markers for ax in axes]
    if n_rows:
        nan_counts = trc_data[marker_cols].isna().sum()
        invalid_cols = nan_counts[nan_counts > 0.3 * n_rows].index.tolist()
        if invalid_cols:
            raise ValueError(
                "Marker columns contain more than 30% NaNs: "
                + ", ".join(invalid_cols)
            )
        cols_to_fill = nan_counts[nan_counts > 0].index
        if len(cols_to_fill):
            trc_data[cols_to_fill] = trc_data[cols_to_fill].interpolate(
                method="linear",
                limit_direction="both",
            )

    # Collect segments per marker/axis between heel strikes
    cycles = {name: {ax: [] for ax in axes} for name in markers}
    segment_pairs = _build_segment_pairs(heel_strike_index, segments)
    for start, end in segment_pairs:
        if end - start <= 1:
            continue
        for name in markers:
            for ax in axes:
                series = trc_data[f"{name}_{ax}"].values
                seg = series[start:end]
                cycles[name][ax].append(seg)


    # Interpolate to n_points and compute mean/var
    x_new = np.linspace(0, 1, n_points)
    out = {}
    for name in markers:
        for ax in axes:
            segs = cycles[name][ax]
            if len(segs) == 0:
                out[f"{name}_{ax}_mean"] = np.zeros(n_points)
                out[f"{name}_{ax}_var"] = np.zeros(n_points)
                continue
            interp_segs = []
            for seg in segs:
                x_old = np.linspace(0, 1, len(seg))
                interp = np.interp(x_new, x_old, seg)
                interp_segs.append(interp)
            arr = np.vstack(interp_segs)
            out[f"{name}_{ax}_mean"] = np.mean(arr, axis=0)
            out[f"{name}_{ax}_var"] = np.var(arr, axis=0)

    # Deterministic column order: by marker order, then X,Y,Z, each mean then var
    ordered_cols = []
    for name in markers:
        for ax in axes:
            mean_c = f"{name}_{ax}_mean"
            var_c = f"{name}_{ax}_var"
            if mean_c in out:
                ordered_cols.append(mean_c)
            if var_c in out:
                ordered_cols.append(var_c)
    return pd.DataFrame({c: out[c] for c in ordered_cols})


def segment_gait_averages(
    grf_file: str | Path | pd.DataFrame | None = None,
    ik_file: str | Path | pd.DataFrame | None = None,
    trc_file: str | Path | pd.DataFrame | None = None,
    n_points: int = 100,
    grf_channel_right: str = "ground_force_vy",
    gait_cycle: str = "full",
    grf_channel_left: str = "1_ground_force_vy",
    interpolate_missing: bool = True
):
    """
    Compute averaged joint angles, GRFs and markers (mean/variance across cycles).

    Parameters
    ----------
    grf_file : str | Path | pd.DataFrame | None
        Path to GRF file or already-loaded GRF DataFrame. Required for heel strike detection.
    ik_file : str | Path | pd.DataFrame | None
        Path to IK file or already-loaded IK DataFrame (optional).
    trc_file : str | Path | pd.DataFrame | None
        Path to TRC file or already-loaded TRC DataFrame (optional).
    n_points : int, default 100
        Samples per normalized gait cycle for each averaged signal.
    grf_channel_right : str, default 'ground_force_vy'
        Right-foot vertical GRF channel used for heel strike detection.
    gait_cycle : {'full','half'}, default 'full'
        'full' uses right heel strike to right heel strike.
        'half' uses right heel strike to the next left heel strike.
    grf_channel_left : str, default '1_ground_force_vy'
        Left-foot vertical GRF channel used for half-cycle segmentation.
    interpolate_missing : bool, default True
        Global default for filling NaNs in angles/forces/markers.

    Returns
    -------
    tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]
        (averaged_joint_angles, averaged_grfs, averaged_markers)
    """
    
    if grf_file is None:
        raise ValueError("`grf_file` must be provided for heel strike detection.")

    ik_df, grf_df, trc_df = read_tracking_objective_files(trc_file=trc_file, grf_file=grf_file, ik_file=ik_file)

    # Heel strikes (only if GRF available)
    if grf_df is None:
        raise ValueError("GRF data is required to detect heel strikes for gait segmentation.")

    right_hs = detect_heel_strikes_from_grf(
        grf_df,
        channel=grf_channel_right,
        force_threshold=50.0,
        min_separation_frames=50,
    )

    gait_cycle = (gait_cycle or "full").lower()
    if gait_cycle in ("full", "gait_cycle_full"):
        hs_idx = right_hs
        segments = None
    elif gait_cycle in ("half", "gait_cycle_half"):
        left_hs = detect_heel_strikes_from_grf(
            grf_df,
            channel=grf_channel_left,
            force_threshold=50.0,
            min_separation_frames=50,
        )
        segments = build_half_gait_segments(right_hs, left_hs)
        if not segments:
            raise ValueError("No half-gait segments found (right HS to next left HS).")
        hs_idx = right_hs
    else:
        raise ValueError("gait_cycle must be 'full' or 'half'.")

    gait_avg_joint_angles = None
    gait_avg_grfs = None
    gait_avg_markers = None

    if ik_df is not None:
        gait_avg_joint_angles = _create_averaged_gait_joint_angles(
            ik_df,
            hs_idx,
            n_points=n_points,
            interpolate_missing=interpolate_missing,
            segments=segments,
        )

    if grf_df is not None:
        gait_avg_grfs = _create_averaged_gait_forces(
            grf_df,
            hs_idx,
            n_points=n_points,
            interpolate_missing=interpolate_missing,
            segments=segments,
        )

    if trc_df is not None:
        gait_avg_markers = _create_averaged_markers(
            trc_df,
            hs_idx,
            n_points=n_points,
            interpolate_missing=interpolate_missing,
            segments=segments,
        )

    return gait_avg_joint_angles, gait_avg_grfs, gait_avg_markers




