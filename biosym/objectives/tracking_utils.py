import numpy as np
import pandas as pd
import jax.numpy as jnp

from biosym.utils import segment_gait_averages
from biosym.utils.segment_gait_cycles import (
    build_half_gait_segments,
    detect_heel_strikes_from_grf,
    read_tracking_objective_files,
)
from biosym.utils.useful_functions import resample_dataframe, rotate_xy


def get_treadmill_speed(settings, kwargs):
    """
    Return the optional treadmill speed used to ramp marker positions.

    Parameters
    ----------
    settings : dict
        Objective settings that may contain ``treadmill_speed``.
    kwargs : dict
        Objective keyword arguments. A ``treadmill_speed`` value here takes
        precedence over ``settings``.

    Returns
    -------
    float | None
        Treadmill speed in m/s, or ``None`` when marker data should be used
        without a treadmill ramp.
    """
    treadmill_speed = kwargs.get("treadmill_speed")
    if treadmill_speed is None:
        treadmill_speed = settings.get("treadmill_speed")
    return None if treadmill_speed is None else float(treadmill_speed)


def get_slope_deg(kwargs):
    """
    Return the optional slope angle from objective kwargs.

    Parameters
    ----------
    kwargs : dict
        Objective keyword arguments. ``slope_deg`` or ``slope`` values here
        enable slope rotation for this objective only.

    Returns
    -------
    float | None
        Slope angle in degrees, or ``None`` when no slope rotation is configured.
    """
    slope_deg = kwargs.get("slope_deg")
    if slope_deg is None:
        slope_deg = kwargs.get("slope")
    return None if slope_deg is None else float(slope_deg)


def get_tracking_duration(settings, kwargs):
    """
    Return a fixed tracking duration when one is configured.

    This is useful for treadmill marker tracking: the synthetic forward ramp
    should match the optimization horizon when duration is fixed, not the
    duration of the full source recording.
    """
    duration = kwargs.get("duration")
    if duration is None:
        duration = kwargs.get("dur")
    if duration is not None:
        return float(duration)

    bounds = settings.get("bounds", {})
    dur_bounds = bounds.get("dur")
    if isinstance(dur_bounds, (int, float)):
        return float(dur_bounds)
    if (
        isinstance(dur_bounds, (list, tuple))
        and len(dur_bounds) == 2
        and float(dur_bounds[0]) == float(dur_bounds[1])
    ):
        return float(dur_bounds[0])
    return None


def get_gait_cycle_kwargs(kwargs):
    """
    Return gait-cycle segmentation keyword arguments shared by tracking loaders.
    """
    return {
        "gait_cycle": kwargs.get("gait_cycle", "full"),
        "grf_channel_right": kwargs.get("grf_channel_right", "ground_force_vy"),
        "grf_channel_left": kwargs.get("grf_channel_left", "1_ground_force_vy"),
    }


def split_mean_var_columns(data, *, mean_regex=None, var_regex=None):
    """
    Split a tracking dataframe into mean and variance dataframes.
    """
    if mean_regex is not None:
        mean_df = data.filter(regex=mean_regex).copy()
    else:
        mean_df = data.filter(like="_mean").copy()

    if var_regex is not None:
        var_df = data.filter(regex=var_regex).copy()
    else:
        var_df = data.filter(like="_var").copy()

    return mean_df, var_df


def validate_tracking_length(mean_df, n_nodes, label):
    """
    Ensure prepared tracking data has one row per collocation node.
    """
    if mean_df.shape[0] != int(n_nodes):
        raise NotImplementedError(
            f"Tracking data length mismatch: objective n_nodes={n_nodes} "
            f"but {label} tracking data has {mean_df.shape[0]} rows."
        )


def rotate_marker_xy_for_slope(trc_data, slope_deg):
    """
    Rotate TRC marker X/Y columns into the slope-aligned frame.

    Parameters
    ----------
    trc_data : pd.DataFrame
        TRC marker dataframe with columns named ``<Marker>_X`` and
        ``<Marker>_Y``.
    slope_deg : float | None
        Slope angle in degrees. A zero or missing slope leaves the dataframe
        unchanged.

    Returns
    -------
    pd.DataFrame
        The input dataframe with marker X/Y columns updated in place.
    """
    if slope_deg is None or slope_deg == 0.0:
        return trc_data

    for col in trc_data.columns:
        if not col.endswith("_X"):
            continue
        base_name = col[:-2]
        col_y = f"{base_name}_Y"
        if col_y not in trc_data.columns:
            continue
        xy = np.column_stack([
            trc_data[col].to_numpy(copy=True),
            trc_data[col_y].to_numpy(copy=True),
        ])
        xy = rotate_xy(xy, angle_deg=-slope_deg, copy=False)
        trc_data[col] = xy[:, 0]
        trc_data[col_y] = xy[:, 1]
    return trc_data


def rotate_grf_xy_for_slope(grf_data, slope_deg):
    """
    Rotate GRF force-vector and center-of-pressure X/Y columns for slope.

    Parameters
    ----------
    grf_data : pd.DataFrame
        Ground reaction force dataframe with OpenSim-style force columns.
    slope_deg : float | None
        Slope angle in degrees. A zero or missing slope leaves the dataframe
        unchanged.

    Returns
    -------
    pd.DataFrame
        The input dataframe with GRF X/Y vector pairs updated in place.
    """
    if slope_deg is None or slope_deg == 0.0:
        return grf_data

    for col in grf_data.columns:
        col_lower = col.lower()
        if col_lower.endswith("vx") or col_lower.endswith("v_x"):
            suffix = col[-3:] if col.endswith("_vx") else col[-4:]
            base = col[:-len(suffix)]
            possible_y = [f"{base}_vy", f"{base}vy", f"{base}_v_y", f"{base}v_y"]
        elif col_lower.endswith("px") or col_lower.endswith("p_x"):
            suffix = col[-3:] if col.endswith("_px") else col[-4:]
            base = col[:-len(suffix)]
            possible_y = [f"{base}_py", f"{base}py", f"{base}_p_y", f"{base}p_y"]
        else:
            continue

        col_y = next((candidate for candidate in possible_y if candidate in grf_data.columns), None)
        if col_y is None:
            continue

        xy = np.column_stack([
            grf_data[col].to_numpy(copy=True),
            grf_data[col_y].to_numpy(copy=True),
        ])
        xy = rotate_xy(xy, angle_deg=-slope_deg, copy=False)
        grf_data[col] = xy[:, 0]
        grf_data[col_y] = xy[:, 1]
    return grf_data


def rotate_ik_xy_for_slope(ik_data, slope_deg):
    """
    Rotate IK translation coordinate X/Y columns for slope.

    Parameters
    ----------
    ik_data : pd.DataFrame
        Inverse-kinematics dataframe with translation coordinate pairs such as
        ``pelvis_tx`` and ``pelvis_ty``.
    slope_deg : float | None
        Slope angle in degrees. A zero or missing slope leaves the dataframe
        unchanged.

    Returns
    -------
    pd.DataFrame
        The input dataframe with translation X/Y columns updated in place.
    """
    if slope_deg is None or slope_deg == 0.0:
        return ik_data

    for col in ik_data.columns:
        col_lower = col.lower()
        if col_lower == "tx":
            col_y = "ty"
        elif col_lower.endswith("_tx"):
            col_y = f"{col[:-3]}_ty"
        else:
            continue

        if col_y not in ik_data.columns:
            continue

        xy = np.column_stack([
            ik_data[col].to_numpy(copy=True),
            ik_data[col_y].to_numpy(copy=True),
        ])
        xy = rotate_xy(xy, angle_deg=-slope_deg, copy=False)
        ik_data[col] = xy[:, 0]
        ik_data[col_y] = xy[:, 1]
    return ik_data


def apply_marker_mean_ramp(marker_data, treadmill_speed, duration, forward_axis="X"):
    """
    Add treadmill displacement to averaged marker mean columns over one gait cycle.

    This operates on normalized gait-cycle data, so the ramp starts at zero at
    the beginning of the extracted cycle rather than at the beginning of the
    full recording.
    """
    if treadmill_speed is None or marker_data is None or duration is None:
        return marker_data

    marker_data = marker_data.copy()
    ramp = np.linspace(0.0, float(treadmill_speed) * float(duration), len(marker_data))
    suffix = f"_{forward_axis.upper()}_mean"
    for col in marker_data.columns:
        if col.endswith(suffix):
            marker_data[col] = marker_data[col].to_numpy(copy=True) + ramp
    return marker_data


def estimate_gait_cycle_duration(
    grf_data,
    gait_cycle="full",
    grf_channel_right="ground_force_vy",
    grf_channel_left="1_ground_force_vy",
):
    """
    Estimate average selected gait-cycle duration from GRF heel-strike segments.
    """
    if grf_data is None or "time" not in {c.lower() for c in grf_data.columns}:
        return None

    time_col = next(c for c in grf_data.columns if c.lower() == "time")
    right_hs = detect_heel_strikes_from_grf(grf_data, channel=grf_channel_right)

    gait_cycle = (gait_cycle or "full").lower()
    if gait_cycle in ("full", "gait_cycle_full"):
        segment_pairs = list(zip(right_hs[:-1], right_hs[1:]))
    elif gait_cycle in ("half", "gait_cycle_half"):
        left_hs = detect_heel_strikes_from_grf(grf_data, channel=grf_channel_left)
        segment_pairs = build_half_gait_segments(right_hs, left_hs)
    else:
        return None

    durations = [
        float(grf_data[time_col].iloc[end] - grf_data[time_col].iloc[start])
        for start, end in segment_pairs
        if end > start
    ]
    if not durations:
        return None
    return float(np.mean(durations))


def set_marker_z_to_zero(trc_data):
    """
    Set marker Z columns to zero, adding missing Z columns for X/Y marker pairs.

    Parameters
    ----------
    trc_data : pd.DataFrame
        TRC marker dataframe.

    Returns
    -------
    pd.DataFrame
        The input dataframe with zero-valued marker Z columns.
    """
    marker_names = []
    marker_axes = {}
    for col in trc_data.columns:
        if not (col.endswith("_X") or col.endswith("_Y") or col.endswith("_Z")):
            continue
        name, ax = col.rsplit("_", 1)
        if name not in marker_axes:
            marker_names.append(name)
            marker_axes[name] = set()
        marker_axes[name].add(ax)

    for name in marker_names:
        if not {"X", "Y"}.issubset(marker_axes[name]):
            continue
        trc_data[f"{name}_Z"] = 0.0
    return trc_data


def preprocess_tracking_data(
    *,
    ik_data=None,
    grf_data=None,
    trc_data=None,
    slope_deg=None,
    force_2d=False,
):
    """
    Apply objective-side transforms before segmentation or resampling.

    Parameters
    ----------
    ik_data, grf_data, trc_data : pd.DataFrame | None
        Optional tracking dataframes to preprocess.
    slope_deg : float | None, default None
        Optional slope angle used to rotate X/Y coordinate pairs.
    force_2d : bool, default False
        If True, marker Z columns are set to zero when TRC data is provided.

    Returns
    -------
    tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]
        Preprocessed ``(ik_data, grf_data, trc_data)``.
    """
    if ik_data is not None:
        ik_data = rotate_ik_xy_for_slope(ik_data.copy(), slope_deg)

    if grf_data is not None:
        grf_data = rotate_grf_xy_for_slope(grf_data.copy(), slope_deg)

    if trc_data is not None:
        trc_data = rotate_marker_xy_for_slope(trc_data.copy(), slope_deg)
        if force_2d:
            trc_data = set_marker_z_to_zero(trc_data)

    return ik_data, grf_data, trc_data


def create_marker_mean_var_data(trc_data):
    """
    Build marker mean and unit-variance columns from resampled TRC data.

    Parameters
    ----------
    trc_data : pd.DataFrame
        Resampled TRC marker dataframe with marker coordinate columns.

    Returns
    -------
    pd.DataFrame
        Dataframe with ``<Marker>_<Axis>_mean`` and ``<Marker>_<Axis>_var``
        columns.
    """
    marker_cols = [
        c for c in trc_data.columns
        if c.endswith("_X") or c.endswith("_Y") or c.endswith("_Z")
    ]
    if not marker_cols:
        raise KeyError("No markers with X/Y/Z columns found in TRC data.")

    markers_mean_df = trc_data[marker_cols].copy()
    markers_mean_df.columns = [f"{c}_mean" for c in marker_cols]

    markers_var_df = markers_mean_df.copy()
    markers_var_df.columns = [
        c.replace("_mean", "_var") for c in markers_mean_df.columns
    ]
    markers_var_df[:] = 1.0

    return pd.concat([markers_mean_df, markers_var_df], axis=1)


def slice_marker_time_window(trc_data, duration=None, start_time=None, time_column="Time"):
    """
    Return a contiguous TRC time window before resampling.

    This is the marker-only fallback for ``segment_gait_cycle`` when no GRF file
    is available for heel-strike detection.
    """
    if duration is None or time_column not in trc_data.columns:
        return trc_data

    if start_time is None:
        start_time = float(trc_data[time_column].iloc[0])
    end_time = float(start_time) + float(duration)
    window = trc_data[
        (trc_data[time_column] >= float(start_time))
        & (trc_data[time_column] <= end_time)
    ].copy()
    if len(window) < 2:
        raise ValueError(
            f"Marker time window [{start_time}, {end_time}] contains fewer than two TRC frames."
        )
    return window


def segment_tracking_data(kwargs, n_nodes, *, ik_data=None, grf_data=None, trc_data=None):
    """
    Segment preprocessed tracking data with shared gait-cycle options.
    """
    return segment_gait_averages(
        grf_file=grf_data,
        ik_file=ik_data,
        trc_file=trc_data,
        n_points=n_nodes,
        **get_gait_cycle_kwargs(kwargs),
    )


def load_marker_tracking_data(
    kwargs,
    n_nodes,
    treadmill_speed,
    slope_deg,
    force_2d=False,
    duration=None,
):
    """
    Load marker tracking data as mean and variance columns.

    Parameters
    ----------
    kwargs : dict
        Objective keyword arguments containing TRC/GRF paths and segmentation
        options.
    n_nodes : int
        Number of output time nodes.
    treadmill_speed : float | None
        Optional treadmill speed used only for forward-axis ramping.
    slope_deg : float | None
        Optional slope angle used to rotate marker coordinates.
    force_2d : bool, default False
        If True, marker Z columns are set to zero before segmentation or
        resampling.

    Returns
    -------
    pd.DataFrame
        Marker tracking dataframe with mean and variance columns.
    """
    segment_gait_cycle = bool(kwargs.get("segment_gait_cycle", False))
    if segment_gait_cycle and kwargs.get("grf_file") is not None:
        _, grf_data, trc_data = read_tracking_objective_files(
            grf_file=kwargs.get("grf_file"),
            trc_file=kwargs.get("trc_file"),
        )
        _, grf_data, trc_data = preprocess_tracking_data(
            grf_data=grf_data,
            trc_data=trc_data,
            slope_deg=slope_deg,
            force_2d=force_2d,
        )
        duration = duration or estimate_gait_cycle_duration(
            grf_data,
            **get_gait_cycle_kwargs(kwargs),
        )
        _, _, gait_marker_pos = segment_tracking_data(
            kwargs,
            n_nodes,
            grf_data=grf_data,
            trc_data=trc_data,
        )
        return apply_marker_mean_ramp(gait_marker_pos, treadmill_speed, duration)

    _, _, trc_data = read_tracking_objective_files(trc_file=kwargs.get("trc_file"))
    if trc_data is None:
        raise ValueError("trc_file must be provided for track_markers.")

    if duration is None and "Time" in trc_data.columns and len(trc_data) > 1:
        duration = float(trc_data["Time"].iloc[-1] - trc_data["Time"].iloc[0])

    if segment_gait_cycle and kwargs.get("grf_file") is None:
        start_time = kwargs.get("marker_start_time", kwargs.get("start_time"))
        trc_data = slice_marker_time_window(trc_data, duration, start_time)

    _, _, trc_data = preprocess_tracking_data(
        trc_data=trc_data,
        slope_deg=slope_deg,
        force_2d=force_2d,
    )
    trc_data = resample_dataframe(
        trc_data,
        n_points=int(n_nodes),
        time_column="Time" if "Time" in trc_data.columns else None,
    )
    marker_data = create_marker_mean_var_data(trc_data)
    return apply_marker_mean_ramp(marker_data, treadmill_speed, duration)


def load_grf_tracking_data(kwargs, n_nodes, slope_deg):
    """
    Load segmented GRF tracking data after objective-side preprocessing.

    Parameters
    ----------
    kwargs : dict
        Objective keyword arguments containing a GRF path and optional gait-cycle
        segmentation settings.
    n_nodes : int
        Number of output time nodes.
    slope_deg : float | None
        Optional slope angle used to rotate GRF vectors and CoP coordinates.

    Returns
    -------
    pd.DataFrame
        Averaged GRF dataframe with mean and variance columns.
    """
    _, grf_data, _ = read_tracking_objective_files(grf_file=kwargs.get("grf_file"))
    _, grf_data, _ = preprocess_tracking_data(grf_data=grf_data, slope_deg=slope_deg)
    _, gait_grfs, _ = segment_tracking_data(
        kwargs,
        n_nodes,
        grf_data=grf_data,
    )
    return gait_grfs


def load_joint_angle_tracking_data(kwargs, n_nodes, slope_deg):
    """
    Load segmented IK tracking data after objective-side preprocessing.

    Parameters
    ----------
    kwargs : dict
        Objective keyword arguments containing IK/GRF paths and optional
        gait-cycle segmentation settings.
    n_nodes : int
        Number of output time nodes.
    slope_deg : float | None
        Optional slope angle used to rotate IK translations and GRFs.

    Returns
    -------
    pd.DataFrame
        Averaged joint-angle dataframe with mean and variance columns.
    """
    ik_data, grf_data, _ = read_tracking_objective_files(
        ik_file=kwargs.get("ik_file"),
        grf_file=kwargs.get("grf_file"),
    )
    ik_data, grf_data, _ = preprocess_tracking_data(
        ik_data=ik_data,
        grf_data=grf_data,
        slope_deg=slope_deg,
    )
    gait_joint_angles, _, _ = segment_tracking_data(
        kwargs,
        n_nodes,
        ik_data=ik_data,
        grf_data=grf_data,
    )
    return gait_joint_angles


def build_marker_axis_arrays(
    markers_mean_df,
    markers_var_df,
    tracked_markers,
    marker_axis_map,
    n_nodes,
    force_2d,
):
    """
    Build packed marker mean, variance, and axis-mask arrays.

    Parameters
    ----------
    markers_mean_df : pd.DataFrame
        Marker mean columns named ``<Marker>_<Axis>_mean``.
    markers_var_df : pd.DataFrame
        Marker variance columns named ``<Marker>_<Axis>_var``.
    tracked_markers : list of str
        Marker base names in model order.
    marker_axis_map : dict[str, set[str]]
        Selected axes for each marker. Missing selected mean columns raise an
        error, while unselected axes are zero-filled and masked out. In 2D mode,
        selected Z axes are zero-filled so the model tracks zero vertical marker
        displacement.
    n_nodes : int
        Number of time nodes in each tracking column.
    force_2d : bool
        If True, all expected Z marker values are set to zero.

    Returns
    -------
    tuple[jax.Array, jax.Array, dict[str, jax.Array]]
        Packed marker means, packed marker variances, and per-axis masks. Packed
        arrays are ordered as ``X | Y | Z`` blocks.
    """
    axes = ("X", "Y", "Z")
    exp_blocks = []
    var_blocks = []
    axis_masks = {}

    for ax in axes:
        exp_cols = []
        var_cols = []
        mask = []
        for marker in tracked_markers:
            selected_axes = marker_axis_map.get(marker, set())
            is_selected = ax in selected_axes
            mask.append(1.0 if is_selected else 0.0)

            if not is_selected or (force_2d and ax == "Z"):
                exp_cols.append(jnp.zeros((n_nodes,)))
                var_cols.append(jnp.ones((n_nodes,)))
                continue

            mean_col = f"{marker}_{ax}_mean"
            if mean_col not in markers_mean_df.columns:
                raise ValueError(
                    f"Tracked marker axis '{marker}_{ax}' is missing from marker tracking data."
                )
            exp_cols.append(jnp.asarray(markers_mean_df[mean_col].to_numpy()))

            var_col = f"{marker}_{ax}_var"
            if var_col in markers_var_df.columns:
                var_cols.append(jnp.asarray(markers_var_df[var_col].to_numpy()))
            else:
                var_cols.append(jnp.ones((n_nodes,)))

        exp_blocks.append(jnp.stack(exp_cols, axis=1))
        var_blocks.append(jnp.stack(var_cols, axis=1))
        axis_masks[ax] = jnp.asarray(mask)

    return (
        jnp.concatenate(exp_blocks, axis=1),
        jnp.concatenate(var_blocks, axis=1),
        axis_masks,
    )
