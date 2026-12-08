"""Shared storage and preprocessing for experimental tracking data."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from biosym.utils.segment_gait_cycles import (
    build_half_gait_segments,
    detect_heel_strikes_from_grf,
    read_tracking_objective_files,
)
from biosym.utils.useful_functions import rotation_matrix_xyz

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_AXIS_DIRECTIONS = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}

DEFAULT_ANGLE_ALIASES = {
    f"{joint}_{side}": f"{channel}_{side}"
    for joint, channel in (("hip", "hip_flexion"), ("knee", "knee_angle"), ("ankle", "ankle_angle"))
    for side in ("r", "l")
}


class TrackingData:
    """Store scalar experimental signals in a common variables table."""

    FORCE_THRESHOLD = 50.0
    MIN_SEPARATION_FRAMES = 50
    VARIABLE_COLUMNS = (
        "type",
        "name", # base id (e.g CLAV, ground_force_vy, hip_flexion_r)
        "mean",
        "var",
        "unit",
        "segment",
        "position",
        "direction",
        "source_name", # full channel name (e.g. CLAV_X, ground_force_vy, hip_flexion_r)
    )

    def __init__(
        self,
        variables: pd.DataFrame,
        *,
        trc_data: pd.DataFrame | None = None,
        grf_data: pd.DataFrame | None = None,
        ik_data: pd.DataFrame | None = None,
        segment_gait_cycle: bool = False,
        gait_cycle: str = "full",
        grf_channel_right: str = "ground_force_vy",
        grf_channel_left: str = "1_ground_force_vy",
        slope_deg: float | None = None,
        marker_frame: str = "global",
        grf_frame: str = "global",
        ik_frame: str = "global",
        treadmill_speed: float | None = None,
        grf_angle_deg: float | None = None,
    ):
        self.variables = variables.loc[:, self.VARIABLE_COLUMNS].reset_index(drop=True)
        self._trc_data = trc_data
        self._grf_data = grf_data
        self._ik_data = ik_data
        self.segment_gait_cycle = bool(segment_gait_cycle)
        self.gait_cycle = str(gait_cycle or "full").lower()
        self.grf_channel_right = str(grf_channel_right)
        self.grf_channel_left = str(grf_channel_left)
        self.slope_deg = None if slope_deg is None else float(slope_deg)
        self.marker_frame = self._validate_source_frame(marker_frame, "marker_frame")
        self.grf_frame = self._validate_source_frame(grf_frame, "grf_frame")
        self.ik_frame = self._validate_source_frame(ik_frame, "ik_frame")
        self.treadmill_speed = None if treadmill_speed is None else float(treadmill_speed)
        self.grf_angle_deg = None if grf_angle_deg is None else float(grf_angle_deg)
        self.cycle_segments: list[tuple[int, int]] = []
        self.cycle_duration: float | None = None
        self.trial_duration: float | None = None

    @classmethod
    def from_config(
        cls,
        *,
        trc_file: str | Path | pd.DataFrame | None = None,
        grf_file: str | Path | pd.DataFrame | None = None,
        ik_file: str | Path | pd.DataFrame | None = None,
        segment_gait_cycle: bool = False,
        gait_cycle: str = "full",
        grf_channel_right: str = "ground_force_vy",
        grf_channel_left: str = "1_ground_force_vy",
        slope_deg: float | None = None,
        marker_frame: str = "global",
        grf_frame: str = "global",
        ik_frame: str = "global",
        treadmill_speed: float | None = None,
    ) -> TrackingData:
        """
        Load marker, GRF, and IK files into a shared scalar-signal table.

        Parameters
        ----------
        trc_file : str, pathlib.Path, pandas.DataFrame, or None
            Marker trajectory source.
        grf_file : str, pathlib.Path, pandas.DataFrame, or None
            Ground-reaction-force source.
        ik_file : str, pathlib.Path, pandas.DataFrame, or None
            Inverse-kinematics trajectory source. Angular values are stored in
            radians; MOT files declared in degrees are converted by the reader.
        segment_gait_cycle : bool, default False
            Whether preprocessing should average detected gait cycles.
        gait_cycle : {'full', 'half'}, default 'full'
            Cycle definition used during segmentation.
        grf_channel_right, grf_channel_left : str
            Vertical-force channels that identify right and left force naming.
        slope_deg : float or None, default None
            Physical ground slope in degrees. The internal model frame is
            slope-aligned.
        marker_frame, grf_frame, ik_frame : {'global', 'slope_aligned'}
            Coordinate frames of the input sources. Global marker positions,
            GRF vectors, and IK translations are converted once into the
            slope-aligned model frame.
        treadmill_speed : float or None, default None
            Optional forward marker ramp in metres per second.

        Returns
        -------
        TrackingData
            Raw tracking data ready for extraction or preprocessing.
        """
        ik_data, grf_data, trc_data = read_tracking_objective_files(
            trc_file=trc_file,
            grf_file=grf_file,
            ik_file=ik_file,
        )
        if trc_data is None and grf_data is None and ik_data is None:
            raise ValueError("TrackingData requires at least one TRC, GRF, or IK source.")

        rows = []
        if trc_data is not None:
            marker_unit = str(trc_data.attrs.get("units", "m"))
            for column in trc_data.columns:
                if not column.endswith(("_X", "_Y", "_Z")):
                    continue
                name, axis = column.rsplit("_", 1)
                values = trc_data[column].to_numpy(dtype=float, copy=True)
                rows.append(cls._row("marker", name, column, axis, values, marker_unit))
            time_col = cls._time_column(trc_data)
            if time_col is not None:
                rows.append(
                    cls._time_row(
                        "marker_time",
                        trc_data[time_col].to_numpy(dtype=float, copy=True),
                    )
                )

        if grf_data is not None:
            for column in grf_data.columns:
                axis = cls._grf_axis(column)
                if axis is None:
                    continue
                values = grf_data[column].to_numpy(dtype=float, copy=True)
                rows.append(cls._row("GRF", column, column, axis, values, "N"))
            time_col = cls._time_column(grf_data)
            if time_col is not None:
                rows.append(
                    cls._time_row(
                        "grf_time",
                        grf_data[time_col].to_numpy(dtype=float, copy=True),
                    )
                )

        if ik_data is not None:
            time_col = cls._time_column(ik_data)
            for column in ik_data.columns:
                if column == time_col or column.lower() == "frame":
                    continue
                values = ik_data[column].to_numpy(dtype=float, copy=True)
                unit = "m" if column.lower().endswith(("_tx", "_ty", "_tz")) else "rad"
                rows.append(cls._row("angle", column, column, None, values, unit))
            if time_col is not None:
                rows.append(
                    cls._time_row(
                        "ik_time",
                        ik_data[time_col].to_numpy(dtype=float, copy=True),
                    )
                )

        variables = pd.DataFrame(rows, columns=cls.VARIABLE_COLUMNS)
        return cls(
            variables,
            trc_data=trc_data.copy() if trc_data is not None else None,
            grf_data=grf_data.copy() if grf_data is not None else None,
            ik_data=ik_data.copy() if ik_data is not None else None,
            segment_gait_cycle=segment_gait_cycle,
            gait_cycle=gait_cycle,
            grf_channel_right=grf_channel_right,
            grf_channel_left=grf_channel_left,
            slope_deg=slope_deg,
            marker_frame=marker_frame,
            grf_frame=grf_frame,
            ik_frame=ik_frame,
            treadmill_speed=treadmill_speed,
            grf_angle_deg=cls._infer_grf_angle_deg(grf_data),
        )

    @staticmethod
    def _row(data_type, name, source_name, axis, values, unit):
        return {
            "type": data_type,
            "name": name,
            "mean": values,
            "var": np.zeros_like(values),
            "unit": unit,
            "segment": None,
            "position": None,
            "direction": None if axis is None else _AXIS_DIRECTIONS[axis],
            "source_name": source_name,
        }

    @staticmethod
    def _time_row(name, values):
        return {
            "type": "time",
            "name": name,
            "mean": values,
            "var": np.zeros_like(values),
            "unit": "s",
            "segment": None,
            "position": None,
            "direction": None,
            "source_name": name,
        }

    @staticmethod
    def _time_column(data):
        return next((column for column in data.columns if column.lower() == "time"), None)

    @staticmethod
    def _validate_source_frame(value, label):
        frame = str(value).lower()
        if frame not in ("global", "slope_aligned"):
            raise ValueError(f"{label} must be 'global' or 'slope_aligned'.")
        return frame

    @staticmethod
    def _grf_axis(column):
        lower = column.lower()
        if lower.endswith("_vx"):
            return "X"
        if lower.endswith("_vy"):
            return "Y"
        if lower.endswith("_vz"):
            return "Z"
        return None

    @classmethod
    def _infer_grf_angle_deg(cls, grf_data):
        """Infer slope angle from mean horizontal and vertical GRFs."""
        if grf_data is None:
            return None
        x_columns = [c for c in grf_data if cls._grf_axis(c) == "X"]
        y_columns = [c for c in grf_data if cls._grf_axis(c) == "Y"]
        if not x_columns or not y_columns:
            return None

        mean_fx = grf_data[x_columns].sum(axis=1, min_count=1).mean()
        mean_fy = grf_data[y_columns].sum(axis=1, min_count=1).mean()
        if not np.isfinite(mean_fx) or not np.isfinite(mean_fy):
            return None
        if np.isclose(mean_fx, 0.0) and np.isclose(mean_fy, 0.0):
            return None
        return float(np.rad2deg(np.arctan2(mean_fx, mean_fy)))

    @property
    def n_variables(self) -> int:
        """Return the number of scalar variable rows."""
        return len(self.variables)

    @property
    def n_samples(self) -> int:
        """Return the first trajectory length, warning when lengths differ."""
        lengths = [len(value) for value in self.variables["mean"]] # collects the sample count of every stored signal
        if not lengths:
            return 0
        if len(set(lengths)) > 1:
            warnings.warn(
                "TrackingData contains signals with different sample counts.",
                RuntimeWarning,
                stacklevel=2,
            )
        return lengths[0]

    def resolve_angle_names(
        self, coordinates: Sequence[str], angle_mapping: Mapping[str, str] | None = None
    ) -> list[str]:
        """Resolve model coordinates to experimental IK channel names.

        Parameters
        ----------
        coordinates : sequence of str
            Model coordinate names, with or without the ``q_`` prefix.
        angle_mapping : dict of str to str or None
            Explicit coordinate-to-channel overrides. Exact channel names take
            precedence over the default hip, knee, and ankle aliases.

        Returns
        -------
        list of str
            Channel names in coordinate order. Missing channels retain their
            resolved names so callers can require or omit their measurements.
        """
        available = set(self.variables.loc[self.variables["type"] == "angle", "name"])
        overrides = {str(name).removeprefix("q_"): str(source) for name, source in (angle_mapping or {}).items()}
        names = [str(name).removeprefix("q_") for name in coordinates]
        return [
            overrides.get(name, name if name in available else DEFAULT_ANGLE_ALIASES.get(name, name)) for name in names
        ]

    def extract_data(self, data_type: str, names=None) -> TrackingData:
        """
        Return an independent subset matching a type and ordered names.

        Parameters
        ----------
        data_type : str
            Variable family, currently ``marker``, ``GRF``, or ``time``.
        names : sequence of str or None, default None
            Names to retain in the requested order. All matching rows are kept
            when omitted.

        Returns
        -------
        TrackingData
            Deep copy containing only selected rows.
        """
        matching = self.variables[self.variables["type"] == data_type]
        if names is not None:
            names = [str(name) for name in names]
            available = set(matching["name"])
            missing = [name for name in names if name not in available]
            if missing:
                raise ValueError(f"Selected {data_type} variables are missing from tracking data: {missing}")
            pieces = [matching[matching["name"] == name] for name in names]
            matching = pd.concat(pieces, ignore_index=True) if pieces else matching.iloc[0:0]

        copied = matching.copy(deep=True)
        for column in ("mean", "var"):
            copied[column] = copied[column].map(lambda value: np.array(value, copy=True))
        result = TrackingData(
            copied,
            segment_gait_cycle=self.segment_gait_cycle,
            gait_cycle=self.gait_cycle,
            grf_channel_right=self.grf_channel_right,
            grf_channel_left=self.grf_channel_left,
            slope_deg=self.slope_deg,
            marker_frame=self.marker_frame,
            grf_frame=self.grf_frame,
            ik_frame=self.ik_frame,
            treadmill_speed=self.treadmill_speed,
            grf_angle_deg=self.grf_angle_deg,
        )
        result.cycle_segments = list(self.cycle_segments)
        result.cycle_duration = self.cycle_duration
        result.trial_duration = self.trial_duration
        return result

    def preprocess(self, n_nodes: int) -> TrackingData:
        """
        Return gait-normalized mean and variance trajectories.

        Parameters
        ----------
        n_nodes : int
            Number of samples in every processed trajectory.

        Returns
        -------
        TrackingData
            New processed container; the source object remains unchanged.
        """
        n_nodes = int(n_nodes)
        if n_nodes <= 0:
            raise ValueError("n_nodes must be positive.")

        trc_data = self._prepare_data(self._trc_data, "marker")
        grf_data = self._prepare_data(self._grf_data, "GRF")
        ik_data = self._prepare_data(self._ik_data, "angle")
        segment_pairs = self._segment_pairs(grf_data) if self.segment_gait_cycle else []

        rows = []
        if trc_data is not None:
            marker_segments = self._segments_for_source(trc_data, grf_data, segment_pairs)
            rows.extend(
                self._aggregate_columns(
                    marker_segments,
                    [c for c in trc_data if c.endswith(("_X", "_Y", "_Z"))],
                    "marker",
                    n_nodes,
                    str(trc_data.attrs.get("units", "m")),
                )
            )

        if grf_data is not None:
            grf_segments = self._segments_for_source(grf_data, grf_data, segment_pairs)
            rows.extend(
                self._aggregate_columns(
                    grf_segments,
                    [c for c in grf_data if self._grf_axis(c) is not None],
                    "GRF",
                    n_nodes,
                    "N",
                )
            )

        if ik_data is not None:
            angle_segments = self._segments_for_source(ik_data, grf_data, segment_pairs)
            time_column = self._time_column(ik_data)
            angle_columns = [
                c for c in ik_data if c != time_column and c.lower() != "frame"
            ]
            for column in angle_columns:
                unit = "m" if column.lower().endswith(("_tx", "_ty", "_tz")) else "rad"
                rows.extend(
                    self._aggregate_columns(
                        angle_segments,
                        [column],
                        "angle",
                        n_nodes,
                        unit,
                    )
                )

        cycle_duration = None
        if self.segment_gait_cycle and segment_pairs:
            cycle_duration = self._cycle_duration(grf_data, segment_pairs)

        trial_duration = cycle_duration
        trial_source = trc_data if trc_data is not None else ik_data
        if trial_source is None:
            trial_source = grf_data
        if trial_duration is None and trial_source is not None:
            time_column = self._time_column(trial_source)
            if time_column is not None and len(trial_source) > 1:
                trial_duration = float(
                    trial_source[time_column].iloc[-1]
                    - trial_source[time_column].iloc[0]
                )
        if self.treadmill_speed is not None and trial_duration is not None:
            ramp = np.linspace(0.0, self.treadmill_speed * trial_duration, n_nodes)
            for row in rows:
                if row["type"] == "marker" and row["direction"] == _AXIS_DIRECTIONS["X"]:
                    row["mean"] = row["mean"] + ramp

        if cycle_duration is not None:
            rows.append(self._time_row("time", np.linspace(0.0, cycle_duration, n_nodes)))

        result = TrackingData(
            pd.DataFrame(rows, columns=self.VARIABLE_COLUMNS),
            segment_gait_cycle=self.segment_gait_cycle,
            gait_cycle=self.gait_cycle,
            grf_channel_right=self.grf_channel_right,
            grf_channel_left=self.grf_channel_left,
            slope_deg=self.slope_deg,
            marker_frame=self.marker_frame,
            grf_frame=self.grf_frame,
            ik_frame=self.ik_frame,
            treadmill_speed=self.treadmill_speed,
            grf_angle_deg=self.grf_angle_deg,
        )
        result.cycle_segments = list(segment_pairs)
        result.cycle_duration = cycle_duration
        result.trial_duration = trial_duration
        return result

    def model_grf_indices(self, selected_names, model_names) -> tuple[int, ...]:
        """Map experimental GRF channels to single model force indices.

        Parameters
        ----------
        selected_names : sequence of str
            Experimental force-vector channel names.
        model_names : sequence of str
            Model external-force component names.

        Returns
        -------
        tuple of int
            One index per selected channel, in selection order.

        Raises
        ------
        ValueError
            If a channel has no unique matching model force.
        """
        return tuple(group[0] for group in self.model_grf_groups(selected_names, model_names))

    def model_grf_groups(self, selected_names, model_names, foot_bodies=None) -> tuple[tuple[int, ...], ...]:
        """Map experimental GRF channels to model force component groups.

        Parameters
        ----------
        selected_names : sequence of str
            Experimental force-vector channel names.
        model_names : sequence of str
            Model external-force component names.
        foot_bodies : sequence of str or None
            Explicit model body names to sum for each side. Each must end in
            ``_r`` or ``_l``. If omitted, require a unique match for each side.

        Returns
        -------
        tuple of tuple of int
            Model indices for each selected channel, in selection order.

        Raises
        ------
        ValueError
            If a channel or selected body lacks a unique matching component.
        """
        bodies = None if foot_bodies is None else [str(body).lower() for body in foot_bodies]
        if bodies is not None and (
            not bodies
            or len(set(bodies)) != len(bodies)
            or any(not body.endswith(("_r", "_l")) for body in bodies)
        ):
            raise ValueError("foot_bodies must contain distinct body names ending in '_r' or '_l'.")
        model_names_lower = [str(name).lower() for name in model_names]
        groups = []
        for channel in selected_names:
            axis = self._grf_axis(channel)
            if axis is None:
                raise ValueError(f"Selected GRF channel is not a force vector: {channel}")
            if self._same_grf_family(channel, self.grf_channel_left):
                side = "l"
            elif self._same_grf_family(channel, self.grf_channel_right):
                side = "r"
            else:
                raise ValueError(
                    f"Cannot infer the foot for GRF channel '{channel}' from "
                    f"'{self.grf_channel_left}' and '{self.grf_channel_right}'."
                )
            if bodies is None:
                candidates = [i for i, name in enumerate(model_names_lower) if name.endswith(f"_{side}_{axis.lower()}")]
                if len(candidates) != 1:
                    raise ValueError(
                        f"GRF channel '{channel}' requires exactly one model force ending "
                        f"in '_{side}_{axis.lower()}', found {len(candidates)}."
                    )
            else:
                selected_bodies = [body for body in bodies if body.endswith(f"_{side}")]
                if not selected_bodies:
                    raise ValueError(f"foot_bodies has no body for GRF channel '{channel}'.")
                candidates = []
                for body in selected_bodies:
                    force_name = f"f_{body}_{axis.lower()}"
                    matches = [i for i, name in enumerate(model_names_lower) if name == force_name]
                    if len(matches) != 1:
                        raise ValueError(
                            f"Foot body '{body}' requires exactly one model force "
                            f"'{force_name}', found {len(matches)}."
                        )
                    candidates.append(matches[0])
            groups.append(tuple(candidates))
        return tuple(groups)

    @staticmethod
    def _same_grf_family(channel, reference):
        return channel[:-1].lower() == reference[:-1].lower()

    def _segment_pairs(self, grf_data):
        if grf_data is None:
            raise ValueError("GRF data is required for gait-cycle segmentation.")
        right = detect_heel_strikes_from_grf(
            grf_data,
            channel=self.grf_channel_right,
            force_threshold=self.FORCE_THRESHOLD,
            min_separation_frames=self.MIN_SEPARATION_FRAMES,
        )
        if self.gait_cycle in ("full", "gait_cycle_full"):
            pairs = [(int(a), int(b)) for a, b in zip(right[:-1], right[1:])]
        elif self.gait_cycle in ("half", "gait_cycle_half"):
            left = detect_heel_strikes_from_grf(
                grf_data,
                channel=self.grf_channel_left,
                force_threshold=self.FORCE_THRESHOLD,
                min_separation_frames=self.MIN_SEPARATION_FRAMES,
            )
            pairs = build_half_gait_segments(right, left)
        else:
            raise ValueError("gait_cycle must be 'full' or 'half'.")
        if not pairs:
            raise ValueError(f"No {self.gait_cycle} gait-cycle segments were detected.")
        return pairs

    def _segments_for_source(self, data, grf_data, pairs):
        if not pairs:
            return [data]
        if data is grf_data:
            return [data.iloc[start:end].copy() for start, end in pairs if end - start > 1]

        source_time_col = self._time_column(data)
        grf_time_col = self._time_column(grf_data)
        if source_time_col is not None and grf_time_col is not None:
            segments = []
            for start, end in pairs:
                start_time = float(grf_data[grf_time_col].iloc[start])
                end_time = float(grf_data[grf_time_col].iloc[end])
                segment = data[(data[source_time_col] >= start_time) & (data[source_time_col] < end_time)].copy()
                if len(segment) < 2:
                    raise ValueError("A gait-cycle time window contains fewer than two source samples.")
                segments.append(segment)
            return segments

        if len(data) != len(grf_data):
            raise ValueError("Tracking sources without timestamps must have equal sample counts.")
        return [data.iloc[start:end].copy() for start, end in pairs if end - start > 1]

    def _prepare_data(self, data, data_type):
        if data is None:
            return None
        data = data.copy()

        if data_type == "marker":
            columns = [c for c in data if c.endswith(("_X", "_Y", "_Z"))]
            suffixes = ("_X", "_Y")
            source_frame = self.marker_frame
        elif data_type == "GRF":
            columns = [c for c in data if self._grf_axis(c) is not None]
            suffixes = ("_vx", "_vy")
            source_frame = self.grf_frame
        elif data_type == "angle":
            time_column = self._time_column(data)
            columns = [c for c in data if c != time_column and c.lower() != "frame"]
            suffixes = ("tx", "ty")
            source_frame = self.ik_frame
        else:
            raise ValueError(f"Unsupported tracking data type: {data_type}")

        nan_counts = data[columns].isna().sum()
        invalid = nan_counts[nan_counts > 0.3 * len(data)].index.tolist()
        if invalid:
            raise ValueError(
                f"{data_type} columns contain more than 30% NaNs: " + ", ".join(invalid)
            )

        data[columns] = data[columns].interpolate(
            method="linear", limit_direction="both"
        )
        if source_frame == "global" and suffixes is not None:
            self._rotate_pairs(data, *suffixes)
        return data

    def _rotate_pairs(self, data, x_suffix, y_suffix):
        if self.slope_deg is None or self.slope_deg == 0.0:
            return
        rotation = rotation_matrix_xyz(
            [0.0, 0.0, -self.slope_deg], force_2d=True, degrees=True
        )
        for x_column in [c for c in data if c.endswith(x_suffix)]:
            y_column = f"{x_column[: -len(x_suffix)]}{y_suffix}"
            if y_column not in data:
                continue
            xy = np.column_stack((data[x_column], data[y_column]))
            rotated = xy @ rotation[:2, :2].T
            data[x_column] = rotated[:, 0]
            data[y_column] = rotated[:, 1]

    def _aggregate_columns(self, segments, columns, data_type, n_nodes, unit):
        rows = []
        x_new = np.linspace(0.0, 1.0, n_nodes)
        for column in columns:
            samples = []
            for segment in segments:
                values = segment[column].to_numpy(dtype=float)
                if len(values) < 2:
                    raise ValueError(f"Tracking segment for '{column}' is too short.")
                samples.append(np.interp(x_new, np.linspace(0.0, 1.0, len(values)), values))
            values = np.vstack(samples)
            axis = None if data_type == "angle" else column.rsplit("_", 1)[1][-1].upper()
            name = column.rsplit("_", 1)[0] if data_type == "marker" else column
            row = self._row(data_type, name, column, axis, values.mean(axis=0), unit)
            row["var"] = values.var(axis=0)
            rows.append(row)
        return rows

    def _cycle_duration(self, grf_data, pairs):
        if grf_data is None or not pairs:
            return None
        time_column = self._time_column(grf_data)
        if time_column is None:
            return None
        durations = [float(grf_data[time_column].iloc[end] - grf_data[time_column].iloc[start]) for start, end in pairs]
        return float(np.mean(durations))
