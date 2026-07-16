"""Examples for loading, preprocessing, validating, and selecting tracking data."""

from pathlib import Path

import numpy as np

from biosym.utils import TrackingData

DATA_DIR = Path(__file__).resolve().parents[1] / "example_data"


def heading(title: str) -> None:
    """Print a section heading."""
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def load_shared_tracking_data(n_nodes: int = 101) -> TrackingData:
    """Load all supported sources and average detected half gait cycles."""
    tracking = TrackingData.from_config(
        trc_file=DATA_DIR / "marker_data.trc",
        grf_file=DATA_DIR / "grf_data.mot",
        ik_file=DATA_DIR / "ik_data.mot",
        segment_gait_cycle=True,
        gait_cycle="half",  # Use "full" for consecutive right heel strikes.
        grf_channel_right="ground_force_vy",
        grf_channel_left="1_ground_force_vy",
        slope_deg=0.0,
        marker_frame="global",
        grf_frame="global",
        ik_frame="global",
        treadmill_speed=1.3,
    )
    return tracking.preprocess(n_nodes=n_nodes)


def show_dataset_summary(tracking: TrackingData) -> None:
    """Print processed dataset dimensions and timing metadata."""
    heading("Dataset summary")
    print("Samples per trajectory:", tracking.n_samples)
    print("Number of scalar signals:", tracking.n_variables)
    print("Signal types:", tracking.variables["type"].value_counts().to_dict())
    print("First three cycle segments:", tracking.cycle_segments[:3])
    print("Mean cycle duration (s):", tracking.cycle_duration)
    print("Trial duration (s):", tracking.trial_duration)
    print("GRF-inferred angle (deg):", tracking.grf_angle_deg)

    # A segmented dataset contains a normalized time trajectory as well.
    time = tracking.extract_data("time")
    print("Time range (s):", (time.variables.iloc[0]["mean"][0], time.variables.iloc[0]["mean"][-1]))


def show_named_selection_and_ordering(tracking: TrackingData) -> None:
    """Demonstrate name-based selection independent of source column order."""
    heading("Named selection and ordering")

    # Marker source-file order is irrelevant. Each marker axis is retained, and
    # the selected markers are grouped in the requested order.
    marker_order = ["RANK", "CLAV", "LKNE"]
    markers = tracking.extract_data("marker", marker_order)
    print("Requested markers:", marker_order)
    print("Selected marker channels:", markers.variables["source_name"].tolist())

    # GRFs are scalar channels, so their returned order exactly matches this list.
    grf_order = [
        "ground_force_vy",
        "1_ground_force_vx",
        "ground_force_vx",
    ]
    grfs = tracking.extract_data("GRF", grf_order)
    print("Requested GRFs:", grf_order)
    print("Returned GRFs:", grfs.variables["name"].tolist())

    # Angles can likewise be requested in an order unrelated to the IK file.
    angle_order = ["knee_angle_l", "pelvis_tx", "hip_flexion_r"]
    angles = tracking.extract_data("angle", angle_order)
    print("Requested angles:", angle_order)
    print("Returned angles:", angles.variables["name"].tolist())


def show_signal_values_and_metadata(tracking: TrackingData) -> None:
    """Inspect means, variances, units, and complete type selections."""
    heading("Values, variance, and metadata")
    channels = [
        ("marker", "RKNE"),
        ("GRF", "ground_force_vy"),
        ("angle", "knee_angle_r"),
    ]
    for data_type, name in channels:
        selected = tracking.extract_data(data_type, [name])
        row = selected.variables.iloc[0]
        print(
            f"{data_type:>6} {row['source_name']}: "
            f"unit={row['unit']}, mean[:3]={np.round(row['mean'][:3], 4)}, "
            f"var[:3]={np.round(row['var'][:3], 4)}"
        )

    # Omitting names returns every signal of that type.
    print("All marker-axis signals:", tracking.extract_data("marker").n_variables)


def show_grf_model_mapping(tracking: TrackingData) -> None:
    """Map experimental GRF names to model force-vector indices."""
    heading("GRF-to-model mapping")
    selected_grfs = [
        "ground_force_vy",
        "1_ground_force_vx",
        "ground_force_vx",
    ]
    model_force_names = [
        "f_foot_l_x",
        "f_foot_l_y",
        "f_foot_l_z",
        "f_foot_r_x",
        "f_foot_r_y",
        "f_foot_r_z",
    ]
    indices = tracking.model_grf_indices(selected_grfs, model_force_names)
    mapped_names = [model_force_names[index] for index in indices]
    print("Experimental order:", selected_grfs)
    print("Model indices:", indices)
    print("Mapped model forces:", mapped_names)


def show_validation_errors(tracking: TrackingData) -> None:
    """Show errors raised for missing signals and invalid model mappings."""
    heading("Validation errors")
    examples = [
        ("marker", ["UNKNOWN_MARKER"]),
        ("GRF", ["missing_force_vy"]),
        ("angle", ["missing_coordinate"]),
    ]
    for data_type, names in examples:
        try:
            tracking.extract_data(data_type, names)
        except ValueError as error:
            print(f"Missing {data_type}: {error}")

    try:
        tracking.model_grf_indices(
            ["ground_force_vx"],
            ["f_unrelated_x"],
        )
    except ValueError as error:
        print("Invalid model GRF mapping:", error)


def show_slope_frame_conversion() -> None:
    """Compare global marker/GRF conversion with slope-aligned input data."""
    heading("Slope-aligned source frames")
    common = {
        "trc_file": DATA_DIR / "marker_data.trc",
        "grf_file": DATA_DIR / "grf_data.mot",
        "slope_deg": 10.0,
    }
    converted = TrackingData.from_config(
        **common,
        marker_frame="global",
        grf_frame="global",
    ).preprocess(n_nodes=5)
    already_aligned = TrackingData.from_config(
        **common,
        marker_frame="slope_aligned",
        grf_frame="slope_aligned",
    ).preprocess(n_nodes=5)

    converted_marker = converted.extract_data("marker", ["CLAV"])
    aligned_marker = already_aligned.extract_data("marker", ["CLAV"])
    converted_marker_xy = [row[0] for row in converted_marker.variables.iloc[:2]["mean"]]
    aligned_marker_xy = [row[0] for row in aligned_marker.variables.iloc[:2]["mean"]]

    grf_names = ["ground_force_vx", "ground_force_vy"]
    converted_grf = converted.extract_data("GRF", grf_names)
    aligned_grf = already_aligned.extract_data("GRF", grf_names)
    converted_grf_xy = [row[0] for row in converted_grf.variables["mean"]]
    aligned_grf_xy = [row[0] for row in aligned_grf.variables["mean"]]

    print("Global marker converted, first CLAV [X, Y]:", np.round(converted_marker_xy, 4))
    print("Aligned marker unchanged, first CLAV [X, Y]:", np.round(aligned_marker_xy, 4))
    print("Global GRF converted, first [Fx, Fy]:", np.round(converted_grf_xy, 4))
    print("Aligned GRF unchanged, first [Fx, Fy]:", np.round(aligned_grf_xy, 4))


def main() -> None:
    """Run all tracking-data demonstrations."""
    tracking = load_shared_tracking_data(n_nodes=100)
    show_dataset_summary(tracking)
    show_named_selection_and_ordering(tracking)
    show_signal_values_and_metadata(tracking)
    show_grf_model_mapping(tracking)
    show_validation_errors(tracking)
    show_slope_frame_conversion()


if __name__ == "__main__":
    main()
