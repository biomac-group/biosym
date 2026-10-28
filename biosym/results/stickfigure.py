"""
Stick-figure plots and animations of biosym models (formerly the separate
visualization folder; import it as `from biosym.results import stickfigure`).

plot_stick_figure(model, (states, globals)) draws a pose (one node) or
animates a trajectory; biosym.results.save_animation writes it to .png /
.html / .gif / .mp4. Pass show=False when only saving.
"""
import matplotlib
import matplotlib.pyplot as plt
import warnings
import numpy as np
import jax.numpy as jnp
from matplotlib import animation

from biosym.utils.useful_functions import rotation_matrix_xyz


def _local_to_global(values, slope_deg):
    """Rotate model-frame positions or vectors into the global display frame."""
    if values is None or slope_deg is None or float(slope_deg) == 0.0:
        return values
    rotation = rotation_matrix_xyz(
        [0.0, 0.0, float(slope_deg)], force_2d=True, degrees=True
    )
    return np.asarray(values) @ rotation.T


try:
    from IPython import get_ipython  # type: ignore
except Exception:
    def get_ipython():
        return None

def _is_notebook() -> bool:
    """Return True when running inside a Jupyter / IPython kernel."""
    ip = get_ipython()
    if ip is None:
        return False
    shell = ip.__class__.__name__
    return shell in ("ZMQInteractiveShell", "google.colab._shell")


def _pad_state_for_fk(model, state):
    """Ensure FK callables receive a full model state vector.

    Some OCP setups use lean states (e.g., q/qd/tau only). FK lambdified
    callables expect q, dq, ddq, tau, ext_forces, ext_torques to be
    present, so we pad missing parts with zeros.
    """
    # Use jnp.zeros (not np.zeros): these fields are sliced later via
    # States.__getitem__, which only recognizes jnp.ndarray leaves.
    ndim = getattr(state.q, "ndim", 1)
    z = (lambda n: jnp.zeros(n, dtype=state.q.dtype if (state.q is not None and hasattr(state.q, "dtype")) else float)) if ndim == 1 else \
        (lambda n: jnp.zeros((state.q.shape[0], n), dtype=state.q.dtype if (state.q is not None and hasattr(state.q, "dtype")) else float))

    q = state.q if getattr(state, "q", None) is not None else z(model.coordinates.n)
    qd = state.qd if getattr(state, "qd", None) is not None else z(model.speeds.n)
    qdd = state.qdd if getattr(state, "qdd", None) is not None else z(model.accs.n)
    tau = state.tau if getattr(state, "tau", None) is not None else z(model.tau.n)
    ext_forces = (
        state.ext_forces
        if getattr(state, "ext_forces", None) is not None
        else z(model.ext_forces.n)
    )
    ext_torques = (
        state.ext_torques
        if getattr(state, "ext_torques", None) is not None
        else z(model.ext_torques.n)
    )

    return state.replace(
        q=q,
        qd=qd,
        qdd=qdd,
        tau=tau,
        ext_forces=ext_forces,
        ext_torques=ext_torques,
    )


def _extract_fk_vis_data(model, state_sequence, markers_exp=None):
    """Extract joints (bodies), simulated markers, sites, and experimental markers.

    - Bodies and sites are taken from model.run["FK_vis"] (bodies first; if sites exist,
      they are the last n_sites rows; markers may be present in the middle but we don't rely on it).
    - Simulated markers are taken from model.run["FK_marker"] when available; otherwise,
      we fall back to slicing them out of FK_vis between bodies and sites.
    - Experimental markers (markers_exp) are optional and, when provided, are shaped as (N, 3*n_markers).

    Returns a dict. For backward-compatibility with the rest of this module:
    - 'anim_markers' contains SIMULATED MARKER positions over time.
    - 'site0' contains site positions of the first frame (used for drawing segments to sites).
    """
    n_frames = len(state_sequence)
    n_bodies = len(model.dicts.get("bodies", []) or [])
    n_sites = len(model.dicts.get("sites", []) or [])
    n_markers = len(model.dicts.get("markers", []) or [])

    fk_vis = model.run.get("FK_vis")
    fk_marker = model.run.get("FK_marker")
    if fk_vis is None:
        raise RuntimeError("model.run['FK_vis'] not available; cannot extract visualization FK data.")

    joint_frames = []
    marker_frames = []
    site_frames = []
    for i in range(n_frames):
        s_item = state_sequence[i]
        s = _pad_state_for_fk(model, s_item.states if hasattr(s_item, "states") else s_item)
        consts = s_item.constants if hasattr(s_item, "constants") else model.default_constants
        arr = fk_vis(s, consts)
        # Bodies first
        joints = arr[:n_bodies+n_sites, :] if n_bodies > 0 else arr
        # Sites as last n_sites rows (robust to presence/absence of markers in arr)
        joint_frames.append(joints)

        # Markers: prefer dedicated FK_marker; else slice from FK_vis if present
        markers = None
        if n_markers > 0:
            if fk_marker is not None:
                m_arr = fk_marker(s, consts)
                m_arr = np.asarray(m_arr)
                if m_arr.ndim == 1 and m_arr.size == 3 * n_markers:
                    m_arr = m_arr.reshape(n_markers, 3)
                markers = m_arr
            elif arr.shape[0] >= n_bodies + n_markers:
                markers = arr[n_bodies : n_bodies + n_markers, :]
        if markers is not None:
            marker_frames.append(markers)

    anim_joint_positions = np.asarray(joint_frames)
    anim_site_positions = np.asarray(site_frames) if site_frames else None
    anim_marker_positions = np.asarray(marker_frames) if marker_frames else None

    anim_exp_markers = None
    me = None
    if markers_exp is not None and n_markers > 0:
        me = np.asarray(markers_exp)
        n_exp_markers = me.shape[1] // 3
        if me.shape[1] % 3 != 0:
            warnings.warn(
                f"Experimental marker array has {me.shape[1]} columns, expected a multiple of 3. "
                "Ignoring incomplete trailing marker coordinates.",
                RuntimeWarning,
            )
        exp_X = me[:, 0:n_exp_markers]
        exp_Y = me[:, n_exp_markers:2 * n_exp_markers]
        exp_Z = me[:, 2 * n_exp_markers:3 * n_exp_markers]
        anim_exp_markers = np.stack([exp_X, exp_Y, exp_Z], axis=2)

    # Harmonize frame counts across all arrays to avoid shape mismatches
    counts = [anim_joint_positions.shape[0]]
    if anim_site_positions is not None:
        counts.append(anim_site_positions.shape[0])
    if anim_marker_positions is not None:
        counts.append(anim_marker_positions.shape[0])
    if anim_exp_markers is not None:
        counts.append(anim_exp_markers.shape[0])
    nmin = min(counts) if counts else n_frames
    if anim_joint_positions.shape[0] != nmin:
        anim_joint_positions = anim_joint_positions[:nmin]
    if anim_site_positions is not None and anim_site_positions.shape[0] != nmin:
        anim_site_positions = anim_site_positions[:nmin]
    if anim_marker_positions is not None and anim_marker_positions.shape[0] != nmin:
        anim_marker_positions = anim_marker_positions[:nmin]
    if anim_exp_markers is not None and anim_exp_markers.shape[0] != nmin:
        anim_exp_markers = anim_exp_markers[:nmin]

    return {
        "joint0": anim_joint_positions[0],
        "marker0": anim_marker_positions[0] if anim_marker_positions is not None else None,
        "site0": anim_site_positions[0] if anim_site_positions is not None else None,
        "anim_joints": anim_joint_positions,
        "anim_markers": anim_marker_positions,  # SIM markers over time
        "anim_sites": anim_site_positions,      # site positions over time (optional)
        "anim_exp": anim_exp_markers,
        "n_bodies": n_bodies,
        "n_markers": n_markers,
        "n_frames": anim_joint_positions.shape[0],
    }

def _auto_markers_from_objective(obj):
    """Try to extract experimental markers from a tracking objective.

    Looks through an ObjectiveFunction instance's sub-objectives for a
    `obj_settings` dict containing a `markers_exp` array with shape (N, 3*n_markers).

    Parameters
    ----------
    obj : ObjectiveFunction or None
        The objective manager instance (e.g., `prob.objective`).

    Returns
    -------
    np.ndarray or None
        Experimental markers array if found, else None.
    """
    if obj is None:
        return None
    try:
        subs = getattr(obj, "_objectives", [])
        # Prefer objectives with name indicating marker tracking
        ordered = []
        for sub in subs:
            name = None
            if hasattr(sub, "_get_info"):
                try:
                    info = sub._get_info()
                    name = info.get("name")
                except Exception:
                    name = None
            ordered.append((name or "", sub))
        # Sort so entries containing 'marker' bubble first
        ordered.sort(key=lambda t: ("marker" not in (t[0] or "").lower(), t[0]))
        for _, sub in ordered:
            settings = getattr(sub, "obj_settings", None)
            if isinstance(settings, dict) and ("markers_exp" in settings):
                try:
                    return settings["markers_exp"] 
                except Exception:
                    return None
    except Exception:
        return None
    return None


def _detect_case(joint0, model=None):
    """Decide between a 2D and 3D plot, and in 2D which axes to use.

    A model whose hinges all share one axis, with no slide out of the
    perpendicular plane, is planar by construction -- however much its
    bodies are offset along the third axis.
    """
    if model is not None:
        joints = model.dicts.get("joints", []) or []
        hinges = np.array([np.asarray(j["axis"], float)
                           for j in joints if j.get("type") == "hinge"])
        slides = np.array([np.asarray(j["axis"], float)
                           for j in joints if j.get("type") == "slide"])
        if len(hinges):
            ref = hinges[0] / np.linalg.norm(hinges[0])
            parallel = np.all(np.abs(np.abs(hinges @ ref) - 1.0) < 1e-6)
            in_plane = True if not len(slides) else np.all(np.abs(slides @ ref) < 1e-6)
            if parallel and in_plane:
                normal_axis = int(np.argmax(np.abs(ref)))
                return "2D", sorted(a for a in range(3) if a != normal_axis)

    spans = np.ptp(joint0, axis=0)
    order = np.argsort(spans)[::-1]
    if spans[order[2]] > 0.3 * spans[order[1]]:
        return "3D", [0, 1, 2]
    return "2D", sorted(order[:2])

def _setup_axes(joint0, exp0, r, n_frames, model=None):
    """Create figure/axes and set axis limits for standing vs animated cases."""
    case_, non_zero_axes = _detect_case(joint0, model)
    if case_ == "2D":
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_aspect("equal", adjustable="box")
    else:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.set_box_aspect([1, 1, 1])

    if n_frames > 1:
        pos_list = [joint0[None, ...]]  # placeholder; limits recomputed later
    # Limits computed later in main to include all frames (need full arrays) -> done outside
    return fig, ax, case_, non_zero_axes

def _compute_limits(case_, non_zero_axes, anim_joints, anim_sites, anim_exp, joint0, site0, exp0, pad_ratio: float = 0.05):
    """Compute axis limits given available position arrays.

    Parameters
    ----------
    case_ : str
        '2D' or '3D'.
    non_zero_axes : list[int]
        Axes retained in 2D mode.
    anim_joints, anim_sites, anim_exp : np.ndarray or None
        Full trajectory arrays (N, items, 3) when animated; may be None.
        Note: ``anim_sites`` refers to simulated site positions (formerly
        referred to as "markers" in this module).
    joint0, site0, exp0 : np.ndarray or None
        Single-frame arrays for standing case. ``site0`` corresponds to the
        first-frame site positions.
    pad_ratio : float, default 0.05
        Fractional padding applied to each axis range. (For standing we may
        pass a larger value from the caller.)
    """
    if anim_joints.shape[0] > 1:  # animation
        pos_list = [anim_joints]
        if anim_sites is not None:
            pos_list.append(anim_sites)
        if anim_exp is not None:
            pos_list.append(anim_exp)
        all_pos = np.concatenate(pos_list, axis=1)  # (N, M, 3)
        min_ = np.min(all_pos, axis=(0, 1))
        max_ = np.max(all_pos, axis=(0, 1))
        extent = float(np.max(max_ - min_))
        pad = pad_ratio * extent if extent > 0 else pad_ratio
        min_ = min_ - pad
        max_ = max_ + pad
    else:  # standing
        stack = [joint0]
        if site0 is not None:
            stack.append(site0)
        if exp0 is not None:
            stack.append(exp0)
        all_pos = np.vstack(stack)
        min_ = np.min(all_pos, axis=0)
        max_ = np.max(all_pos, axis=0)

        # Pad as a fraction of the model's own size, not an absolute distance:
        # a fixed 1 m margin is invisible on a human and swamps a mouse.
        extent = float(np.max(max_ - min_))
        pad = pad_ratio * extent if extent > 0 else pad_ratio
        # X axis index: first displayed axis in 2D, or 0 in 3D
        x_idx = non_zero_axes[0] if case_ == "2D" else 0
        # Y axis index: second displayed axis in 2D, or 1 in 3D. This was 0 in
        # the 3D branch, so axis 0 got padded twice and axis 1 not at all.
        y_idx = non_zero_axes[1] if case_ == "2D" else 1
        min_[x_idx] -= pad
        max_[x_idx] += pad
        min_[y_idx] -= pad
        max_[y_idx] += pad

    if case_ == "2D":
        return (min_[non_zero_axes[0]], max_[non_zero_axes[0]], min_[non_zero_axes[1]], max_[non_zero_axes[1]])
    return (min_[0], max_[0], min_[1], max_[1], min_[2], max_[2])


def _draw_initial_frame(
    ax,
    case_,
    non_zero_axes,
    joint0,
    markers0,
    exp0,
    plot_markers,
    plot_expected,
    joint_markersize: float = 6.0,
    site_markersize: float = 4.0,
    expected_markersize: float = 4.0,
    label_markers: bool = False,
):
    """Draw joints, segments, optional markers & expected markers for first frame.

    Parameters
    ----------
    joint_markersize : float
        Marker size (points) for joint centers.
    site_markersize : float
        Marker size (points) for simulated site (marker) positions (red).
    expected_markersize : float
        Marker size (points) for experimental expected markers (green).
    """
    joints_art = []
    for i in range(joint0.shape[0]):
        if case_ == "2D":
            (l,) = ax.plot(
                joint0[i, non_zero_axes[0]],
                joint0[i, non_zero_axes[1]],
                c="k",
                marker="o",
                markersize=joint_markersize,
            )
        else:
            (l,) = ax.plot(
                joint0[i, 0],
                joint0[i, 1],
                joint0[i, 2],
                c="k",
                marker="o",
                markersize=joint_markersize,
            )
        joints_art.append(l)

    site_artists = []
    if plot_markers and markers0 is not None:
        for i in range(markers0.shape[0]):
            if case_ == "2D":
                (s,) = ax.plot(
                    markers0[i, non_zero_axes[0]],
                    markers0[i, non_zero_axes[1]],
                    c="r",
                    marker="o",
                    linestyle="None",
                    markersize=site_markersize,
                )
            else:
                (s,) = ax.plot(
                    [markers0[i, 0]],
                    [markers0[i, 1]],
                    [markers0[i, 2]],
                    c="r",
                    marker="o",
                    linestyle="None",
                    markersize=site_markersize,
                )
            if label_markers and i == 0:
                s.set_label("sim markers")
            site_artists.append(s)

    exp_artists = []
    if plot_expected and exp0 is not None:
        for i in range(exp0.shape[0]):
            if case_ == "2D":
                (g,) = ax.plot(
                    exp0[i, non_zero_axes[0]],
                    exp0[i, non_zero_axes[1]],
                    c="g",
                    marker="o",
                    linestyle="None",
                    markersize=expected_markersize,
                )
            else:
                (g,) = ax.plot(
                    [exp0[i, 0]],
                    [exp0[i, 1]],
                    [exp0[i, 2]],
                    c="g",
                    marker="o",
                    linestyle="None",
                    markersize=expected_markersize,
                )
            if label_markers and i == 0:
                g.set_label("exp markers")
            exp_artists.append(g)
    return joints_art, site_artists, exp_artists



def _gather_connections(model, n_bodies):
    """Return body-to-body connection index pairs from topology tree."""
    connections = []
    def _walk(topology):
        for node in topology:
            body_name = node["name"]
            try:
                body_idx = [b["name"] for b in model.dicts["bodies"]].index(body_name)
            except ValueError:
                continue
            for child in node["children"]:
                child_name = child["name"]
                try:
                    child_idx = [b["name"] for b in model.dicts["bodies"]].index(child_name)
                except ValueError:
                    continue
                connections.append((body_idx, child_idx))
                _walk([child])
        for idx, site in enumerate(model.dicts["sites"]):
            parent_name = site["parent"]
            site_idx = len(model.dicts["bodies"]) + idx
            parent_idx = [body["name"] for body in model.dicts["bodies"]].index(
                parent_name
            )
            connections.append((parent_idx, site_idx))

    _walk(model.topology_tree)
    return np.array([c for c in connections])


def _add_segments(ax, case_, non_zero_axes, joint0, site0, connections):
    """Draw initial body/site segments and return their artists and mapped connections.

    Supports connections where the child index may refer to a site index
    (offset by n_bodies). Returns only the connections that could be drawn
    given available data (bodies + optional site0), preserving order.
    """
    segs = []
    drawn_connections = []
    n_bodies = joint0.shape[0]
    for parent_idx, child_idx in connections:
        # Resolve endpoints: parent is always a body
        if parent_idx < 0 or parent_idx >= n_bodies:
            continue
        a = joint0[parent_idx]
        # Child may be a body or a site
        if child_idx < n_bodies:
            b = joint0[child_idx]
        else:
            if site0 is None:
                continue
            sidx = child_idx - n_bodies
            if sidx < 0 or sidx >= site0.shape[0]:
                continue
            b = site0[sidx]
        if case_ == "2D":
            (l,) = ax.plot([a[non_zero_axes[0]], b[non_zero_axes[0]]], [a[non_zero_axes[1]], b[non_zero_axes[1]]], c="k")
        else:
            (l,) = ax.plot([a[0], b[0]], [a[1], b[1]], c="k")
            l.set_3d_properties([a[2], b[2]])
        segs.append(l)
        drawn_connections.append((parent_idx, child_idx))
    return segs, np.array(drawn_connections)


def _create_update_func(anim_joints, 
                        anim_markers, 
                        anim_exp, 
                        joints_art, 
                        site_artists, 
                        exp_artists, 
                        segments, 
                        connections,
                        case_, 
                        non_zero_axes, 
                        dt, ax, model,
                        hascontact, contact_plot_objects, 
                        hasmuscles, muscle_plot_objects,
                        notebook=False):
    """Return a Matplotlib FuncAnimation update callback.

    For notebook/jshtml mode the returned function accepts the frame index
    directly (``update_indexed(f)``).  For interactive windows it uses
    wall-clock time so pause / speed controls work (``update_timed(_)``).
    """
    n_frames = anim_joints.shape[0]
    n_bodies_local = anim_joints.shape[1]

    # Shared: reference to anim_sites (may be None; captured from outer scope
    # via the caller – passed explicitly here to avoid relying on closure gaps).
    anim_sites = None  # populated by caller if needed (not used here directly)

    # ── shared draw logic ──────────────────────────────────────────────────
    def _draw_frame(f):
        # Joints
        for i in range(anim_joints.shape[1]):
            if case_ == "2D":
                joints_art[i].set_data([[anim_joints[f][i, non_zero_axes[0]]], [anim_joints[f][i, non_zero_axes[1]]]])
            else:
                joints_art[i].set_data([[anim_joints[f][i, 0]], [anim_joints[f][i, 1]]])
                joints_art[i].set_3d_properties(anim_joints[f][i, 2])
        # Segments
        for i, (pidx, cidx) in enumerate(connections):
            a = anim_joints[f][pidx]
            if cidx < n_bodies_local:
                b = anim_joints[f][cidx]
            else:
                # child is a site (index offset by n_bodies)
                if anim_exp is None:  # no site data
                    continue
                sidx = cidx - n_bodies_local
                if sidx < 0:
                    continue
                b = anim_exp[f][sidx]  # NOTE: anim_exp used as site proxy here (legacy)
            if case_ == "2D":
                segments[i].set_data([[a[non_zero_axes[0]], b[non_zero_axes[0]]], [a[non_zero_axes[1]], b[non_zero_axes[1]]]])
            else:
                segments[i].set_data([a[0], b[0]], [a[1], b[1]])
                segments[i].set_3d_properties([a[2], b[2]])
        # Sim markers
        if anim_markers is not None and len(site_artists) == anim_markers.shape[1]:
            for i in range(anim_markers.shape[1]):
                if case_ == "2D":
                    site_artists[i].set_data([[anim_markers[f][i, non_zero_axes[0]]], [anim_markers[f][i, non_zero_axes[1]]]])
                else:
                    site_artists[i].set_data([[anim_markers[f][i, 0]]], [[anim_markers[f][i, 1]]])
                    site_artists[i].set_3d_properties([anim_markers[f][i, 2]])
        # Expected markers
        if anim_exp is not None and len(exp_artists) == anim_exp.shape[1]:
            for i in range(anim_exp.shape[1]):
                if case_ == "2D":
                    exp_artists[i].set_data([[anim_exp[f][i, 0]], [anim_exp[f][i, 1]]])
                else:
                    exp_artists[i].set_data([[anim_exp[f][i, 0]]], [[anim_exp[f][i, 1]]])
                    exp_artists[i].set_3d_properties([anim_exp[f][i, 2]])
        ax.set_title(f"t = {f * dt:.3f} s")
        if hascontact and contact_plot_objects is not None:
            model.gc_model.plot(
                False, model, mode="update", ax=ax,
                case=case_, non_zero_axes=non_zero_axes,
                frame=f, plot_objects=contact_plot_objects,
            )
        if hasmuscles:
            model.actuator_model.plot(
                False, model, mode="update", ax=ax,
                case=case_, non_zero_axes=non_zero_axes,
                frame=f, plot_objects=muscle_plot_objects,
            )
        return []

    # ── notebook / jshtml / non-interactive-backend path: use the frame
    # index directly ────────────────────────────────────────────────────
    # update_timed (below) advances the displayed frame using *real*
    # wall-clock elapsed time, so pause/speed keyboard controls work in a
    # live GUI window. But animation.save()/to_html5_video() (used both by
    # notebook display and by the sphinx-gallery doc build) calls the update
    # function back-to-back as fast as each frame can be drawn -- nothing
    # waits for `interval`, so "elapsed" there is just per-frame render
    # jitter, not real time. Wall-clock timing on that path produces an
    # essentially random advance each call (worse with a slow per-frame
    # draw, e.g. a contact model re-evaluating a JAX function per frame),
    # which is exactly the "choppy / frames out of order" symptom. Only use
    # wall-clock timing when there's a genuine interactive GUI backend to
    # actually benefit from it.
    backend_is_interactive = matplotlib.get_backend().lower() not in ("agg", "template")
    if notebook or not backend_is_interactive:
        def update_indexed(f):
            if n_frames == 1:
                return []
            return _draw_frame(int(f))
        return update_indexed

    # ── interactive path: wall-clock time + pause/speed controls ──────────
    ispaused = False
    speed_multiplier = 1.0

    speed_text = ax.figure.text(
        0.5, 0.98, f"Speed: {speed_multiplier:.1f}x | Controls: Space=Pause, ↑↓=Speed",
        ha="center", va="top", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
    ) if n_frames > 1 else None

    def on_key_press(event):
        nonlocal ispaused, speed_multiplier
        if event.key == " ":
            ispaused = not ispaused
        elif event.key == "up":
            speed_multiplier = min(speed_multiplier * 1.2, 10.0)
        elif event.key == "down":
            speed_multiplier = max(speed_multiplier / 1.2, 0.1)
        if speed_text is not None:
            speed_text.set_text(f"Speed: {speed_multiplier:.1f}x | Controls: Space=Pause, ↑↓=Speed")
            ax.figure.canvas.draw_idle()

    if n_frames > 1:
        ax.figure.canvas.mpl_connect("key_press_event", on_key_press)

    last_update_time = [0.0]
    current_frame = [0]

    def update_timed(_):
        if n_frames == 1:
            return []
        import time
        now = time.time()
        if last_update_time[0] == 0:
            last_update_time[0] = now
        if not ispaused:
            elapsed = now - last_update_time[0]
            frames_to_advance = int(elapsed * speed_multiplier / dt)
            if frames_to_advance >= 1:
                current_frame[0] = (current_frame[0] + frames_to_advance) % n_frames
                last_update_time[0] = now
        else:
            last_update_time[0] = now
        return _draw_frame(current_frame[0])

    return update_timed


def plot_stick_figure(
    model,
    states,
    dt=0.01,
    frame=None,
    plot_markers=True,
    plot_expected=True,
    joint_markersize: float = 6.0,
    site_markersize: float = 4.0,
    expected_markersize: float = 4.0,
    notebook: bool | None = None,
    playback_speed: float = 1.0,
    show: bool | None = None,
    title: str | None = None,
    **kwargs,
):
    """Plot (or animate) a stick-figure of the model with optional markers & markers.

    This refactored implementation splits the original monolithic logic into
    modular helpers to clarify the distinct phases:
    1) FK data extraction (bodies, markers, expected markers)
    2) Figure/axes setup (2D vs 3D)
    3) Axis limit computation (standing vs animation)
    4) Initial frame drawing
    5) Optional animation update loop (multi-node trajectories)

    Parameters
    ----------
    model : BiosymModel
        The biomechanical model with compiled FK functions.
    states : tuple
        Tuple (state_sequence, globals) where state_sequence is a list-like
        of per-node state wrappers (collocation solution) and globals may
        provide duration (dur) for timestep derivation.
    dt : float, default 0.01
        Base timestep; if globals supplied, overridden by dur / nnodes.
    frame : int or None
        Reserved for future single-frame extraction; currently unused.
    plot_markers : bool, default True
        Whether to display simulated site positions (red).
    plot_expected : bool, default True
        Whether to display experimental expected markers (green) when
        `markers_exp` kwarg is provided.
    notebook : bool or None, optional
        If True, render the animation as an inline HTML5 video (Jupyter).
        If False, show an interactive matplotlib window.
        If None (default), auto-detect from the running environment.
    playback_speed : float, default 1.0
        Real-time playback is scaled by ``1 / playback_speed``; e.g. 0.25
        plays 4x slower (slow motion), 2.0 plays 2x faster.
    show : bool or None
        Open the window (plt.show()). None (default): only with an
        interactive backend. Pass False when saving to a file.
    title : str or None
        Axes title. Default: none for a pose, the running time for an
        animation.

    Notes
    -----
    - Standing (n_nodes == 1): still plots expected markers if provided.
    - Walking (n_nodes > 1): creates an interactive animation with pause &
      speed controls (space / up / down keys).
    - markers are not states; they are derived via FK_vis appended rows.
    - Function preserves previous external signature except for new optional
      flags enabling selective plotting.

    Returns
    -------
    matplotlib.animation.FuncAnimation or None
        Animation object when multiple frames; otherwise None after showing.
    """
    # Resolve notebook mode: explicit arg > auto-detect
    if notebook is None:
        notebook = _is_notebook()

    # Backward compatibility: previously this function accepted just a state_sequence
    # (e.g., `plot_stick_figure(model, self.x, ...)`) where `self.x` was a StatesDict-like
    # object. New API prefers `(state_sequence, globals)` tuple. Detect form here.
    if isinstance(states, tuple) and len(states) == 2:
        state_sequence, globals_obj = states
    else:
        state_sequence = states
        globals_obj = None

    from biosym.utils.states import States
    # Pad lean states to ensure they have all physical variables for FK and plotting
    if isinstance(state_sequence, States):
        state_sequence = _pad_state_for_fk(model, state_sequence)
    elif hasattr(state_sequence, "states"):
        padded_states = _pad_state_for_fk(model, state_sequence.states)
        state_sequence = state_sequence.replace(states=padded_states)
    elif isinstance(state_sequence, list):
        new_list = []
        for s in state_sequence:
            if isinstance(s, States):
                new_list.append(_pad_state_for_fk(model, s))
            elif hasattr(s, "states"):
                padded = _pad_state_for_fk(model, s.states)
                new_list.append(s.replace(states=padded))
            else:
                new_list.append(_pad_state_for_fk(model, s))
        state_sequence = new_list

    if globals_obj is not None:
        try:
            dt = globals_obj.dur / len(state_sequence)
        except AttributeError:
            pass  # keep provided dt if globals lacks `dur`
    n_frames = len(state_sequence)

    fk_marker = model.run["FK_marker"]
    # Check if the model has a contact model
    hascontact = hasattr(model, "gc_model") and model.gc_model is not None
    
    # Check if the model has an actuator model (muscles)
    hasmuscles = hasattr(model, "actuator_model") and model.actuator_model is not None and hasattr(model.actuator_model, "plot")

    # Auto-discover experimental markers from objectives if not provided
    markers_exp = kwargs.get("markers_exp", None)
    objective = getattr(model, "_biosym_objective", None)
    if objective is None:
        prob = kwargs.get("problem") or kwargs.get("prob")
        if prob is not None and hasattr(prob, "objective"):
            objective = prob.objective
    slope_deg = kwargs.get("slope_deg")
    if slope_deg is None and objective is not None:
        tracking_data = getattr(objective, "tracking_data", None)
        slope_deg = getattr(tracking_data, "slope_deg", None)
    if slope_deg is None:
        slope_deg = getattr(model, "slope_deg", None)
    if markers_exp is None and plot_expected:
        markers_exp = _auto_markers_from_objective(objective)
    data = _extract_fk_vis_data(model, state_sequence, markers_exp if plot_expected else None)
    joint_positions = data["joint0"]
    marker_positions = data.get("marker0") if plot_markers else None
    site_positions = data.get("site0")  # used to draw segments to sites (if any)
    anim_joint_positions = data["anim_joints"]
    anim_marker_positions = data.get("anim_markers") if plot_markers else None
    anim_site_positions = data.get("anim_sites")  # used for segment updates
    anim_exp_markers = data["anim_exp"] if plot_expected else None
    n_markers = data["n_markers"]
    n_bodies = data["n_bodies"]
    n_frames = data["n_frames"]

    joint_positions = _local_to_global(joint_positions, slope_deg)
    marker_positions = _local_to_global(marker_positions, slope_deg)
    site_positions = _local_to_global(site_positions, slope_deg)
    anim_joint_positions = _local_to_global(anim_joint_positions, slope_deg)
    anim_marker_positions = _local_to_global(anim_marker_positions, slope_deg)
    anim_site_positions = _local_to_global(anim_site_positions, slope_deg)
    anim_exp_markers = _local_to_global(anim_exp_markers, slope_deg)

    fig, ax, case_, non_zero_axes = _setup_axes(joint_positions, marker_positions, None, n_frames, model=model)

    # Prepare expected markers first frame (standing) for limit computation
    exp0 = None
    if anim_exp_markers is not None:
        exp0 = anim_exp_markers[0]

    # Compute and set limits
    # Allow user override of padding; enlarge default for standing (single frame)
    user_pad = kwargs.get("pad_ratio", 0.15 if n_frames == 1 else 0.2)
    limits = _compute_limits(case_, non_zero_axes, anim_joint_positions, anim_site_positions, anim_exp_markers,
                              joint_positions, site_positions, exp0, pad_ratio=user_pad)
    if case_ == "2D":
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
    else:
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
        ax.set_zlim(limits[4], limits[5])

    connections = _gather_connections(model, n_bodies)

    # Plot all joint centers for the first frame
    exp0_for_draw = exp0 if plot_expected else None
    joints, site_artists, exp_site_artists = _draw_initial_frame(
        ax,
        case_,
        non_zero_axes,
        joint_positions,
        marker_positions,
        exp0_for_draw,
        plot_markers,
        plot_expected,
        joint_markersize=joint_markersize,
        site_markersize=site_markersize,
        expected_markersize=expected_markersize,
        label_markers=(n_frames > 1),
    )
    # Plot all connections
    segments, connections = _add_segments(ax, case_, non_zero_axes, joint_positions, site_positions, connections)

    plot_objects = None
    if hascontact:
        # Initialize and retain plot objects for contact model so update phase can reuse them.
        contact_plot_objects = model.gc_model.plot(
            state_sequence,
            model,
            mode="init",
            ax=ax,
            case=case_,
            non_zero_axes=non_zero_axes,
            slope_deg=slope_deg,
        )
    else:
        contact_plot_objects = None
    
    if hasmuscles:
        muscle_plot_objects = model.actuator_model.plot(
            state_sequence, model, mode="init", ax=ax, case=case_, non_zero_axes=non_zero_axes
        )
    else:
        muscle_plot_objects = None

    if show is None:
        show = matplotlib.get_backend().lower() not in ("agg", "template", "pdf", "svg", "ps")

    # Axis labels: the displayed model axes, in metres
    ax_names = "xyz"
    if case_ == "2D":
        ax.set_xlabel(f"{ax_names[non_zero_axes[0]]} (m)")
        ax.set_ylabel(f"{ax_names[non_zero_axes[1]]} (m)")
    else:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.view_init(elev=20, azim=30)
    for side in ("top", "right"):
        if case_ == "2D":
            ax.spines[side].set_visible(False)

    if n_frames == 1:  # standing
        if title:
            ax.set_title(title)
        plt.tight_layout()
        if show:
            plt.show()

    if n_frames > 1:
        update = _create_update_func(
            anim_joint_positions,
            anim_marker_positions,
            anim_exp_markers,
            joints,
            site_artists,
            exp_site_artists,
            segments,
            connections,
            case_,
            non_zero_axes,
            dt,
            ax,
            model,
            hascontact,
            contact_plot_objects,
            hasmuscles,
            muscle_plot_objects,
            notebook=notebook,
        )
        # Only add legend for multi-frame animations to avoid clutter in standing
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(loc="best")

        interval_ms = dt * 1000 / playback_speed  # real-time playback: dt seconds per frame, scaled by playback_speed
        ani = animation.FuncAnimation(
            fig,
            update,
            frames=np.arange(n_frames),
            interval=interval_ms,
            blit=False,
        )

        if title:
            fig.suptitle(title)
        if notebook:
            # Render inline in Jupyter: convert to HTML5 video and display.
            plt.close(fig)  # prevent a duplicate blank interactive window
            from IPython.display import HTML, display
            display(HTML(ani.to_jshtml()))
            return ani
        if show:
            plt.show()
        return ani
