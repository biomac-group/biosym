"""
Play back a biosym state trajectory using OpenSim's own 3D visualizer
(`opensim.VisualizerUtilities`, OpenSim >= 4.5), instead of biosym's custom
matplotlib stick-figure plot (`biosym.visualization.stickfigure`). Renders the
model's real geometry (meshes/wrapping surfaces where available), not a stick
figure.

Only usable for models actually backed by an OpenSim file: `model.osim_file`
(set in `BiosymModel.__init__`) must be non-None. That's true for a model
built directly from a `.osim` file, or from a `.yaml` wrapper whose
`model.name` points at one (e.g. layering a biosym ground-contact/actuator
XML onto an OpenSim base model) -- but not for MuJoCo-XML-based models, which
have no `osim.Model` counterpart to visualize with.

Two *separate* OpenSim installs matter here, and callers should not conflate them:

  * the pip `opensim` package, needed to build/write a motion table at all
    (`is_available`);
  * the OpenSim **GUI** desktop application, which is what actually renders
    (`find_gui`). OpenSim 4.6's browser-based viewer lives there -- the Python
    bindings expose no offscreen render, image capture, or glTF export, only the
    blocking SimTK window used by `show_motion`.

So the intended pipeline for a headless script is: `write_motion_file(...)` and
then `open_in_gui(...)`, both of which degrade to a printed message rather than
an exception when the corresponding piece is missing.
"""

import glob
import os
import platform
import shutil
import subprocess

import numpy as np

try:
    import opensim as osim
except ImportError:
    osim = None


def is_available(model=None):
    """Whether an OpenSim motion table can be built here: the `opensim` package
    imported, and (if `model` is given) that model is backed by a .osim file.

    The non-raising counterpart to `_require_osim_model`, so callers can skip
    visualization cleanly instead of catching.
    """
    if osim is None:
        return False
    if model is not None and getattr(model, "osim_file", None) is None:
        return False
    return True


def _require_osim_model(model):
    if osim is None:
        raise ImportError("The 'opensim' package is required for biosym.visualization.opensim_viewer.")
    if getattr(model, "osim_file", None) is None:
        raise ValueError(
            "opensim_viewer requires a model backed by an OpenSim (.osim) file -- "
            "either built directly from one, or from a .yaml wrapper whose "
            "model.name points at one. This model has no model.osim_file."
        )


def states_to_table(model, batched_states, dt, n_frames=None):
    """Build an osim.TimeSeriesTable of raw OpenSim coordinate values (radians)
    from a batched biosym `States` (as returned by `biosym.utils.states.concatenate`),
    with columns labeled to match the underlying .osim's own coordinate names.

    biosym coordinate names are "q_<name>" (see model.py, where a flat joint's
    biosym coordinate name is built as f"q_{joint['name']}", and joint['name']
    is the original OpenSim coordinate name for CustomJoint/UniversalJoint-
    derived DOFs) -- so the raw OpenSim name is recovered by stripping the
    "q_" prefix.

    n_frames : int, optional
        Repeat a *single*-pose trajectory this many times, at spacing `dt`, so
        it plays as a static motion over a real time range. Single-node
        (`nnodes: 1`) equilibrium solves produce exactly one row, which the GUI
        has nothing to scrub through. Ignored (and rejected) for trajectories
        that already have more than one frame.
    """
    _require_osim_model(model)
    labels = [n[2:] if n.startswith("q_") else n for n in model.coordinates.names]
    q_traj = np.asarray(batched_states.q)

    if n_frames is not None:
        if q_traj.shape[0] != 1:
            raise ValueError(
                f"n_frames is only for holding a single pose; got a trajectory with "
                f"{q_traj.shape[0]} frames."
            )
        q_traj = np.repeat(q_traj, n_frames, axis=0)

    times = np.arange(q_traj.shape[0]) * dt

    table = osim.TimeSeriesTable()
    table.setColumnLabels(labels)
    for t, row in zip(times, q_traj):
        table.appendRow(float(t), osim.RowVector(row.tolist()))
    # biosym stores angles in radians. Without this, consumers that branch on
    # osim.Storage.isInDegrees() (the OpenSim GUI, the glTF converters) are
    # guessing at the units of every rotational column.
    table.addTableMetaDataString("inDegrees", "no")
    return table


def write_motion_file(model, batched_states, dt, filepath, n_frames=None):
    """Write a .mot motion file (openable in the OpenSim GUI / OpenSim Creator)
    from a batched biosym state trajectory. Returns the table that was written."""
    table = states_to_table(model, batched_states, dt, n_frames=n_frames)
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    osim.STOFileAdapter.write(table, filepath)
    return table


# Version of the OpenSim GUI that introduced the browser-based viewer; older
# GUIs still open the same .mot, just in the legacy visualizer.
BROWSER_VIEWER_MIN_VERSION = (4, 6)


def _gui_candidates():
    """(path, version_tuple) for every OpenSim GUI install found, newest first."""
    system = platform.system()
    if system == "Darwin":
        patterns = ["/Applications/OpenSim *"]
    elif system == "Windows":
        patterns = [r"C:\OpenSim *", r"C:\Program Files\OpenSim *"]
    else:
        patterns = ["/opt/opensim*", os.path.expanduser("~/opensim*")]

    found = []
    for pattern in patterns:
        for path in glob.glob(pattern):
            tail = os.path.basename(path).split()[-1]
            try:
                version = tuple(int(part) for part in tail.split("."))
            except ValueError:
                version = (0,)
            found.append((path, version))
    return sorted(found, key=lambda pv: pv[1], reverse=True)


def find_gui(min_version=None):
    """Locate the newest installed OpenSim **GUI** application.

    This is a separate install from the pip `opensim` package -- having one says
    nothing about the other. Returns `(path, version_tuple)`, or None if nothing
    matching was found.

    min_version : tuple, optional
        Only return an install at least this version, e.g.
        `BROWSER_VIEWER_MIN_VERSION` when the browser-based viewer specifically
        is required.
    """
    for path, version in _gui_candidates():
        if min_version is None or version >= min_version:
            return path, version
    return None


def open_in_gui(osim_file, mot_file):
    """Hand a model + motion off to the OpenSim GUI for rendering.

    Never raises and never blocks: if no GUI is installed, or it predates the
    browser-based viewer, this prints what to do instead. Returns True if a GUI
    was actually launched.

    The Python bindings cannot render to a file, so the GUI is the only route to
    a picture -- see this module's docstring.
    """
    newest = find_gui()
    if newest is None:
        print(
            "OpenSim GUI not found -- wrote the motion file only.\n"
            f"  To view: install OpenSim {'.'.join(map(str, BROWSER_VIEWER_MIN_VERSION))}+ "
            "(https://simtk.org/frs/?group_id=91), open\n"
            f"    {osim_file}\n"
            f"  then load the motion\n"
            f"    {mot_file}"
        )
        return False

    path, version = newest
    if version < BROWSER_VIEWER_MIN_VERSION:
        print(
            f"Found OpenSim GUI {'.'.join(map(str, version))} at {path}, which predates the "
            f"browser-based viewer (OpenSim {'.'.join(map(str, BROWSER_VIEWER_MIN_VERSION))}+). "
            "It will still play the motion in the legacy visualizer."
        )

    if platform.system() == "Darwin":
        app = glob.glob(os.path.join(path, "*.app"))
        if app:
            subprocess.Popen(["open", "-a", app[0], mot_file])
            print(f"Launched {os.path.basename(app[0])}; load {osim_file} first if it is not already open.")
            return True

    launcher = shutil.which("opensim") or shutil.which(os.path.join(path, "bin", "opensim"))
    if launcher:
        subprocess.Popen([launcher, mot_file])
        print(f"Launched {launcher}; load {osim_file} first if it is not already open.")
        return True

    print(f"Found an OpenSim GUI at {path} but no launcher to run.\n  Open {osim_file}, then load {mot_file}.")
    return False


def add_geometry_search_paths(*dirs):
    """Register extra directories for OpenSim's mesh (.vtp/.obj) lookup.

    Models routinely reference meshes by bare filename, expecting them beside
    the .osim in a Geometry/ folder. When they are not there -- as for
    Rajagopal2016, whose meshes ship with the OpenSim GUI install -- OpenSim
    silently renders bare frames instead. Any installed GUI's stock Geometry
    directory is registered automatically in addition to `dirs`.
    """
    if osim is None:
        return
    for directory in dirs:
        if directory and os.path.isdir(directory):
            osim.ModelVisualizer.addDirToGeometrySearchPaths(directory)

    for path, _version in _gui_candidates():
        for pattern in ("*.app/Contents/Resources/opensim/Geometry", "Geometry", "share/opensim/Geometry"):
            for stock in glob.glob(os.path.join(path, pattern)):
                osim.ModelVisualizer.addDirToGeometrySearchPaths(stock)


def show_motion(model, batched_states, dt, n_frames=None, geometry_dirs=()):
    """Play a batched biosym state trajectory back in OpenSim's interactive
    SimTK visualizer window, using the real model geometry.

    Loads a fresh osim.Model from model.osim_file (independent of biosym's own
    internal representation) since VisualizerUtilities.showMotion needs an
    actual osim.Model to render. BLOCKS until the user closes the window --
    call this from an interactive terminal with a real display, not from an
    automated/headless context.
    """
    _require_osim_model(model)
    add_geometry_search_paths(*geometry_dirs)
    table = states_to_table(model, batched_states, dt, n_frames=n_frames)
    osim_model = osim.Model(model.osim_file)
    osim.VisualizerUtilities.showMotion(osim_model, table)
