"""
Compact solution summaries: build, store, reload and plot.

A summary is a plain dictionary of NumPy arrays and numbers (joint angles, vertical contact forces, muscle activations,
objective terms, solver status). It can be pickled and plotted without the model, which is how the gallery examples
show the result of a multi-hour solve in seconds.
"""
import os
import pickle

import jax
import numpy as np

from biosym.ocp.utils.prior_guess import muscle_model


def summarize_solution(ocp, solution):
    """
    Reduce a solution to the arrays and numbers needed for a summary figure.

    Parameters
    ----------
    ocp : biosym.ocp.collocation.Collocation
        The solved problem (provides the model and the state bounds).
    solution : biosym.ocp.utils.problem.Solution
        Return value of ``ocp.solve()``.

    Returns
    -------
    dict
        ``coordinates`` (names), ``q`` (nodes x coordinates), ``q_lo``/``q_hi`` (bounds of the first node), ``bodies``
        and ``vertical`` (nodes x bodies, vertical contact force in body weights; empty without a contact law),
        ``activation`` (muscle activations of the first node, empty without muscles), ``dur``, ``speed``, ``status``,
        ``objective``, ``terms`` and ``solve_seconds``.
    """
    model, states = ocp.model, solution.states
    q = np.atleast_2d(np.asarray(states.q))
    bodies, vertical = [], np.zeros((q.shape[0], 0))
    if getattr(model, "gc_model", None) is not None:
        bodies = [str(b) for b in model.gc_model.bodies]
        node_states = states if np.asarray(states.q).ndim > 1 else jax.tree_util.tree_map(lambda a: a[None], states)
        law = jax.vmap(lambda node: model.gc_model.law(node, model.default_constants, model))(node_states)
        vertical = np.asarray(law)[:, :, 1]
    muscles = muscle_model(model)
    activation = np.zeros(0)
    if muscles is not None:
        activation = np.asarray(states.actuator_model).reshape(q.shape[0], -1)[0][np.asarray(muscles.idx["a"])]
    bounds = ocp.settings["bounds"]
    glob = solution.globals
    return {"coordinates": [str(n).removeprefix("q_") for n in model.coordinates.names], "q": q,
            "q_lo": np.asarray(bounds["min"].q).reshape(-1, q.shape[1])[0],
            "q_hi": np.asarray(bounds["max"].q).reshape(-1, q.shape[1])[0],
            "bodies": bodies, "vertical": vertical, "activation": activation,
            "dur": float(getattr(glob, "dur", 0.0)), "speed": float(getattr(glob, "speed", 0.0)),
            "status": int(solution.info["status"]), "objective": float(solution.info["obj_val"]),
            "terms": dict(solution.objective_values), "solve_seconds": float(solution.info["wall_time_solve"])}


def summarize_states(ocp, states):
    """
    Summarize states that are not a solution, for example an initial guess.

    Parameters
    ----------
    ocp : biosym.ocp.collocation.Collocation
        The problem (provides the model and the state bounds).
    states : biosym.utils.states.States
        States with the node layout of the problem, for example ``make_prior_guess(...)["states"]``.

    Returns
    -------
    dict
        Same layout as :func:`summarize_solution`, with status 0, objective 0 and no objective terms.
    """
    from types import SimpleNamespace

    info = {"status": 0, "obj_val": 0.0, "wall_time_solve": 0.0}
    return summarize_solution(ocp, SimpleNamespace(states=states, globals=None, info=info, objective_values={}))


def save_summary(summary, path):
    """
    Pickle a summary, creating the folder if needed.

    Parameters
    ----------
    summary : dict
        Return value of :func:`summarize_solution`.
    path : str
        Target file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(summary, file)


def load_summary(path):
    """
    Load a pickled summary.

    Parameters
    ----------
    path : str
        File written by :func:`save_summary`.

    Returns
    -------
    dict or None
        The summary, or ``None`` if the file does not exist.
    """
    if not os.path.exists(path):
        return None
    with open(path, "rb") as file:
        return pickle.load(file)


def plot_summary(summary, title=None):
    """
    Plot a summary: joint angles, contact forces, muscle activations and objective terms.

    A single-node summary (standing) shows the joint angles inside their bounds, the vertical force per contact body
    and the sorted muscle activations. A multi-node summary (a movement) shows hip, knee and ankle angles of the right
    (blue) and left (orange) leg, the vertical contact force per side, the pelvis height and the objective terms.

    Parameters
    ----------
    summary : dict
        Return value of :func:`summarize_solution` or :func:`load_summary`.
    title : str, optional
        Figure title; the default reports the IPOPT status and the solve time.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    q, names, bodies, vertical = summary["q"], summary["coordinates"], summary["bodies"], summary["vertical"]
    color = {"r": "tab:blue", "l": "tab:orange"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout="constrained")
    axes = axes.ravel()
    t = np.linspace(0, summary["dur"], q.shape[0])
    if q.shape[0] == 1:
        rows = [i for i, n in enumerate(names) if not n.startswith("pelvis_t")
                and summary["q_hi"][i] - summary["q_lo"][i] > 1e-9]
        y = np.arange(len(rows))[::-1]
        for yk, i in zip(y, rows):
            c = color.get(names[i][-1], "0.35") if names[i][-2] == "_" else "0.35"
            axes[0].plot(np.degrees([summary["q_lo"][i], summary["q_hi"][i]]), [yk, yk], color="0.88", lw=5, zorder=1)
            axes[0].plot(np.degrees(q[0, i]), yk, "o", color=c, ms=5, zorder=2)
        axes[0].set_yticks(y, [names[i] for i in rows], fontsize=6)
        axes[0].set_xlabel("angle [deg]")
        axes[0].set_title("joint angles inside their bounds")
        axes[1].bar([b.replace("calcn", "foot") for b in bodies], vertical[0], color="0.45")
        axes[1].tick_params(axis="x", rotation=60, labelsize=7)
        axes[1].set_title(f"vertical contact force, sum {vertical[0].sum():.2f} BW")
        axes[2].bar(range(len(summary["activation"])), np.sort(summary["activation"])[::-1], color="tab:red", width=1)
        axes[2].set_title("muscle activations (sorted)")
        axes = axes[3:]
    else:
        for ax, joint in zip(axes[:3], ["hip_flexion", "knee_angle", "ankle_angle"]):
            for s in "rl":
                ax.plot(t, np.degrees(q[:, names.index(f"{joint}_{s}")]), color=color[s])
            ax.set(title=joint.replace("_", " "), ylabel="deg", xlabel="time [s]")
        for s in "rl":
            cols = [i for i, b in enumerate(bodies) if b.endswith("_" + s)]
            axes[3].plot(t, vertical[:, cols].sum(axis=1), color=color[s])
        axes[3].set(title="vertical contact force", ylabel="body weights", xlabel="time [s]")
        axes[4].plot(t, q[:, names.index("pelvis_ty")], color="0.3")
        axes[4].set(title="pelvis height", ylabel="m", xlabel="time [s]")
        axes = axes[5:]
    terms = summary["terms"]
    axes[0].barh(list(terms), list(terms.values()), color="0.5")
    axes[0].set_title(f"objective terms (total {summary['objective']:.3g})")
    for ax in axes[1:]:
        ax.remove()
    fig.suptitle(title or f"IPOPT status {summary['status']}, {summary['solve_seconds'] / 60:.1f} min")
    return fig
