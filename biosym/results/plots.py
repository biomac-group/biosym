"""
Figures for a ResultData: one multi-page PDF by default (`<stem>_plots.pdf`),
or one file per group with plot_format="png"/"svg".

Groups
------

.. code-block:: text

  summary       one page: key numbers, objective terms, constraint margins,
                actuator use, what limits the solution
  kinematics    coordinates (static: posture against the joint ranges)
  velocities    generalized velocities                      (trajectories)
  accelerations generalized accelerations                   (trajectories)
  kinetics      actuator generalized forces with passive forces
  controls      actuator controls as a fraction of strength (+ heat map)
  muscles       muscle activations, fiber and tendon forces (muscle models)
  power         actuator joint power                        (trajectories)
  contacts      contact forces per limb, friction use, stance diagram
                (static: load per contact)
  gait          footfall (Hildebrand) diagram per limb and contact
  stick         stick figure: the pose (static) or a strobe of the cycle
  tracking      simulation vs experimental angles and GRFs (tracking=...)
  convergence   objective terms, constraint violations and IPOPT's
                infeasibilities per logged iteration

Trajectories are drawn over the FULL cycle: a half-cycle window is extended
by its mirror image, so right (solid) and left (dashed) both show one whole
stride on a 0-100 % axis. Static (single-node) solutions get bar and range
charts instead of one-point line plots.

Matplotlib is switched to Agg only for the duration of a call and restored
afterwards, so importing or calling this never breaks an interactive session.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil

import numpy as np

from .data import lr_pairs, mirror_index, safe, side_key

PLOT_GROUPS = ("summary", "kinematics", "velocities", "accelerations", "kinetics", "controls",
               "muscles", "power", "contacts", "gait", "stick", "tracking", "convergence")
DEFAULT_PLOTS = ("summary", "kinematics", "kinetics", "contacts", "gait")

STYLE = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6, "lines.linewidth": 1.4,
    "figure.titlesize": 11, "figure.titleweight": "bold", "axes.titlepad": 4,
    "savefig.dpi": 150, "figure.dpi": 100,
}
C_SIDE = {"r": "#1f77b4", "l": "#d62728", None: "#333333"}
LS_SIDE = {"r": "-", "l": "--", None: "-"}
C_PASSIVE = "#8c8c8c"
C_BOUND = "#9a9a9a"
TYPE_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf")


@contextlib.contextmanager
def agg_backend():
    import matplotlib
    previous = matplotlib.get_backend()
    switched = previous.lower() != "agg"
    if switched:
        import matplotlib.pyplot as plt
        plt.close("all")
        matplotlib.use("Agg", force=True)
    try:
        yield
    finally:
        if switched:
            import matplotlib.pyplot as plt
            plt.close("all")
            safe(lambda: matplotlib.use(previous, force=True))


# ======================================================================
# shared helpers
# ======================================================================
def _plt():
    import matplotlib.pyplot as plt
    return plt


def _pretty(name):
    s = name[2:] if name.startswith("q_") else name
    s = re.sub(r"(_act|_actuator)$", "", s)
    return s.replace("_", " ").strip()


def _pair_title(disp):
    """'hip_rz' -> 'hip'; keeps the dof for translations."""
    s = re.sub(r"_r[xyz]$", "", disp)
    s = re.sub(r"(_act|_actuator)$", "", s)
    return s.replace("_", " ").strip()


def _panels(names, keep=None):
    """[(title, [(index, side)])]: unpaired first, then left/right pairs."""
    pairs = lr_pairs(names)
    paired = {i for _, r, l in pairs for i in (r, l)}
    out = [(_pretty(names[i]), [(i, None)]) for i in range(len(names)) if i not in paired]
    out += [(_pair_title(d), [(r, "r"), (l, "l")]) for d, r, l in pairs]
    if keep is not None:
        out = [p for p in out if any(keep(i) for i, _ in p[1])]
    return out


def _grid(n, ncols=4, w=3.0, h=2.0):
    plt = _plt()
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows + 0.9),
                             squeeze=False, sharex=True)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n], axes


def _finish(fig, title, handles=None, labels=None, top=None):
    """Title top-left, one legend top-right, tight layout below both."""
    fig.suptitle(title, x=0.01, ha="left")
    if handles:
        fig.legend(handles, labels, loc="upper right", ncol=min(len(handles), 6),
                   bbox_to_anchor=(0.995, 0.995))
    if top is None:
        top = 1.0 - 0.42 / fig.get_size_inches()[1]     # ~0.4 inch header band
    fig.tight_layout(rect=(0, 0, 1, top))
    return fig


def cycle_view(data, X, names=None, shift=False):
    """(x, X, xlabel) over what is drawn: the full cycle for periodic
    trajectories (a half-cycle window extended by its mirror), else time.
    names gives the left/right pairing of axis 1; shift moves the forward
    translation on (coordinates only)."""
    if X is None:
        return None, None, None
    if data.is_static or not data.h:
        return np.arange(X.shape[0]), X, "node"
    if data.periodic:
        from .writers import _repeat_window
        perm = mirror_index(list(names)) if (names is not None and data.half_cycle) \
            else list(range(X.shape[1]))
        t, Y = _repeat_window(data, X, perm, n_cycles=1,
                              shift_axis=None if shift else False)
        x = 100 * t / t[-1] if t[-1] > 0 else t
        return x, Y, "% of stride" + (" (half stride mirrored)" if data.half_cycle else "")
    return data.time, X, "time (s)"


def _side_handles(extra=()):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C_SIDE["r"], ls="-"), Line2D([], [], color=C_SIDE["l"], ls="--")]
    lab = ["right", "left"]
    for color, ls, label in extra:
        h.append(Line2D([], [], color=color, ls=ls))
        lab.append(label)
    return h, lab


def _in_view(v, lo, hi, frac=0.6):
    span = max(hi - lo, 1e-12)
    return lo - frac * span <= v <= hi + frac * span


def _trace_figure(data, Y, title, ylabel_fn, names, overlay=None, bounds=None,
                  overlay_label="passive", ncols=4):
    """One panel per joint over the cycle; right solid, left dashed."""
    x, Yc, xl = cycle_view(data, Y, names)
    Oc = cycle_view(data, overlay, names)[1] if overlay is not None else None
    keep = lambda i: (np.nanmax(np.abs(Yc[:, i])) > 1e-9 or   # noqa: E731
                      (Oc is not None and np.nanmax(np.abs(Oc[:, i])) > 1e-9))
    panels = _panels(names, keep)
    if not panels:
        return None
    fig, axes, grid = _grid(len(panels), ncols)
    extra, used_bound = [], False
    for ax, (ttl, members) in zip(axes, panels):
        lo_v = np.nanmin([np.nanmin(Yc[:, i]) for i, _ in members])
        hi_v = np.nanmax([np.nanmax(Yc[:, i]) for i, _ in members])
        for i, side in members:
            ax.plot(x, Yc[:, i], LS_SIDE[side], color=C_SIDE[side])
            if Oc is not None and np.nanmax(np.abs(Oc[:, i])) > 1e-9:
                ax.plot(x, Oc[:, i], LS_SIDE[side], color=C_PASSIVE, lw=1.0)
        if bounds is not None:
            i0 = members[0][0]
            for b in bounds(i0):
                if b is not None and np.isfinite(b) and _in_view(b, lo_v, hi_v):
                    ax.axhline(b, color=C_BOUND, ls=":", lw=1.0)
                    used_bound = True
        ax.set_title(ttl)
        ax.set_ylabel(ylabel_fn(members[0][0]))
        ax.margins(x=0)
    for ax in axes[-min(len(axes), grid.shape[1]):]:
        ax.set_xlabel(xl)
    if Oc is not None:
        extra.append((C_PASSIVE, "-", overlay_label))
    if used_bound:
        extra.append((C_BOUND, ":", "bound"))
    h, lab = _side_handles(extra)
    return _finish(fig, title, h, lab)


def _y_disp(data, i, v):
    return np.degrees(v) if data.coord_kind[i] == "rot" else v


def _coord_matrix(data, X, deriv=""):
    return np.column_stack([_y_disp(data, i, X[:, i]) for i in range(X.shape[1])])


def _unit(data, i, deriv=""):
    base = "deg" if data.coord_kind[i] == "rot" else "m"
    return base + deriv


# ======================================================================
# static (single-node) figures
# ======================================================================
def _static_rows(data, names, values, keep=None):
    """[(label, index, side)] rows: unpaired first, then pairs as R / L rows."""
    rows = []
    for ttl, members in _panels(names, keep):
        for i, side in members:
            rows.append((ttl + (f" {side.upper()}" if side else ""), i, side))
    return rows


def _static_posture(data):
    plt = _plt()
    rot = [i for i, k in enumerate(data.coord_kind) if k == "rot"]
    names = data.coord_names
    rows = [r for r in _static_rows(data, names, None) if r[1] in rot]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for yk, (lab, i, side) in zip(y, rows):
        v = np.degrees(data.q[0, i])
        if data.q_bounds is not None:
            lo, hi = np.degrees(data.q_bounds[0][0, i]), np.degrees(data.q_bounds[1][0, i])
            if hi - lo > 1e-6:
                ax.plot([lo, hi], [yk, yk], color="#d9d9d9", lw=6, solid_capstyle="butt",
                        zorder=1)
                at = min(v - lo, hi - v) < 1e-3 * (hi - lo)
            else:
                at = False
        else:
            at = False
        ax.plot(v, yk, "o", color=C_SIDE[side], ms=6, zorder=3,
                mec="k" if at else C_SIDE[side], mew=1.4 if at else 0.5)
        ax.annotate(f"{v:.1f}{' (at bound)' if at else ''}", (v, yk), xytext=(6, -3),
                    textcoords="offset points", fontsize=6.5, color="#444")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("angle (deg); grey bar = allowed range")
    ax.grid(axis="y", alpha=0)
    trans = [f"{_pretty(n)} = {1000*data.q[0, i]:.1f} mm" for i, n in enumerate(names)
             if data.coord_kind[i] == "trans"]
    if trans:
        ax.set_title("; ".join(trans), fontsize=7, loc="left", color="#555")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=C_SIDE["r"]),
         Line2D([], [], marker="o", ls="", color=C_SIDE["l"]),
         Line2D([], [], marker="o", ls="", color=C_SIDE[None]),
         Line2D([], [], marker="o", ls="", mfc="w", mec="k", mew=1.4)]
    return _finish(fig, "Posture", h, ["right", "left", "unpaired", "at a bound"])


def _static_bars(data, values, names, title, xlabel, overlay=None, overlay_label=None,
                 ref=None, fmt="{:.2e}"):
    plt = _plt()
    keep = lambda i: abs(values[i]) > 1e-12 or (overlay is not None and abs(overlay[i]) > 1e-12)  # noqa: E731
    rows = _static_rows(data, names, values, keep)
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    hgt = 0.38 if overlay is not None else 0.7
    for yk, (lab, i, side) in zip(y, rows):
        ax.barh(yk + (hgt / 2 if overlay is not None else 0), values[i], hgt,
                color=C_SIDE[side], alpha=0.85)
        ax.annotate(fmt.format(values[i]), (values[i], yk + (hgt / 2 if overlay is not None else 0)),
                    xytext=(3 if values[i] >= 0 else -3, -2.5), textcoords="offset points",
                    ha="left" if values[i] >= 0 else "right", fontsize=6)
        if overlay is not None and abs(overlay[i]) > 0:
            ax.barh(yk - hgt / 2, overlay[i], hgt, color=C_PASSIVE, alpha=0.8)
    if ref is not None:
        vmax = max(float(np.nanmax(np.abs(values))), 1e-12)
        for r in ref:
            if abs(r) <= 1.6 * vmax:
                ax.axvline(r, color=C_BOUND, ls=":", lw=1)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", alpha=0)
    from matplotlib.patches import Patch
    h = [Patch(color=C_SIDE["r"]), Patch(color=C_SIDE["l"])]
    lab = ["right", "left"]
    if overlay is not None:
        h.append(Patch(color=C_PASSIVE))
        lab.append(overlay_label)
    return _finish(fig, title, h, lab)


# ======================================================================
# figure groups
# ======================================================================
def fig_kinematics(data):
    """Coordinates. Trajectory: q per node over the full stride (degrees for
    rotations, metres for translations; the forward translation is omitted),
    right solid / left dashed, dotted lines at the coordinate bounds when they
    are near the data. Static: the single-node angle of every rotational
    coordinate drawn on its allowed range (grey bar = lower..upper bound);
    circled = within 0.1 % of the range from a bound."""
    if data.is_static:
        return _static_posture(data)
    Y = _coord_matrix(data, data.q)
    def bounds(i):
        if data.q_bounds is None:
            return ()
        lo, hi = data.q_bounds[0][:, i].min(), data.q_bounds[1][:, i].max()
        if hi - lo < 1e-6:
            return ()
        return (_y_disp(data, i, lo), _y_disp(data, i, hi))
    # Coordinates are mirrored without the forward shift, so tx is skipped.
    from .metrics import forward_index
    Y = Y.copy()
    fi = forward_index(data)
    if fi is not None:
        Y[:, fi] = 0.0
    return _trace_figure(data, Y, "Coordinates", lambda i: _unit(data, i), data.coord_names,
                         bounds=bounds)


def fig_velocities(data):
    """Generalized velocities qd per node over the full stride."""
    if data.is_static or data.qd is None:
        return None
    return _trace_figure(data, _coord_matrix(data, data.qd), "Generalized velocities",
                         lambda i: _unit(data, i, "/s"), data.coord_names)


def fig_accelerations(data):
    """Generalized accelerations per node: the qdd state when the problem has
    one, else the backward difference (qd[k] - qd[k-1]) / h the dynamics use
    (undefined at node 0)."""
    if data.is_static or data.qdd is None:
        return None
    Y = np.nan_to_num(_coord_matrix(data, data.qdd))
    return _trace_figure(data, Y, "Generalized accelerations",
                         lambda i: _unit(data, i, "/s²"), data.coord_names)


def _force_unit(data, i):
    return "N·m" if data.coord_kind[i] == "rot" else "N"


def fig_kinetics(data):
    """Actuator generalized force per coordinate (torque actuators: control u
    * strength, mapped to the coordinate as in the dynamics; N.m or N), with
    the model's passive joint moment (range-limit exponential + damping +
    spring) in grey. Trajectory: instantaneous values per node over the full
    stride. Static: the values at the single node -- one equilibrium, not a
    sum or an average over time -- as horizontal bars (active colour,
    passive grey)."""
    if data.gen_force is None:
        return None
    pas = None if data.passive is None else data.passive["total"]
    if data.is_static:
        return _static_bars(data, data.gen_force[0], data.coord_names,
                            "Joint moments", "generalized force (N·m or N)",
                            overlay=None if pas is None else pas[0], overlay_label="passive")
    return _trace_figure(data, data.gen_force, "Actuator generalized forces",
                         lambda i: _force_unit(data, i), data.coord_names, overlay=pas,
                         overlay_label="passive")


def fig_power(data):
    """Actuator joint power = generalized force * qd per node (W); positive =
    the actuator does work on the joint."""
    if data.is_static or data.gen_force is None or data.qd is None:
        return None
    return _trace_figure(data, data.gen_force * data.qd, "Actuator joint power",
                         lambda i: "W", data.coord_names)


def fig_controls(data):
    """Actuator controls u per node (torque actuators: fraction of strength;
    dotted = control bounds) and, for trajectories, a heat map of |u| over the
    stride; muscle activations as a heat map. Static: bars of u at the node."""
    figs = []
    if data.controls is not None:
        names = list(data.actuator_names)
        if data.is_static:
            ref = None
            if data.control_bounds is not None:
                ref = sorted({float(data.control_bounds[1].max()), float(data.control_bounds[0].min())})
            figs.append(_static_bars(data, data.controls[0], names,
                                     "Actuator controls (fraction of strength)", "control u",
                                     ref=ref, fmt="{:.3f}"))
        else:
            def bounds(j):
                if data.control_bounds is None:
                    return ()
                return (float(data.control_bounds[0][j]), float(data.control_bounds[1][j]))
            figs.append(_trace_figure(data, data.controls, "Actuator controls (fraction of strength)",
                                      lambda j: "u", names, bounds=bounds))
            figs.append(_heatmap(data, data.controls, names, "Actuator controls |u|",
                                 absolute=True))
    if data.activations is not None and not data.is_static:
        figs.append(_heatmap(data, data.activations, list(data.activation_names),
                             "Muscle activations", absolute=False, vmax=1.0))
    figs = [f for f in figs if f is not None]
    return figs or None


def _heatmap(data, A, names, title, absolute=True, vmax=None):
    plt = _plt()
    x, Ac, xl = cycle_view(data, A, names)
    M = np.abs(Ac) if absolute else Ac
    fig, ax = plt.subplots(figsize=(9, 0.22 * len(names) + 1.6))
    im = ax.imshow(M.T, aspect="auto", origin="lower", interpolation="nearest", cmap="viridis",
                   vmin=0, vmax=vmax or max(float(np.nanmax(M)), 1e-12),
                   extent=(x[0], x[-1], -0.5, len(names) - 0.5))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([_pretty(n) for n in names], fontsize=6.5)
    ax.set_xlabel(xl)
    ax.grid(False)
    fig.colorbar(im, ax=ax, pad=0.01)
    return _finish(fig, title)


def _limb_styles(data):
    """{limb index: (color, linestyle, label)} -- colour by limb type (same
    attachment depth = same type), line style by side."""
    depths = sorted({g["depth"] for g in data.limbs if g["depth"] is not None})
    out = {}
    for j, g in enumerate(data.limbs):
        t = depths.index(g["depth"]) if g["depth"] in depths else j
        out[j] = (TYPE_COLORS[t % len(TYPE_COLORS)], LS_SIDE.get(g["side"], "-"),
                  _pretty(g["name"]))
    return out


def fig_muscles(data):
    """Muscle activations and fiber / tendon forces (N) per node over the full
    stride, one panel per muscle pair; needs a muscle actuator model."""
    if data.activations is None or data.is_static:
        return None
    names = list(data.activation_names)
    figs = [_trace_figure(data, data.activations, "Muscle activations", lambda j: "a", names)]
    if getattr(data, "muscle_force", None) is not None:
        figs.append(_trace_figure(data, data.muscle_force, "Muscle fiber forces",
                                  lambda j: "N", names[:data.muscle_force.shape[1]]))
    if getattr(data, "tendon_force", None) is not None:
        figs.append(_trace_figure(data, data.tendon_force, "Tendon forces",
                                  lambda j: "N", names[:data.tendon_force.shape[1]]))
    return [f for f in figs if f is not None] or None


def fig_contacts(data):
    """Contact forces from the contact model. Trajectory, over the full
    stride: vertical force per limb (sum of the limb's contacts, % BW) and the
    total (dotted = 100 %); fore-aft force per limb (+ = forward, i.e.
    propulsive); |horizontal| / vertical force per contact on loaded nodes
    (red dotted = friction coefficient: at it the contact slides); stance bars
    per limb. Static: vertical force per contact at the node (% BW)."""
    if data.contact_force is None:
        return None
    plt = _plt()
    F = data.contact_force
    W = data.weight
    Fv = data.up_sign * F[:, :, data.vertical_axis] / W * 100
    fwd = data.horizontal_axes[0]
    Fh = F[:, :, fwd] / W * 100
    names = list(data.contact_names)
    limbs = data.limbs or [dict(name=n, contacts=[c], side=(side_key(n) or (None, None))[1],
                                depth=None) for c, n in enumerate(names)]
    data_limbs = data.limbs
    data.limbs = limbs
    sty = _limb_styles(data)
    data.limbs = data_limbs
    if data.is_static:
        fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(names) + 1.8))
        y = np.arange(len(names))[::-1]
        color = {}
        for j, g in enumerate(limbs):
            for c in g["contacts"]:
                color[c] = sty[j][0]
        for yk, c in zip(y, range(len(names))):
            ax.barh(yk, Fv[0, c], 0.65, color=color.get(c, "#555"), alpha=0.85)
            ax.annotate(f"{Fv[0, c]:.1f} %", (Fv[0, c], yk), xytext=(3, -2.5),
                        textcoords="offset points", fontsize=6.5)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("vertical force (% body weight)")
        ax.grid(axis="y", alpha=0)
        split = "; ".join(f"{sty[j][2]} {Fv[0, g['contacts']].sum():.1f} %"
                          for j, g in enumerate(limbs))
        ax.set_title(f"total {Fv[0].sum():.1f} % BW, horizontal {np.abs(Fh[0]).sum():.2f} % BW  |  "
                     f"{split}", fontsize=7, loc="left", color="#555")
        return _finish(fig, "Contact loads")

    x, Fvc, xl = cycle_view(data, Fv, names)
    _, Fhc, _ = cycle_view(data, Fh, names)
    LV = np.stack([Fvc[:, g["contacts"]].sum(axis=1) for g in limbs], axis=1)
    LH = np.stack([Fhc[:, g["contacts"]].sum(axis=1) for g in limbs], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Fmag = np.linalg.norm(F[:, :, data.horizontal_axes], axis=2) / W * 100
        _, Fmc, _ = cycle_view(data, Fmag, names)
        ratio = np.where(Fvc > 100 * data.load_frac, Fmc / Fvc, np.nan)
    fig, axes = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 2.2, 2.2, 1.6]))
    for j in range(len(limbs)):
        c, ls, lab = sty[j]
        axes[0].plot(x, LV[:, j], ls, color=c, label=lab)
        axes[1].plot(x, LH[:, j], ls, color=c, label=lab)
    axes[0].plot(x, Fvc.sum(axis=1), color="k", lw=1.8, label="total")
    axes[0].axhline(100, color=C_BOUND, ls=":", lw=1)
    axes[0].set_ylabel("vertical (% BW)")
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylabel("fore-aft (% BW)\n+ = propulsive")
    for c in range(len(names)):
        j = next((k for k, g in enumerate(limbs) if c in g["contacts"]), 0)
        axes[2].plot(x, ratio[:, c], sty[j][1], color=sty[j][0], lw=1.0, alpha=0.85)
    mu = data.contact_mu[np.isfinite(data.contact_mu)] if data.contact_mu is not None else []
    if len(mu):
        axes[2].axhline(float(np.max(mu)), color="#d62728", ls=":", lw=1.2, label="friction μ")
        axes[2].legend(loc="upper right")
    axes[2].set_ylabel("|F_t| / F_n\n(loaded contacts)")
    _gait_bars(axes[3], data, x, limbs, sty, Fvc)
    axes[3].set_xlabel(xl)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for ax in axes:
        ax.margins(x=0)
    return _finish(fig, f"Contact forces ({data.contact_level} level)", top=0.95)


def _gait_bars(ax, data, x, limbs, sty, Fvc, per_contact=False):
    """Stance bars per limb (and optionally per contact) on axis ax."""
    loaded = Fvc > 100 * data.load_frac
    rows, labels, colors = [], [], []
    for j, g in enumerate(limbs):
        rows.append(loaded[:, g["contacts"]].any(axis=1))
        labels.append(sty[j][2])
        colors.append(sty[j][0])
        if per_contact and len(g["contacts"]) > 1:
            for c in g["contacts"]:
                rows.append(loaded[:, c])
                labels.append("   " + data.contact_names[c])
                colors.append(sty[j][0] + "80")
    dx = np.diff(x).mean() if len(x) > 1 else 1.0
    for k, (on, col) in enumerate(zip(rows, colors)):
        yk = len(rows) - 1 - k
        for a, b in _runs(on):
            ax.barh(yk, x[b - 1] - x[a] + dx, left=x[a] - dx / 2, height=0.7, color=col)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels[::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", alpha=0)
    ax.set_ylabel("stance")


def _runs(on):
    out, k = [], 0
    while k < len(on):
        if on[k]:
            s = k
            while k < len(on) and on[k]:
                k += 1
            out.append((s, k))
        else:
            k += 1
    return out


def fig_gait(data):
    """Footfall (Hildebrand) diagram over the full stride: a bar wherever a
    limb (dark) or one of its contacts (light) carries more than load_frac of
    body weight. Title: limb duty factor, limb phase, footfall sequence."""
    if data.is_static or data.contact_force is None:
        return None
    plt = _plt()
    names = list(data.contact_names)
    limbs = data.limbs or [dict(name=n, contacts=[c], side=None, depth=None)
                           for c, n in enumerate(names)]
    saved, data.limbs = data.limbs, limbs
    sty = _limb_styles(data)
    data.limbs = saved
    Fv = data.up_sign * data.contact_force[:, :, data.vertical_axis] / data.weight * 100
    x, Fvc, xl = cycle_view(data, Fv, names)
    nrows = len(limbs) + sum(len(g["contacts"]) for g in limbs if len(g["contacts"]) > 1)
    fig, ax = plt.subplots(figsize=(10, 0.32 * nrows + 1.8))
    _gait_bars(ax, data, x, limbs, sty, Fvc, per_contact=True)
    ax.set_xlabel(xl)
    ax.set_xlim(x[0], x[-1])
    g = (getattr(data, "metrics", None) or {}).get("gait", {})
    bits = []
    if "mean_limb_duty_factor" in g:
        bits.append(f"mean limb duty factor {g['mean_limb_duty_factor']:.2f}")
    if "limb_phase" in g:
        bits.append(f"limb phase {g['limb_phase']:.2f} ({g.get('sequence', '')})")
    if "footfall_sequence" in g:
        bits.append("sequence " + " → ".join(_pretty(s) for s in g["footfall_sequence"]))
    if bits:
        ax.set_title("   |   ".join(bits), fontsize=7, loc="left", color="#555")
    return _finish(fig, "Footfall diagram")


def fig_stick(data):
    """Stick figure from the model's forward kinematics (body origins and
    sites, joined along the body tree). Static: the pose with the vertical
    contact forces as arrows. Trajectory: ~12 evenly spaced frames over the
    full stride at their true forward positions (colour = time)."""
    vis = data.vis_full if getattr(data, "vis_full", None) is not None else getattr(data, "vis", None)
    if vis is None:
        return None
    plt = _plt()
    P, segs, (a0, a1) = vis["points"], vis["segments"], vis["plane"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    if data.is_static or P.shape[0] == 1:
        frames, alphas = [0], [1.0]
    else:
        k = min(12, P.shape[0])
        frames = np.linspace(0, P.shape[0] - 1, k).round().astype(int)
        alphas = np.linspace(0.25, 1.0, len(frames))
    cmap = plt.get_cmap("viridis")
    for f, al in zip(frames, alphas):
        col = "#222222" if len(frames) == 1 else cmap(0.85 * f / max(P.shape[0] - 1, 1))
        for a, b in segs:
            ax.plot([P[f, a, a0], P[f, b, a0]], [P[f, a, a1], P[f, b, a1]], color=col,
                    lw=1.6, alpha=al, solid_capstyle="round")
        ax.plot(P[f, :, a0], P[f, :, a1], "o", color=col, ms=2.2, alpha=al)
    if data.is_static and data.contact_force is not None and data.contact_pos is not None:
        F = data.contact_force[0]
        scale = 0.25 * np.ptp(P[0, :, a1]) / max(data.weight, 1e-12)
        for c in range(F.shape[0]):
            p = data.contact_pos[0, c]
            if F[c, a1] * data.up_sign > 1e-6 * data.weight:
                ax.annotate("", xy=(p[a0] + scale * F[c, a0], p[a1] + scale * F[c, a1]),
                            xytext=(p[a0], p[a1]),
                            arrowprops=dict(arrowstyle="-|>", color="#2ca02c", lw=1.2))
    lo = P[:, :, [a0, a1]].reshape(-1, 2).min(0)
    hi = P[:, :, [a0, a1]].reshape(-1, 2).max(0)
    pad = 0.06 * (hi - lo).max()
    ax.axhspan(min(lo[1], 0) - 3 * pad, 0, color="#e6e6e6", zorder=0)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(min(lo[1], 0) - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("m")
    ax.set_ylabel("m")
    ax.grid(alpha=0.15)
    ttl = "Pose" if len(frames) == 1 else "Stick figure over one stride (colour: purple = start, yellow = end)"
    return _finish(fig, ttl)


def fig_tracking(data):
    """Simulation (blue) against the segmented, averaged experimental cycle
    (grey) for every matched coordinate and GRF component; RMSE in the
    title; dotted lines separate concatenated trials."""
    tr = getattr(data, "tracking", None)
    if not tr:
        return None
    items = [(k, e) for k, e in tr["coords"].items()] + [(k, e) for k, e in tr["grf"].items()]
    if not items:
        return None
    err = (getattr(data, "metrics", None) or {}).get("tracking", {})
    fig, axes, grid = _grid(len(items), ncols=3, w=3.6, h=2.2)
    for ax, (k, e) in zip(axes, items):
        ax.plot(e["x"], e["exp"], color="#555", lw=2.4, alpha=0.45)
        ax.plot(e["x"], e["sim"], color=C_SIDE["r"], lw=1.3)
        for s in tr.get("separators", []):
            ax.axvline(s, color="k", ls=":", lw=0.8, alpha=0.4)
        st = err.get("coordinates", {}).get(k) or err.get("grf", {}).get(k)
        ax.set_title(f"{_pretty(k)}" + (f"  (RMSE {st['rmse']:.2g} {st['unit']})" if st else ""))
        ax.set_ylabel(e.get("unit", ""))
        ax.margins(x=0)
    for ax in axes[-min(len(axes), grid.shape[1]):]:
        ax.set_xlabel("% of cycle" + (" (trials concatenated)" if tr.get("n_trials", 1) > 1 else ""))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#555", lw=2.4, alpha=0.45), Line2D([], [], color=C_SIDE["r"])]
    return _finish(fig, "Tracking: simulation vs experiment", h, ["experiment", "simulation"])


def fig_convergence(data):
    """From the iteration log: weighted objective terms (and their total),
    constraint violation per constraint (sum of bound violations of its rows),
    IPOPT inf_pr / inf_du / mu, all on log scales; restoration phases
    shaded."""
    df = getattr(data, "iterations", None)
    if df is None or len(df) == 0:
        data.warnings.append("convergence plot requested but nothing was logged "
                             "(set settings.enable_logging: true)")
        return None
    plt = _plt()
    it = df["iteration"].to_numpy()
    cols = [c for c in df.columns if c != "iteration"]
    obj = [c for c in cols if not c.startswith(("Constraint_", "IPOPT_")) and c != "Total"]
    con = [c for c in cols if c.startswith("Constraint_")]
    ipo = [c for c in ("IPOPT_inf_pr", "IPOPT_inf_du", "IPOPT_mu") if c in cols]
    panels = [p for p in (("Objective terms (weighted)", obj, True),
                          ("Constraint violation", con, False),
                          ("IPOPT", ipo, False)) if p[1]]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.0 * len(panels)), sharex=True,
                             squeeze=False)
    floor = 1e-12
    for ax, (title, names, total) in zip(axes[:, 0], panels):
        for c in names:
            v = df[c].to_numpy(dtype=float)
            if not np.any(v > floor):
                continue
            label = c.replace("Constraint_", "").replace("IPOPT_", "")
            ax.plot(it, np.maximum(v, floor), lw=1.2, label=label)
        if total and len(names) > 1:
            ax.plot(it, np.maximum(df[names].sum(axis=1).to_numpy(dtype=float), floor),
                    "k", lw=2.0, label="total")
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.3, which="both")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[-1, 0].set_xlabel("IPOPT iteration")
    if "IPOPT_restoration" in df.columns:
        rest = df["IPOPT_restoration"].to_numpy(dtype=float) > 0
        for a, b in _runs(rest):
            for ax in axes[:, 0]:
                ax.axvspan(it[a], it[b - 1], color="#ffcc80", alpha=0.35, lw=0)
    return _finish(fig, "Optimization convergence (orange: restoration phase)")


def fig_summary(data):
    """One page: key numbers, weighted objective terms with shares, the
    smallest margin of every inequality constraint (red = active rows), and
    peak (light) / rms (dark) |u| of the most used actuators.

    Laid out with matplotlib's constrained layout, so tick labels (long
    constraint and objective names) and value annotations stay inside the
    page; each bar axis gets head room for its annotations."""
    met = getattr(data, "metrics", None) or {}
    plt = _plt()
    fig = plt.figure(figsize=(11, 7.6))
    if safe(lambda: fig.set_layout_engine("constrained", w_pad=0.08, h_pad=0.08,
                                          wspace=0.06, hspace=0.08)) is None \
            and fig.get_layout_engine() is None:
        fig.subplots_adjust(left=0.17, right=0.97, top=0.9, bottom=0.07, wspace=0.75, hspace=0.38)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    # --- key numbers
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    s, o, c = met.get("solver", {}), met.get("objectives", {}), met.get("constraints", {})
    lines = [f"status {s.get('status')}  ({'converged' if s.get('converged') else 'NOT CONVERGED'})",
             f"objective {o.get('total', float('nan')):.4e}",
             f"worst constraint violation {c.get('max_violation', float('nan')):.1e}"]
    if "final_inf_du" in s:
        lines.append(f"final inf_pr {s.get('final_inf_pr', float('nan')):.1e}, "
                     f"inf_du {s['final_inf_du']:.1e}")
    if "wall_time_total" in s:
        lines.append(f"wall time {s['wall_time_total']:.0f} s")
    t = met.get("timing", {})
    if t:
        lines.append(f"speed {t.get('prescribed_speed')} m/s, stride {t.get('cycle_duration_s', 0):.3f} s, "
                     f"{t.get('cycle_length_m', 0)*1000:.1f} mm")
    g = met.get("gait", {})
    if g.get("mean_limb_duty_factor") is not None:
        lines.append(f"mean limb duty factor {g['mean_limb_duty_factor']:.2f}")
    if g.get("limb_phase") is not None:
        lines.append(f"limb phase {g['limb_phase']:.2f} -- {g.get('sequence', '')}")
    ct = met.get("contacts", {})
    if ct.get("load_by_limb_pct_bw"):
        lines.append("load: " + ", ".join(f"{_pretty(k)} {v:.0f}%" for k, v in
                                          ct["load_by_limb_pct_bw"].items()))
    e = met.get("energetics", {})
    if e.get("cost_of_transport_positive") is not None:
        lines.append(f"mechanical CoT+ {e['cost_of_transport_positive']:.2f}")
    b = met.get("binding", {})
    if b.get("summary"):
        lines += ["", "limits reached:"] + ["  " + x.strip() for x in b["summary"].split(",")]
    if data.warnings:
        lines += ["", f"{len(data.warnings)} warning(s) -- see the report"]
    import textwrap
    wrapped = []
    for ln in lines:
        wrapped += textwrap.wrap(ln, 60, subsequent_indent="  ") or [""]
    ax.text(0, 1, "\n".join(wrapped), va="top", ha="left", fontsize=7.5, family="monospace",
            transform=ax.transAxes)
    ax.set_title("Solution", loc="left", fontweight="bold")
    # --- objective terms
    ax = fig.add_subplot(gs[0, 1])
    terms = o.get("terms", {})
    if terms:
        names = list(terms)
        vals = [terms[n]["weighted"] or 0 for n in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, 0.55, color="#4c72b0")
        for yk, v, n in zip(y, vals, names):
            sh = terms[n].get("share")
            ax.annotate(f"{v:.3e}" + (f"  ({100*sh:.0f}%)" if sh is not None else ""),
                        (v, yk), xytext=(3, -2.5), textcoords="offset points", fontsize=6.5)
        vmax = max([abs(v) for v in vals] + [1e-30])
        ax.set_xlim(min(0.0, min(vals)), 1.45 * vmax)     # head room for the labels
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.grid(axis="y", alpha=0)
    ax.set_title("Objective terms (weighted)", loc="left", fontweight="bold")
    # --- inequality constraint margins
    ax = fig.add_subplot(gs[1, 0])
    rows = [(n, r) for n, r in c.get("terms", {}).items() if "min_margin" in r]
    if rows:
        floor = 1e-10
        y = np.arange(len(rows))[::-1]
        mm = np.array([max(r["min_margin"], floor) for _, r in rows])
        cols = ["#d62728" if r.get("n_active") else "#7f7f7f" for _, r in rows]
        ax.barh(y, mm - 0.5 * floor, left=0.5 * floor, color=cols)
        ax.set_xscale("log")
        for k, (n, r) in enumerate(rows):
            if r.get("n_active"):
                txt, col = f"{r['n_active']}/{r['rows']} active", "#d62728"
            else:
                txt, col = f"{r['min_margin']:.1e}", "#555"
            ax.annotate(txt, (mm[k], y[k]), xytext=(3, -2.5), textcoords="offset points",
                        fontsize=6.5, color=col)
        ax.set_xlim(0.5 * floor, max(float(mm.max()) * 30, 1e-6))
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(y)
        ax.set_yticklabels([n for n, _ in rows])
        ax.set_xlabel("smallest margin of the constraint's rows (scaled residual)")
        ax.grid(axis="y", alpha=0)
    ax.set_title("Inequality constraints: smallest margin (red = active)", loc="left",
                 fontweight="bold")
    # --- actuator use
    ax = fig.add_subplot(gs[1, 1])
    acts = met.get("kinetics", {}).get("actuators", {})
    if acts:
        items = sorted(acts.items(), key=lambda kv: -kv[1].get("peak_fraction_of_bound",
                                                               kv[1]["peak_control"]))[:16]
        y = np.arange(len(items))[::-1]
        pk = [a.get("peak_fraction_of_bound", a["peak_control"]) for _, a in items]
        rms = [a["rms_control"] for _, a in items]
        ax.barh(y, pk, color="#c7d7ea", label="peak")
        ax.barh(y, rms, color="#4c72b0", height=0.45, label="rms")
        ax.axvline(1.0, color="#d62728", ls=":", lw=1)
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.set_yticks(y)
        ax.set_yticklabels([_pretty(n) for n, _ in items])
        ax.set_xlabel("|u| (fraction of strength)")
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0)
    ax.set_title("Actuator use (highest first)", loc="left", fontweight="bold")
    fig.suptitle("Summary", x=0.01, ha="left")
    return fig

FIGURES = dict(summary=fig_summary, kinematics=fig_kinematics, velocities=fig_velocities,
               accelerations=fig_accelerations, kinetics=fig_kinetics, controls=fig_controls,
               muscles=fig_muscles,
               power=fig_power, contacts=fig_contacts, gait=fig_gait, stick=fig_stick,
               tracking=fig_tracking, convergence=fig_convergence)


def save_plots(data, stem, groups=DEFAULT_PLOTS, plot_format="pdf", dpi=150, title=None):
    """Draw the requested groups; returns the list of files written."""
    groups = list(PLOT_GROUPS) if groups in ("all", None, True) else list(groups)
    written = []
    with agg_backend():
        plt = _plt()
        with plt.rc_context(STYLE):
            figs = []
            for g in groups:
                fn = FIGURES.get(g)
                if fn is None:
                    data.warnings.append(f"unknown plot group '{g}' (available: {list(FIGURES)})")
                    continue
                try:
                    out = fn(data)
                except Exception as exc:
                    data.warnings.append(f"plot '{g}' failed: {type(exc).__name__}: {exc}")
                    continue
                for k, fig in enumerate(out if isinstance(out, list) else [out]):
                    if fig is None:
                        continue
                    if title:
                        fig.text(0.995, 0.003, title, fontsize=6.5, ha="right", va="bottom",
                                 color="0.45")
                    figs.append((g if k == 0 else f"{g}{k + 1}", fig))
            if not figs:
                return written
            if plot_format == "pdf":
                from matplotlib.backends.backend_pdf import PdfPages
                path = f"{stem}_plots.pdf"
                with PdfPages(path) as pdf:
                    for _, fig in figs:
                        pdf.savefig(fig)
                written.append(path)
            else:
                for g, fig in figs:
                    path = f"{stem}_{g}.{plot_format}"
                    fig.savefig(path, dpi=dpi, bbox_inches="tight")
                    written.append(path)
            for _, fig in figs:
                plt.close(fig)
    return written


# ======================================================================
# stick-figure animation
# ======================================================================
def save_animation(model, solution, path, slowdown=10.0, fps=None, dpi=100,
                   embed_frames=True, title=None, **kwargs):
    """Write the stick-figure animation (.html, .gif or .mp4) or a still
    (.png for a single node), using biosym.results.stickfigure.

    .html is a self-contained player (play/pause, step, slider) when
    `embed_frames` is True -- one file, no frames folder. .mp4 needs ffmpeg
    and falls back to .gif without it. `slowdown` plays that many times slower
    than real time (a 0.2 s stride is unwatchable at real speed).
    """
    from . import stickfigure
    states = getattr(solution, "states", None)
    globals_ = getattr(solution, "globals", None)
    if states is None:
        states, globals_ = solution
    ext = os.path.splitext(path)[1].lower()
    with agg_backend():
        plt = _plt()
        ani = stickfigure.plot_stick_figure(model, (states, globals_), notebook=False,
                                            show=False, title=title, **kwargs)
        fig = plt.gcf()
        n = int(np.asarray(states.q).shape[0]) if np.asarray(states.q).ndim > 1 else 1
        if ani is None or ext == ".png" or n == 1:
            path = os.path.splitext(path)[0] + ".png"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close("all")
            return path
        dur = safe(lambda: float(globals_.dur))
        if fps is None:
            fps = ((n - 1) / dur / slowdown) if dur else 1000.0 / (50.0 * slowdown)
        fps = float(np.clip(fps, 1.0, 60.0))
        if ext in (".mp4", ".webm", ".mov") and not shutil.which("ffmpeg"):
            path = os.path.splitext(path)[0] + ".gif"
            ext = ".gif"
        if ext in (".html", ".htm"):
            from matplotlib.animation import HTMLWriter
            ani.save(path, dpi=dpi, writer=HTMLWriter(fps=fps, embed_frames=embed_frames,
                                                      default_mode="loop"))
        elif ext in (".mp4", ".webm", ".mov"):
            from matplotlib.animation import FFMpegWriter
            ani.save(path, dpi=dpi, writer=FFMpegWriter(fps=fps))
        else:
            from matplotlib.animation import PillowWriter
            path = os.path.splitext(path)[0] + ".gif"
            ani.save(path, dpi=dpi, writer=PillowWriter(fps=fps))
        plt.close("all")
    return path
