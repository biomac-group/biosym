"""
The fitted muscle paths must reproduce OpenSim's own length and moment arm.

`OsimParser._fit_muscle_paths` replaces OpenSim's path geometry -- wrapping
surfaces, via points, the lot -- with one polynomial per muscle. Nothing else in
biosym checks that substitution against the thing it substitutes for, and the
absence of this test is how two defects stood:

  * the fit was **additively separable** (one 1-D polynomial per crossed
    coordinate, summed), which asserts that a muscle's hip flexion moment arm
    does not depend on hip abduction. 58 of gait3d's 92 muscles cross three
    coordinates. Cost: 6.3% moment-arm error at +/-20 deg from the default pose;
  * the moment arm was **inferred** as the derivative of a length-only fit
    rather than fitted, and a polynomial's derivative is at its worst where its
    value is still fine. `vas_lat` came out at -52.6 mm about the knee where
    OpenSim says +14.9 mm -- a sign error, in a muscle whose moment arm never
    actually reverses.

Deliberately **no sign rule is asserted**. Checking "the knee extensors always
have a positive moment arm" would have caught the `vas_lat` defect, but it is
not a true statement about muscles in general: `iliacus` about hip flexion
(-17.9 -> +44.3 -> -39.9 mm) and `quad_fem` about hip adduction
(-8.7 -> +50.4 -> -49.8 mm) genuinely reverse near the ends of their ranges,
both confirmed against OpenSim. A sign rule would fail on those for being right.
OpenSim's own values are the only reference used here.

Three pose regimes, because any one alone would pass while missing the others:
`on-axis` is the condition a separable fit is exact under and so is the control;
`off-axis` displaces the muscle's *other* crossed coordinates, which is what
separability gets wrong; `endpoint` sits at and near the range limits.

**`endpoint` is the one that earns its place.** It was added after a fit that
scored a 16x improvement on uniformly-random poses turned out to have made the
original defect *worse* at the limits themselves -- `vas_lat`'s knee moment arm
at -104.9 mm against OpenSim's +14.9 mm. Random poses over a range essentially
never land on a limit, and the limits are exactly where a high-degree polynomial
oscillates (Runge) and where IPOPT's variable bounds put the optimiser. Do not
drop this regime because it looks redundant with `off-axis`; it is not.
"""

import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

# Same integration-test caveat as test_muscle_jacobian_structure.py: the only
# model with an OpenSim path fit to hand lives in the companion project, so this
# skips without it. Building it costs ~3 minutes (the fit itself), which is why
# the fixture is module-scoped and the pose counts are modest.
_PROJECT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "biosym_projects", "3d_simulations")
_OSIM = os.path.join(_PROJECT, "models", "gait3d_pelvis213.osim")
_CONFIG = os.path.join(_PROJECT, "configs", "walking3d_muscle.yaml")

# Tolerances are the *measured* p95 error of the current fit with roughly 50%
# headroom -- they are regression guards, not a statement that this much error is
# acceptable. Measured (scratch/check_muscle_path_fit.py, all 92 muscles):
# on-axis 3.99 mm / 9.10 mm, off-axis 4.87 mm / 11.98 mm for length / moment arm.
#
# They are loose, and deliberately so at the endpoints: a single global
# polynomial per muscle cannot track the sharp moment-arm reversals some muscles
# genuinely have at their range limits (`iliacus` swings -17.9 -> +44.3 ->
# -39.9 mm about hip flexion), and the worst case there is ~92 mm. Pinning that
# behaviour is still worth doing -- it is how a future change that makes it worse
# gets noticed -- but the endpoint numbers are a known limitation being recorded,
# not a bar being cleared. See `muscle_model_review.md`, C2.
#
# Tightening these is a real improvement. Loosening one needs a reason written
# here, because the obvious way to "fix" a failure is to raise the number.
_LENGTH_TOL_MM = {"on-axis": 6.0, "off-axis": 7.5, "endpoint": 12.0}
_MOMENT_ARM_TOL_MM = {"on-axis": 14.0, "off-axis": 18.0, "endpoint": 35.0}


@pytest.fixture(scope="module")
def fitted():
    """(actuator model, OpenSim model, state, coordinate map, crossing table)."""
    if not (os.path.exists(_CONFIG) and os.path.exists(_OSIM)):
        pytest.skip(f"needs the 3d_simulations project at {_PROJECT}")
    osim = pytest.importorskip("opensim")
    import yaml

    from biosym.model import model as model_module

    cwd = os.getcwd()
    os.chdir(_PROJECT)
    try:
        with open(_CONFIG) as f:
            settings = yaml.safe_load(f)["collocation"]["settings"]
        # Built directly rather than through `load_model`: that cache is keyed on
        # the model file's contents and the fit flags, not on the fitting code,
        # so a cached entry from a previous version of the fit would be served
        # silently and this test would grade the wrong polynomial.
        model = model_module.BiosymModel(settings["model"], compile_eom=False,
                                         fit_muscle_paths=True)
    finally:
        os.chdir(cwd)

    act = model.actuator_model
    if not hasattr(act, "_path_groups"):
        pytest.skip("actuator model does not use a fitted OpenSim path")

    osim_model = osim.Model(_OSIM)
    state = osim_model.initSystem()
    coord_set = osim_model.getCoordinateSet()
    coords = {coord_set.get(i).getName(): coord_set.get(i)
              for i in range(coord_set.getSize())}

    joint_names = [n[2:] if n.startswith("q_") else n for n in act._joint_names]
    crossed = {name: [] for name in act.names}
    for grp in act._path_groups:
        members = np.asarray(grp["muscles"])
        coord_index = np.asarray(grp["coord_index"])
        coord_active = np.asarray(grp["coord_active"])[:, :, 0]
        for g, i in enumerate(members):
            js = [int(coord_index[g, j]) for j in range(coord_index.shape[1])
                  if coord_active[g, j]
                  and joint_names[int(coord_index[g, j])] in coords]
            crossed[act.names[i]] = sorted(set(js))

    return act, osim_model, state, coords, joint_names, crossed


def _poses(regime, coords, joint_names, js, defaults, rng, n):
    """`n` poses of the requested regime, as {coord_name: value}."""
    out = []
    for _ in range(n):
        target = joint_names[js[rng.integers(len(js))]]
        lo, hi = coords[target].getRangeMin(), coords[target].getRangeMax()
        if regime == "endpoint":
            # Just inside the limit, where a polynomial's derivative is worst.
            edge = lo if rng.random() < 0.5 else hi
            pose = {target: edge - np.sign(edge - 0.5 * (lo + hi)) * 0.02 * (hi - lo)}
        else:
            pose = {target: rng.uniform(lo, hi)}
        if regime == "off-axis":
            for j in js:
                name = joint_names[j]
                if name == target:
                    continue
                lo2, hi2 = coords[name].getRangeMin(), coords[name].getRangeMax()
                pose[name] = rng.uniform(lo2, hi2)
        out.append(pose)
    return out


@pytest.mark.parametrize("regime", ["on-axis", "off-axis", "endpoint"])
def test_fitted_path_matches_opensim(fitted, regime):
    act, osim_model, state, coords, joint_names, crossed = fitted
    defaults = {n: c.getDefaultValue() for n, c in coords.items()}
    muscles = osim_model.getMuscles()
    rng = np.random.default_rng(0)

    len_err, ma_err = [], []
    worst_len = worst_ma = ("", 0.0)
    for mi in range(muscles.getSize()):
        muscle = muscles.get(mi)
        name = muscle.getName()
        js = crossed.get(name)
        if not js:
            continue
        i = list(act.names).index(name)
        for pose in _poses(regime, coords, joint_names, js, defaults, rng, 4):
            for cname, c in coords.items():
                c.setValue(state, defaults[cname], False)
            for cname, value in pose.items():
                coords[cname].setValue(state, float(value), False)
            osim_model.assemble(state)
            osim_model.realizePosition(state)

            q = np.array([pose.get(n, defaults.get(n, 0.0)) for n in joint_names])
            Lm, ma = act._length_and_moment_arm(jnp.asarray(q)[:, None])
            Lm = float(np.asarray(Lm)[i, 0])

            dl = abs(Lm - muscle.getLength(state))
            len_err.append(dl)
            if dl > worst_len[1]:
                worst_len = (name, dl)
            for j in js:
                true_ma = muscle.computeMomentArm(state, coords[joint_names[j]])
                e = abs(float(np.asarray(ma)[i, j, 0]) - true_ma)
                ma_err.append(e)
                if e > worst_ma[1]:
                    worst_ma = (f"{name}/{joint_names[j]}", e)

    assert len_err, "no muscle produced a comparable pose -- the test is vacuous"
    p95_len = 1e3 * np.percentile(len_err, 95)
    p95_ma = 1e3 * np.percentile(ma_err, 95)
    assert p95_len < _LENGTH_TOL_MM[regime], (
        f"{regime}: muscle-tendon length p95 error {p95_len:.2f} mm exceeds "
        f"{_LENGTH_TOL_MM[regime]} mm (worst: {worst_len[0]} at "
        f"{1e3 * worst_len[1]:.2f} mm)")
    assert p95_ma < _MOMENT_ARM_TOL_MM[regime], (
        f"{regime}: moment arm p95 error {p95_ma:.2f} mm exceeds "
        f"{_MOMENT_ARM_TOL_MM[regime]} mm (worst: {worst_ma[0]} at "
        f"{1e3 * worst_ma[1]:.2f} mm)")


def test_moment_arm_is_the_derivative_of_the_fitted_length(fitted):
    """One polynomial produces both, so they cannot disagree -- check that.

    This is the property that makes it safe to fit length and moment arm from
    the same least-squares system: whatever the fit's error against OpenSim, the
    moment arm biosym uses is exactly `-dLm/dq` of the length biosym uses, so
    the tendon force and the joint torque it produces refer to the same muscle.
    """
    act, _osim_model, _state, _coords, joint_names, _crossed = fitted
    rng = np.random.default_rng(1)

    def length(qv):
        return act._length_and_moment_arm(qv[:, None])[0][:, 0]

    worst = 0.0
    # The default pose (all zeros) is included on purpose: it is the centre of
    # every muscle's polynomial, where a naive `u ** 0` power would be NaN.
    for q in [np.zeros(len(joint_names))] + [
            rng.uniform(-0.8, 0.8, len(joint_names)) for _ in range(5)]:
        jac = np.asarray(jax.jacobian(length)(jnp.asarray(q)))
        _, ma = act._length_and_moment_arm(jnp.asarray(q)[:, None])
        diff = np.abs(np.asarray(ma)[:, :, 0] + jac)
        assert np.isfinite(diff).all(), "non-finite path derivative"
        worst = max(worst, diff.max())
    assert worst < 1e-10, f"moment arm is not -dLm/dq: max diff {worst:.3e} m"
