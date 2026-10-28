# Performance bottlenecks and known-fragile areas

Compiled while adding 3D (Rajagopal2016) model support: ABA-backed forward
dynamics + Hunt-Crossley drop test, `CustomJoint`/`UniversalJoint` parsing,
muscle-path polynomial fitting, and the `Millard2012` muscle model.

## Confirmed bottlenecks

- **SymPy/Kane symbolic EOM compilation does not scale to larger 3D models.**
  `scratch/benchmark_aba_vs_solve.py` already documents this: solve-based
  (SymPy mass_matrix/forcing + `linalg.solve`) is fine for small/2D systems but
  its *compilation* time explodes for bigger 3D non-planar models. This is why
  `SimulationEnvironment` now defaults to the pure-JAX ABA backend
  (`dynamics_backend="aba"`) rather than the SymPy path for models like
  Rajagopal2016 (39 DOF) -- confirmed practically: building the Rajagopal
  model with `compile_eom=False` (skipping the SymPy/Kane path entirely) is
  what makes the drop test tractable at all. The SymPy backend remains
  available and is still the better choice for small/2D models, where its
  compile cost is negligible and it's not the bottleneck.

- **Muscle-path polynomial fitting is expensive, and inherently so.**
  `OsimParser._fit_muscle_paths` calls into the OpenSim API
  (`Muscle.getLength`, `computeMomentArm`, `Model.realizePosition`) once per
  joint-angle sample per crossed coordinate per muscle. Direct benchmarking on
  `rajogopal2016.osim` (80 muscles, several with `PathWrapSet` wrap objects
  using the "hybrid" wrap method) showed ~35 ms per `realizePosition` +
  `getLength` call -- the cost is in OpenSim's own wrap-surface geometry
  recomputation, not in biosym's code. With the default `n_samples=9`,
  `degree=3`, total fitting time for this model was measured at ~11 minutes
  (661 s) end-to-end for all 80 muscles. Because of this, `fit_muscle_paths`
  defaults to `False` on both
  `OsimParser` and `BiosymModel` and must be opted into explicitly -- it is
  *not* run automatically just because a model has `Millard2012EquilibriumMuscle`
  forces, to keep ordinary (non-muscle) model loading fast. `Millard2012`
  raises a clear, actionable error if built without fitted path data, rather
  than silently producing a wrong/empty muscle.

- **`mass_matrix_jacobian` was dead code, now removed.** `model.py` used to
  unconditionally precompile a full `jax.jacobian` of the entire SymPy
  mass-matrix function (an O(n^2)-ish reverse-mode Jacobian of an n x n
  matrix output) into `model.run["mass_matrix_jacobian"]` on every model
  build with `compile_eom=True`, adding real compile time and memory for a
  value nothing in the codebase (library, tests, benchmarks, or docs) ever
  read. The dynamics residual constraint
  (`biosym/constraints/dynamics.py:confun_mm_tau`) already has a
  `jax.custom_jvp` that differentiates the *contracted* `M(q) @ qdd` product
  directly instead, which is the actually-used, cheaper path. Removed.

- **The ground-contact model's Jacobian is what makes 3D OCPs compile-bound.**
  Measured with `benchmarks/bench_ocp_components.py`, which times every stage of
  the dynamics constraint separately (`--fresh-cache`, so compile figures are
  compiles rather than XLA cache hits). On the 3D standing problem
  (`biosym_projects/3d_simulations/configs/standing3d.yaml`, Rajagopal2016,
  29 DOF, 97 actuators, **4 contact points**):

  | Jacobian of | compile | steady | share of the node Jacobian's compile |
  |---|---|---|---|
  | **ground contact** | **224.4 s** | **53.4 ms** | **97.9%** |
  | RNEA | 17.7 s | 1.26 ms | 7.7% |
  | actuators (97) | 0.42 s | 2.64 ms | 0.2% |
  | *composed node Jacobian* | *229.2 s* | *118.8 ms* | *100%* |

  Four contact points cost 534x what 97 actuators cost to compile, and 13x what
  an RNEA over all 29 DOF and every body costs. The same measurement on 2D
  walking (gait2d, also 4 contact points) gives 3.67 s / 0.168 ms, so moving to
  3D multiplies the contact Jacobian's compile by 61x and its runtime by 318x.

  The cause is that the contact models are *symbolic*:
  `contact_huntcrossley.process_eom` (and `contact_springdamper` identically)
  builds a SymPy force expression per contact point, composing that point's full
  symbolic forward kinematics, then `lambdify`s the stack. In 2D that expression
  is short; in 3D each point's position runs the whole leg chain with three-axis
  rotations, producing a flat scalar expression graph rather than array
  operations. RNEA is the control case that makes this conclusive -- a pure-JAX
  O(n) recursion over the same tree, covering more of the model, compiling in
  17.7 s.

  **STATUS: implemented and default.** `model.run["rnea_contact"]` /
  `run["aba_contact"]` compute contact inside the recursion; the dynamics
  residual uses the RNEA one automatically for `compile_eom=False` models with a
  contact model (`settings: {fused_contact: false}` opts out, and exists so the
  two paths can be A/B'd). `tests/test_contact_fusion.py` cross-checks them on
  tau, both Jacobians, ABA's primal and its custom_jvp tangent, and the
  body-index mapping. The measurement that motivated it follows.

  Two things the implementation had to get right, both found by that
  cross-check:
    * `model.rigid_bodies` (depth-first per limb) and `_build_runtime_model`'s
      `body_specs` (parents before children) are **different orderings**.
      Building the contact spec against the wrong one reads one body's
      kinematics for another -- it showed up as 0.1 N m in 734, not as a crash.
      `BaseContact.kinematics_spec` therefore takes the body ordering as a
      required argument with no default.
    * ABA's `custom_jvp` differentiates a *separate* RNEA residual, so contact
      must be added to both copies or the tangent disagrees with its own
      primal -- while `_apply_M_inv` must be excluded, being a pure inertia
      solve.

  **Lever, prototyped and measured -- it works.**
  `scratch/proto_rnea_fused_contact.py` computes contact *inside* RNEA, between
  its first (kinematics) pass and its force accumulation, so contact-point
  position and velocity come from the recursion already running
  (`p_body + R^T r`, `R^T (v_O + omega x r)`) instead of a lambdified symbolic
  expression per point. RNEA pass 1 already carries `R(body<-ground)` and the
  body-frame spatial velocity; the only addition is one absolute-position
  accumulation per body.

  Jacobian w.r.t. `(q, qd)`, cold XLA cache, both sides differentiating the same
  thing:

  | | current compile | fused compile | current runtime | fused runtime |
  |---|---|---|---|---|
  | Rajagopal2016, 4 HC points | 215.7 s | **13.8 s** | 142.8 ms | **0.966 ms** |
  | gait3d smoothsphere, 12 HC spheres | 592.2 s | **13.8 s** | 118.8 ms | **0.992 ms** |

  The constant factor (15-43x compile, 120-148x runtime) is less important than
  the scaling: the current path's compile grows roughly linearly with contact
  count (4 points 215.7 s, 12 spheres 592.2 s) while the fused path is flat at
  ~13.8 s for both. The fused Jacobian costs what RNEA alone costs (1.012 vs
  0.912 ms w.r.t. `q`), i.e. contact becomes free.

  Those are *kernel* figures -- one node's residual Jacobian, nothing else.
  End-to-end at problem level (`scratch/measure_fusion_ab.py`, which runs each
  leg in its own process with its own empty XLA cache, sequentially, on an idle
  machine) the wins are smaller, because sparsity sampling, the other constraint
  blocks and the sparse gather do not change:

  | problem | setup | Jacobian |
  |---|---|---|
  | gait3d standing, 16 linear points | 35.0 -> 9.3 s (3.8x) | 4.75 -> 0.90 ms (5.3x) |
  | gait3d smoothsphere, 12 HC spheres | 46.1 -> 9.8 s (4.7x) | 116.6 -> 1.52 ms (76.7x) |

  Quote whichever answers the question being asked, but do not quote the kernel
  number as an end-to-end one.

  And at *solve* level, which is what a user waits for -- 3D walking on
  gait3d_pelvis213, 20 nodes, 1413 constraints, 500 IPOPT iterations
  (`3d_simulations/scripts/bench_duration.py --problem walking`):

  | | before | after |
  |---|---|---|
  | build + setup | 1032.7 s | 25.1 s |
  | solve | 138.9 s | 22.1 s |
  | per iteration | 278 ms | **44 ms** |

  The important part of that is not the factor but the **regime change**. Before,
  Jacobian evaluation was 85% of the solve; now it is 20%, and 62% is MUMPS in
  the primal-dual system solve. 3D gait has landed in the same regime 2D gait was
  already in (MUMPS 77%), so the next lever is the linear solver -- `ma57`/`ma97`
  -- and it is now the same lever for both. The contact Jacobian is no longer the
  thing to optimise in either.

  At 50 nodes / 1000 iterations the picture holds and scales linearly: 86
  ms/iteration, MUMPS 64%, Jacobian 25%. 2.5x the nodes costs 1.95x per
  iteration, with per-call Jacobian 6.1 -> 12.5 ms and MUMPS 26.6 -> 54.8
  ms/iteration -- no super-linear blow-up in the linear solve between 20 and 50
  nodes.

  **`OMP_NUM_THREADS=1` changes nothing** (87.6 vs 85.8 ms/iteration, inside
  noise, every sub-figure matching). MUMPS is already running effectively
  single-threaded, so its 64% cannot be attacked by threading -- which is an
  argument *for* trying `ma57`/`ma97` rather than tuning the current solver.

  Read that 20%/13% split against call counts, not per-call cost: IPOPT calls
  `confun` ~10x per iteration and the Jacobian ~1.4x, while per call they are
  0.58 ms and 6.1 ms. `bench_duration.py` derives and prints the implied counts,
  because the totals invite exactly the wrong conclusion without them.

  The "before" column predates the controlled protocol below, so treat it as a
  direction rather than a calibrated ratio; the single-node A/B above is the
  version worth quoting.

  **Measuring this is easy to get wrong**, which is why the protocol is a script
  rather than a habit. An earlier attempt reported 2878 s for the unfused
  smoothsphere setup -- 60x the truth -- because it ran alongside a pytest suite
  (XLA compilation is multi-threaded, and a 3D contact compile reaches ~4 GB, so
  contention plus memory pressure compounds), and because it compared a
  warm-cache config against a cold-cache one. Setup is also reported separately
  from the model build: whichever leg runs first pays a ~165 s rebuild, which has
  nothing to do with the fusion.

  It also showed the runtime attribution above was understated: the composed
  current Jacobian (89.6 ms) costs 2.2x the sum of its parts (39.2 ms contact +
  0.9 ms RNEA), because reverse-mode differentiating RNEA *through* the injected
  contact forces re-traverses the contact graph via the chain rule.

  The prototype does **not** reimplement the force law -- `_pair_force` and the
  penetration helpers are backend-agnostic algebra, so it calls biosym's own
  functions on JAX values (the only blocker is a module-level
  `from sympy import sqrt`). Verified against the current path at 18 poses
  (contact, penetrating, clear, sliding, dissipation active, dissipation clamp,
  plus random) and on both `d tau/d q` and `d tau/d qd`: 1.6e-13 on Rajagopal,
  1e-11 on gait2d.

  Still open, deliberately:
  - The recursion remains **duplicated** three ways (`_run_aba_core`, the RNEA
    residual inside `get_aba_jax_model`, and `get_rnea_jax_model`'s). Each was
    patched in place rather than reconciled -- kept as an artifact. Only the new
    logic is shared, via `_absolute_position` and `_subtract_contact_wrenches`,
    so the fusion itself exists once.
  - `states.ext_forces` and `model.run["gc_model"]` are untouched, so GRF
    tracking (`objectives/track_grf.py`) and reporting still go through the
    symbolic path and still pay for it. They also remain the reference the
    fused path is tested against.
  - The dead `ext_force_callback` hook on `get_aba_jax_model`/
    `get_rnea_jax_model` was left alone. It is *not* the right seam -- it is
    called outside the impl with only `(q, qd, constants, ext_input)`, so a
    callback would have to redo its own FK, which is the whole problem.

- **RNEA normalizes joint axes; the symbolic FK path does not.** Found while
  validating the above. A model storing a non-unit joint axis therefore gets
  slightly different rotation rates from the two paths, and every
  velocity-dependent quantity differs accordingly. `gait3d_pelvis213` is a live
  instance: its oblique foot axes are written to six decimals, so ankle, subtalar
  and mtp are off unit length by ~4e-9, giving ~9e-10 relative disagreement in
  contact-point velocities (positions agree to 3e-16). Physically irrelevant, but
  it is a real inconsistency between biosym's two dynamics paths and it sets the
  floor for any cross-path comparison on such a model.

## Investigated and found to already be efficient (correcting an earlier assumption)

- **RNEA's Jacobian** (`model.run["rnea_jacobian"]`) was assumed to use
  "brute-force forward-mode autodiff" and to need an ABA-style custom
  shortcut. Verified empirically (both on `gait2d.xml`, 9 DOF, and
  `rajogopal2016.osim`, 39 DOF) that `jax.jacobian` is actually an alias for
  `jax.jacrev` (reverse-mode), not forward-mode, and that reverse-mode is
  measurably *faster* than `jax.jacfwd` for this Jacobian on both models (a
  few % to ~20% faster, plus faster to compile). This makes sense: unlike
  ABA, RNEA's own primal recursion has no matrix inversion to route around --
  its forward pass is already a plain O(n) sequence of matrix-vector
  products, so autodiff (in the cheaper of the two available modes, which JAX
  already picks by default via `jax.jacobian`) is close to what a hand-written
  rule could achieve. No ABA-style `custom_jvp` was implemented for RNEA, since
  there is no known expensive sub-computation for it to route around; doing so
  would add real code-maintenance risk (silently-wrong custom Jacobians are a
  serious failure mode) for a speedup that wasn't observed. If RNEA's Jacobian
  ever becomes a measured bottleneck at a larger model scale, the next lever
  is exploiting the kinematic tree's *sparsity* (most entries of the dense
  Jacobian are structurally zero), not a custom differentiation rule.

## Found and fixed: OCP `dynamics` constraint was unusable on large 3D models

The OCP `dynamics` constraint (`biosym/constraints/dynamics.py`'s `confun_mm_tau`)
only ever called `model.run["mass_matrix"]`/`["forcing"]` -- populated solely
by the SymPy/Kane symbolic path (`_create_eom`, `compile_eom=True` only).
Since that path's compile time explodes for large 3D non-planar models (see
above), any model like Rajagopal2016 was *structurally* unable to run any OCP
at all (not just slow -- `compile_eom=True` never finished; confirmed running
18+ minutes with no output, vs. ~7s to build the same model with
`compile_eom=False`/RNEA), while `SimulationEnvironment`'s ABA/RNEA forward-
dynamics path had no equivalent OCP-side counterpart.

Fixed by recognizing that RNEA already computes
`tau_req = M(q) qdd + C(q,qd) + g(q) - J^T f_ext` in a single O(n) pass (see
its docstring in `aba.py`) -- it never forms `M` or the bias term separately,
but both can be recovered from a handful of *extra* RNEA calls: bias(q,qd) =
RNEA(q, qd, qdd=0); mass-matrix column i = RNEA(q, 0, qdd=e_i) - RNEA(q, 0, 0)
(qd=0 kills Coriolis, leaving pure gravity to cancel out). That's `n+2` RNEA
evaluations for an n-DOF model instead of one symbolic derivation -- but it
needs no model-build-time symbolic derivation at all, so it sidesteps the
Kane compile-time explosion entirely.

Implemented as `BiosymModel._register_rnea_mass_matrix_forcing`, registered
under the exact same `model.run["mass_matrix"]`/`["forcing"]` keys whenever
`compile_eom=False` -- a **drop-in replacement** for `SimulationEnvironment`'s
`"sympy"` forward-dynamics backend on such models. Verified numerically
identical (up to float32 rounding, ~1e-4/1e-5) to the SymPy-derived versions
on `gait2d.xml`.

For the OCP `dynamics` constraint specifically, going through mass_matrix/
forcing at all turned out to be the wrong call: `qdd` is already known there
(a collocation decision variable, not something to solve for), so
reconstructing `M`+forcing (`n+2` RNEA calls) just to immediately recompose
`M @ qdd - forcing` is pure overhead over calling RNEA once directly with the
real `qdd`. `dynamics.py` now has `confun_rnea_tau` (`RNEA(q,qd,qdd) -
tau_applied`), used automatically instead of `confun_mm_tau` whenever
`compile_eom=False`. Benchmarked on `rajogopal2016.osim` (39 DOF, see
`scratch/benchmark_rnea_vs_rnea_massmatrix.py`), *including Jacobians* (not
just the plain function -- IPOPT calls the Jacobian roughly as often as the
constraint itself in the standing2d/standing3d runs' own IPOPT statistics, so
a per-call-only comparison would understate its cost):

| | constraint | jacobian |
|---|---|---|
| (a) direct RNEA residual | 0.20 ms | 1.14 ms |
| (b) RNEA-reconstructed M + forcing | 0.59 ms (3.0x) | 4.87 ms (4.3x) |

Weighting 2 constraint evals + 1 Jacobian eval per the observed IPOPT call
pattern, (a) is ~3.9x faster than (b) end to end -- and both are numerically
identical (0.0 max abs difference, function and Jacobian). No custom
`jax.custom_jvp` was needed for `confun_rnea_tau` either: `confun_mm_tau`
needs one specifically to avoid differentiating through the full O(n^2) mass
matrix; RNEA's own forward pass never forms that intermediate in the first
place, so plain reverse-mode `jax.jacobian` (already what `get_jacobian()`
uses generically for both paths) is already efficient, consistent with the
earlier RNEA-Jacobian investigation above.

Two small supporting fixes were needed for the OCP machinery to work end to
end on a `compile_eom=False` model: `dynamics.py`'s and `ocp/confun.py`'s
`ncons_model` (the per-node dynamics-equation count) read `len(model.fr)`
(Kane's residual vector, `compile_eom=True` only) -- now falls back to
`model.coordinates.n` (the same value) when `model.fr` doesn't exist. And
`effort_term.py`'s `Objective.__init__`/`_get_info` assumed every actuator
model exposes an `.idx["a"]` activation-slice index (true for Hill2d/
Millard2012, which have a multi-field per-actuator state block); a plain
`CoordinateActuator`/`TorqueActuator`'s entire `actuator_model` state block
*is* one commanded-force value per actuator (no such split), so this now uses
`model.actuators.get_n_actuators()` and falls back to `jnp.arange(n_actuators)`
when `.idx` isn't present.

Verified end to end: `tests/collocation/standing2d.yaml`'s 2D standing
problem, rebuilt with `compile_eom: false` in its settings, converges to
"Optimal Solution Found" via IPOPT with the RNEA-backed dynamics constraint
(vs. the same problem's normal SymPy-backed run). On the real 39-DOF
Rajagopal2016 model (torque-driven only, muscles skipped -- `fit_muscle_paths`
defaults to `False`), the full OCP machinery (dynamics constraint + its
reverse-mode Jacobian + the effort objective) now builds and runs through
IPOPT without crashing (1000 iterations, ~2.5 min wall time) -- something
that was previously not just slow but *impossible* to even attempt, since the
model could never finish building with `compile_eom=True`. It didn't
converge to optimality within 1000 iterations for that particular
under-actuated (17 actuators, 39 DOF) torque-driven setup and initial guess --
that's a separate NLP-formulation/tuning question (actuator coverage, a
better initial guess, discretization choice), not a correctness issue in the
new dynamics path itself.

Added `biosym.ocp.collocation.Collocation`'s YAML `settings.compile_eom`
option (default `True`) so a collocation config can opt into this path.

## Found and fixed: `MultiActuator` didn't support combining two state-bearing actuators

Discovered while integration-testing `Millard2012` on the real Rajagopal2016
model, which is exactly "MuscleActuatedLowerLimb_TorqueActuatedUpperBody" --
80 `Millard2012` muscles (320 actuator states) *and* 17 `CoordinateActuator`s
(17 actuator states) combined via `MultiActuator`. This combination had never
been exercised before (existing test models are single-actuator-type: gait2d
is muscle-only, gait2d_torque is coordinate-actuator-only), and
`MultiActuator.forward()` had an explicitly flagged-but-unaddressed gap for
it (see its old docstring): every member was handed the *full* combined
`states.actuator_model` vector instead of its own slice. With only one
state-bearing member this was harmless; with two, `CoordinateActuator.forward()`
tried to scatter a 337-element commanded-value array into a 17-element output,
which crashed (`ValueError: Incompatible types for broadcasting`) the moment
`model.run["actuator_model"]` was evaluated on the combined model. Separately,
`MultiActuator` had no `.bounds` property at all, which `biosym/ocp/utils/settings.py`
needs to set actuator-state variable bounds -- would have crashed just as hard
the moment anyone tried to build an OCP from a mixed-actuator model.

Fixed both: `MultiActuator.forward()` now slices `states.actuator_model` /
`constants.actuator_model` per member (by consecutive offset, in `self.models`
order -- the only order anything, including `get_n_states()`, agrees on), and
`MultiActuator.bounds` now concatenates each member's bounds the same way.
Verified end-to-end: `model.run["actuator_model"]` evaluates to a finite,
correctly-shaped joint-torque array on the full 97-actuator Rajagopal2016
model.

**Update**: `MultiActuator.constraints()`/`.jacobian()` proxying (the gap noted
above) and a related `Millard2012` bug it exposed are both now fixed -- see
the next two sections.

## Found and fixed: `MultiActuator.constraints()`/`.jacobian()` weren't proxied at all

Following on from the gap flagged above: nothing routed an OCP's constraint
machinery through a mixed actuator set to reach a muscle model's own
`constraints()`/`jacobian()` -- `MultiActuator` had `get_n_constraints()`/
`get_nnz()` (correctly summing member counts) but no `.constraints()`/
`.jacobian()` methods at all, so building a `Collocation` OCP on a model
mixing a constraint-bearing muscle actuator (Hill2d/Millard2012) with any
other actuator type crashed with `AttributeError` the moment the dynamics
constraint tried to call them.

`Hill2d.jacobian()` hand-derives its own sparse `(rows, cols, data)` COO
structure -- per-node blocks, predecessor-node columns, `dur`/h columns for
periodic/backward-difference discretizations (hill2d.py:614-850+). Rather
than reimplementing that generically for arbitrary member combinations (a
large, error-prone undertaking for comparatively little payoff at this
block's scale), `MultiActuator.jacobian()` instead computes a plain
`jax.jacobian` of `MultiActuator`'s own (much simpler) `constraints()` --
which just slices each member's segment of `states.actuator_model` (same
`_member_slices()` convention `forward()` already uses) and concatenates
their own `constraints()` outputs -- and declares every structurally-possible
entry present (a fully dense block per constraint row), rather than
extracting a true sparse pattern. This mirrors a tradeoff `dynamics.py`'s own
`nnodes==1` dynamics block already makes (`nnz = ncons_model * nvpn_opt`,
also fully dense), so it's not a novel simplification for this codebase.
`get_nnz()` is overridden to match the new dense formula exactly (cyipopt
requires `.jacobian()`'s returned data length to equal `get_nnz()` exactly).

One subtlety: `nnodes == 1` problems have no time dimension, so no `dur`
decision variable/`Globals` object is ever built for them -- `globals_dict`
is genuinely `None` in that case (confirmed via the real `Collocation`
pipeline, not just a hypothesis), matching `Hill2d.jacobian()`'s own
`nnodes <= 1` branch, which never touches `globals_dict` either. This case is
handled explicitly (differentiating only w.r.t. `states_list`, skipping the
`dur` column and its would-be-`None` gradient entirely) rather than merely
null-guarding a value that JAX's autodiff would have choked on regardless.

Verified: (1) wrapping a single real Hill2d instance (from `gait2d.yaml`) in
a `MultiActuator` gives bit-for-bit identical `constraints()` output and
Jacobian values to calling Hill2d directly (0.0 max abs difference, both at
Hill2d's own hand-derived nonzero locations and everywhere else in the dense
block); (2) on the real 97-actuator Rajagopal2016 model, the resulting dense
actuator-constraint block is 66,560-66,665 nonzeros (depending on
`nnodes`/muscle-fit-dependent constraint count) -- small and fully tractable,
not the drastically worse scale a naive per-DOF density estimate first
suggested.

## Found and fixed: `Millard2012`'s `Lce_dot` was an unconstrained free state

Discovered immediately after wiring up `MultiActuator.constraints()`/
`.jacobian()` above: calling them on a real Millard2012-containing model
crashed with `ValueError: too many values to unpack (expected 3)` inside
`Hill2d.constraints()` (inherited unchanged by `Millard2012`, per its own
class docstring).

Root cause: `Hill2d` never stores fiber velocity (`Lce_dot`) as a state --
its own comment is explicit ("Lce_dot is *not* a state: it's derived as the
backward-Euler derivative of Lce", hill2d.py:88-91) -- it's computed fresh in
`forward()` (from `states_prev`/`h`) and in `constraints()`/`jacobian()`
(from the trajectory's own Lce history) every time it's needed, then passed
into `muscle_equations(states, L_ce_dot, constants, model)` as an explicit
argument. `Millard2012`, by contrast, had declared `Lce_dot` as its own
fourth state and read it straight out of `states.actuator_model` inside its
own `muscle_equations` override -- with **nothing anywhere constraining that
stored value to actually equal d(Lce)/dt** (no consistency constraint, no
meaningful `reset()` initialization). Millard2012's class docstring even
asserted the two classes shared a `[Lce, Lce_dot, a, e]` state layout, which
was simply incorrect -- Hill2d's is `[Lce, a, e]`. The file has no git
history (uncommitted), so there was no design rationale to consult; this
reads as a genuine oversight, not an intentional alternative scheme.

Since `constraints()`/`jacobian()` had never actually been exercised for
Millard2012 before (flagged as "untested" earlier in this document), this
signature mismatch was latent. Worse, `Millard2012.forward()` -- which *does*
have its own signature-compatible override, so it never hit the crash -- had
been silently evaluating the force-velocity/damping term at whatever
`Lce_dot` happened to be in `default_states` (never integrated or updated by
anything), almost certainly `0` throughout every forward-dynamics run done in
this session so far. That's a real physical-correctness bug for forward
dynamics too, not just an OCP-enablement gap.

Fixed by adopting Hill2d's exact "derive it, don't store it" convention:
`Lce_dot` removed from `state_vector`/`idx`/`bounds` (back to a 3-way
`[Lce, a, e]` split matching Hill2d exactly), `muscle_equations()`'s
signature changed to take `L_ce_dot` as an explicit argument (matching
Hill2d's parameter order/shape convention precisely), and `forward()` now
derives it via the same backward-Euler difference against `states_prev`/`h`
that Hill2d's own `forward()` uses (falling back to zero with no
predecessor). `constraints()`/`jacobian()` needed no changes -- they're
genuinely, correctly inherited unchanged now, as originally intended.

**Cache invalidation**: any `~/.biosym/*_musclefit.cpkl` built before this
fix embeds the old, buggy 4-state layout via cloudpickle. `load_model`'s
cache key is based on model/YAML file content plus the `compile_eom`/
`fit_muscle_paths` flags -- it has no way to detect that the *code* changed,
so it would otherwise silently keep serving the stale object. Deleted and
rebuilt the `rajogopal2016_drop.yaml` cache entry as part of verifying this
fix; anyone else with a pre-existing `*_musclefit.cpkl` needs to do the same
(`force_rebuild=True` once, or delete the file).

Verified end-to-end: the full muscle-driven Rajagopal2016 standing OCP (97
actuators -- 80 Millard2012 muscles + 17 CoordinateActuators, 199 total
dynamics-block constraints) now builds (`CyIpoptProblem`'s `jacobianstructure()`
probe, which crashed before, now succeeds) and runs a complete 1000-iteration
IPOPT solve without crashing (~72s wall time) -- something that was, before
today, not merely slow but structurally impossible for this model. It didn't
converge to optimality in 1000 iterations ("Maximum Number of Iterations
Exceeded") -- an NLP-formulation/tuning question (initial guess, discretization,
iteration budget), not a correctness issue in the fixes above, and out of
scope for this round (matching the same honest-non-convergence pattern from
the earlier RNEA-based torque-only standing attempt in this document).

## Known-fragile / unfinished areas (not touched by this work, flagged for awareness)

- **`Gait2dcContact`** (`biosym/model/contact/contact_models/gait2dc_contact.py`):
  a half-finished, stateful, Fischer-Burmeister-based contact model ported
  from MATLAB gait2dc. Not registered in `contact_parser`, so
  `tests/models/gait2d_torque/gait2d_torque_gait2dc.yaml` cannot currently be
  loaded; all 3 of its tests are `@pytest.mark.skip`ped. Don't confuse this
  with the working, stateless `HuntCrossley`/`SpringDamper` contact path used
  throughout this session's work.
- **`check_derivatives_run.py`** (repo root): a standalone gradient-checking
  script that appears to seed `gc_model` state slots sized for
  `Gait2dcContact`'s 16-state layout while loading a config that actually uses
  `HuntCrossley` (0 gc states) -- looks like leftover/mismatched dev code from
  `Gait2dcContact` development, not currently consistent with the model it
  loads.
- **`test_collocation.py::test_walking_problem_solve`** intentionally
  randomizes its own IPOPT initial guess (`rng.random(len(x))`) and asserts
  convergence within IPOPT's default iteration budget. Observed to fail with
  "Maximum Number of Iterations Exceeded" in a full test-suite run during this
  session; confirmed unrelated to any change made here (it exercises the 2D
  gait2d walking OCP via the SymPy/Kane + `Hill2d` path, none of which was
  touched). Worth a separate look as a possibly-flaky test, independent of
  this work.

## Untested at scale (new code from this session)

- **`Millard2012`**: unit-verified (shapes, finiteness, gradients) with
  synthetic 2-muscle data, *and* verified end-to-end on the real
  Rajagopal2016 model: all 80 muscles build from real fitted-path data
  (~13 min one-time fit, cached thereafter), combine correctly with the
  model's 17 `CoordinateActuator`s via `MultiActuator` (97 actuators, 337
  actuator states total -- now 3 states/muscle after the `Lce_dot` fix
  above, was 4), `model.run["actuator_model"]` evaluates to a finite,
  correctly-shaped joint-torque array at the default pose, *and* (now that
  both the `MultiActuator` proxying and the `Lce_dot` bug above are fixed)
  `constraints()`/`jacobian()` run correctly inside a full `Collocation` OCP
  against the real mixed muscle + coordinate-actuator model -- a complete
  1000-iteration IPOPT solve runs without crashing. What's still open: that
  solve didn't converge to optimality (see the `Lce_dot` section above) --
  an NLP-tuning question, not a correctness one, and not pursued further
  this round.
