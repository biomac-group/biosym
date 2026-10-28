# The muscle model: what is slow, and what is wrong

Review of `Millard2012`/`Thelen2003` (and the `Hill2d` constraint machinery they
inherit) prompted by the muscle-driven 3D walking benchmark, whose Jacobian costs
**200 ms/call against the torque-driven problem's 6.1 ms -- 33x, for a problem
3.9x larger** (147,165 Jacobian nonzeros against 37,385).

(An earlier run put the muscle figure at 317 ms and the ratio at 52x. That run's
load average reached 14.5; the 200 ms here is from an otherwise-idle machine. The
same contention confound is documented three times over in
`biosym_projects/3d_simulations/EXPERIMENTS.md` section 4 -- one measurement is
never enough.)

Every number below is measured on `gait3d_pelvis213` with 92 Thelen2003 muscles,
`biosym_projects/3d_simulations/configs/walking3d_muscle.yaml`, 20 nodes. Scripts
are in `scratch/` and named at the end.

### Why a review of a Thelen model keeps saying `Hill2d`

Because that is where the code is. The class hierarchy is

```
Thelen2003  ->  Millard2012  ->  Hill2d  ->  BaseActuator
```

and `Thelen2003` defines only three methods -- `__init__`, `muscle_equations`,
and `_muscle_equations_from_length` -- i.e. **only the constitutive curves**.
`constraints()`, `jacobian()`, `get_nnz()`, `_activation_pred` and
`_lce_dot_trajectory` are defined in `hill2d.py` and nowhere else in
`actuator_models/`, and are inherited unchanged.

So the model is Thelen2003, and every line of the constraint/Jacobian code it
executes lives in `hill2d.py`. That is why P1's fix is there, and why it applies
to any `Millard2012`-derived model for free.

**The naming is misleading and worth changing.** `Hill2d` is gait2d's *2D* Hill
muscle; it has become the base class holding direct-collocation machinery for 3D
OpenSim muscle models. `Millard2012.__init__` does not even call
`Hill2d.__init__` -- it takes a completely different constructor signature and
wants only the inherited constraint code. Splitting the collocation machinery
into something like `CollocationMuscleBase`, with `Hill2d` a sibling rather than
an ancestor, would make the structure say what it is. Nothing in this review
depends on that, but the next reader will trip over the same thing.

**Two findings are about speed and three are about correctness**, and none of the
correctness ones is what the review set out to look for.

---

## Summary

| | finding | status |
|---|---|---|
| **C1** | The muscle-path fit has **no cross terms** -- each crossed coordinate is swept alone and the results summed. Structurally wrong for the 84 of 92 muscles crossing more than one coordinate. Magnitude depends on how far the pose is from the fit point: **~6% moment-arm error at +/-20 deg, ~10% at +/-30 deg**, ~60% only at full range extremes. | **wrong; moderate at gait amplitudes** |
| **C2** | The degree-5 fit's derivative is unreliable at coordinate range *endpoints*, where it produces **moment arms of the wrong sign** (`vas_lat` knee: fitted -52.6 mm, OpenSim +14.9 mm). | **wrong, quantified below** |
| **C3** | `gait3d_pelvis213.osim`'s ForceSet is 92 muscles and nothing else, so the model's **10 arm coordinates are unactuated** -- no actuator and no muscle crosses them. | found incidentally; see below |
| **P1** | The actuator constraint Jacobian declares **2,520,800 entries where ~15,000 are nonzero** (171x) and costs 75-133 ms/call -- the single largest term in the NLP Jacobian. Its cost is reverse-mode *passes* (one per muscle), not the zeros: gathering the output to its true nonzeros changes cost by 0.99x. Replaced with four forward-mode JVPs. | **implemented, 8.0x on the block** |
| **P2** | The muscle-path polynomial is evaluated dense over all 33 coordinates when muscles cross 1-4. Gathering to crossed coordinates only is 2.0x (length) / 4.2x (length + moment arm). | fixable, prototyped |
| **N1** | The muscle model is **already fully vectorised** -- one padded shared-degree coefficient tensor, one batched Horner, no per-muscle Python loop and no per-muscle dispatch. | not a problem |
| **N2** | `MultiActuator` is **not involved** in this model: all 92 muscles are one `Thelen2003` instance. It would be involved (and would replace the sparse Jacobian with a dense one) if the model had a second actuator type. | not a problem here; a trap |
| **N3** | Muscles depend only on `q`, never on RNEA intermediates, and are already evaluated before the recursion. | confirmed, nothing to change |
| **C4** | The shipped constraint Jacobian returns **NaN gradients** at extreme-but-attainable poses (3,128 entries in 1 of 40 sampled states), and the sparsity detector counts NaN as a structural nonzero -- inflating this problem's declared pattern from 81,446 to 147,165. Found while implementing P1. | **wrong; fixed** -- `tendon_force`'s toe branch is clamped at source, so neither AD mode can produce NaN |
| **C5** | `Millard2012` was registered for the `Millard2012EquilibriumMuscle` XML tag while implementing **hardcoded** Hill2d-family curve shapes -- ignoring the model file's own curve properties, with no test against OpenSim. Found while asking whether a different muscle model would have avoided C4. | **wrong; fixed** -- now evaluates OpenSim's own four curves as C2 splines, `fiber_damping` included |

---

## The correctness findings

### C1. The path fit is additively separable, and real muscles are not

`OsimParser._fit_muscle_paths` sweeps **each crossed coordinate individually**,
holding every other coordinate at its default, and fits one 1-D degree-5
polynomial per coordinate. `Millard2012._length_and_moment_arm` then sums them:

```
Lm(q) = L0 + sum_j poly_j(q_j)
```

There are no cross terms. The model therefore asserts that a muscle's moment arm
about one coordinate is **independent of every other coordinate it crosses** --
that the hip flexion moment arm is the same at 0 deg and at 30 deg of abduction.
Muscle paths wrap over bone and retinacula; they are not separable.

The assumption is documented (`"approximately additive/separable"`) and it is a
normal one in regression-based muscle models. What had not been done is measuring
the error. Against OpenSim 4.6, 15 poses per muscle per regime:

| | length error (median) | p95 | max |
|---|---|---|---|
| **on-axis** (one coordinate moved, the fit's own condition) | 0.056 mm | 1.4 mm | 9.3 mm |
| **off-axis** (same coordinate, others displaced) | **8.2 mm** | 76.1 mm | 264.8 mm |
| **random** (all coordinates sampled in range) | **7.1 mm** | 70.3 mm | 209.0 mm |

The control is what makes this conclusive. Broken down by how many coordinates a
muscle crosses (median length error, mm):

| coordinates crossed | muscles | on-axis | off-axis | random |
|---|---|---|---|---|
| 1 | 8 | 0.093 | 0.083 | 0.104 |
| 2 | 12 | 0.041 | 2.259 | 2.530 |
| 3 | 58 | 0.056 | **12.546** | 10.138 |
| 4 | 14 | 0.053 | **13.514** | 12.266 |

Single-coordinate muscles are accurate everywhere -- 0.09 mm, and the same in all
three regimes. Multi-coordinate muscles are equally accurate **on-axis** and
degrade by ~240x as soon as their other coordinates move. That is exactly the
signature of missing cross terms, and it rules out the alternative explanations:
it is not polynomial truncation (which would show up on-axis too) and not a bad
sample count (same fit, same samples, both regimes).

Moment arms, which are what convert muscle force into joint torque and therefore
enter the dynamics directly, carry a **median relative error of 59.9%** off-axis
against 6.5% on-axis. 72 of 92 muscles cross 3 or more coordinates.

#### But how large is it at poses that matter?

The table above samples each coordinate across its **full declared range** -- hip
+/-120 deg, knee -160..10 deg -- which puts several coordinates at once far beyond
anything gait visits. It establishes that the fit is structurally wrong. It badly
overstates what a solve carries.

Displacing every rotational coordinate uniformly within +/-X degrees of the
model's default pose, clipped to each coordinate's own range so the endpoint
problem (C2) cannot leak in:

| displacement | length median | length p95 | moment arm median | moment arm relative |
|---|---|---|---|---|
| 0 deg | 0.000 mm | 0.00 mm | 0.107 mm | 0.8% |
| 5 deg | 0.048 mm | 0.30 mm | 0.550 mm | 2.5% |
| 10 deg | 0.112 mm | 0.80 mm | 0.823 mm | 3.8% |
| **20 deg** | 0.279 mm | 2.13 mm | 1.457 mm | **6.3%** |
| **30 deg** | 0.586 mm | 5.68 mm | 2.392 mm | **10.2%** |
| 45 deg | 1.580 mm | 13.21 mm | 3.451 mm | 16.2% |

X = 0 is exact by construction -- each polynomial is shifted to zero at the
default pose -- so this curve is the separability error alone, and the residual
0.107 mm / 0.8% at X = 0 is the polynomial truncation floor.

Hips and knees swing tens of degrees over a gait cycle, so **+/-20 to 30 deg is
the honest operating point: 6-10% moment-arm error, sub-millimetre median length
error.** That is a real error worth fixing and worth stating in a methods section,
but it is not the 60% the full-range sampling suggests, and quoting 60% as "the"
error would be wrong.

*(Measuring along a solved trajectory was tried first and discarded: neither 3D
walking problem converges to a physiological gait, and the torque-driven
solution's poses reach +/-105 deg of pelvis tilt and mtp angle -- more extreme
than random sampling, not less. It would have measured the wrong thing while
appearing to measure the right one. `scratch/check_path_fit_on_trajectory.py`
remains, and will be worth running once a muscle-driven gait converges.)*

**This does not invalidate the solver, the collocation, or the dynamics** -- it is
a model-input error, in the same category as the Hunt-Crossley stiffness units
fixed earlier.

### C2. Endpoint derivatives, including sign errors

Separate from C1, and found only because the on-axis moment-arm error (p95 35 mm)
was too large to be explained by C1. Moment arm error against position in the
coordinate's range, on-axis:

| position in range | median | p95 | max |
|---|---|---|---|
| centre | 0.10 mm | 3.2 mm | 5.5 mm |
| endpoint | **1.29 mm** | **33.4 mm** | **67.5 mm** |

The worst individual samples are all exactly at an endpoint, and several have the
**wrong sign**:

| muscle | coordinate | fitted | OpenSim |
|---|---|---|---|
| `vas_lat` | `knee_angle` | **-52.63 mm** | **+14.88 mm** |
| `vas_med` | `knee_angle` | **-36.82 mm** | **+19.55 mm** |
| `rect_fem` | `knee_angle` | **-34.67 mm** | **+13.93 mm** |
| `iliacus` | `hip_flexion` | -70.28 mm | -17.87 mm |
| `quad_fem` | `hip_adduction` | -108.94 mm | -49.78 mm |

A wrong-sign moment arm means the muscle pulls the joint the wrong way. This is
the failure mode `_fit_muscle_paths`'s own docstring says it fixed by raising the
sample count to 21 ("a degree-3 fit over the knee's -15..135 deg range gave
gastrocnemius the *wrong sign* of knee moment arm at full extension"). Raising the
sample count does not fix it, because the cause is not sampling density -- it is
that a single global polynomial's derivative degrades at the ends of its interval.
More samples pin down the *value* there, which is why the length error stays at
0.056 mm while the derivative goes to 67 mm.

Bounds let the solver reach these poses: biosym widens `q` bounds 15 deg past the
model's own range so the joint-limit spring can act.

### C3. Ten arm coordinates are unactuated

Found while checking whether `MultiActuator` was involved. The probe reported the
actuator model as a single `Thelen2003` with 92 actuators, not a wrapper -- so the
"10 arm CoordinateActuators" the config docstring claimed do not exist. Reading
the `.osim` directly confirms it: its `<ForceSet>` holds 92 `Thelen2003Muscle`
objects and nothing else. (Two `CoordinateActuator` strings appear in the file,
both inside `<defaults>`.)

Independently, 16 coordinates are crossed by no muscle: the 6 pelvis DOF (expected
-- floating base) and **`arm_flex`, `arm_add`, `arm_rot`, `elbow_flex`, `pro_sup`,
both sides**.

So in the muscle-driven problem those 10 coordinates are decision variables that
nothing can drive, held only by the joint-limit spring biosym fills in
(`jointK2=5000, jointD=1`) and by coupling through the skeleton. The dynamics
constraint still has to be satisfied on those rows.

This may be intended -- passively swinging arms is a legitimate model -- but it is
restrictive for a gait problem and is a plausible contributor to the muscle-driven
problems' convergence trouble (EXPERIMENTS.md 1.12 reached 8.3e-09 before failing;
the walking version does not converge). The torque-driven variant actuates all 27
non-pelvis DOF, so the two are not comparable in this respect, and that difference
was not previously recorded anywhere. `walking3d_muscle.yaml`'s docstring has been
corrected.

### C4. NaN gradients, and a sparsity pattern partly made of them

Found while verifying P1, not looked for. Replacing the autodiff block changed
the problem's detected sparsity from 147,165 nonzeros to 81,446 -- same detector,
same 96 samples, same seed. A structured derivative that *drops* real entries
would be a silent wrong-derivative bug, so this had to be explained before the
change could be trusted.

It is the opposite. Comparing the two paths over 40 random states:

| | |
|---|---|
| nonzero in autodiff but not structured | 2,865 |
| nonzero in structured but not autodiff | 0 |
| **NaN entries, autodiff** | **3,128, in 1 of 40 states** |
| **NaN entries, structured** | **0** |
| the constraint *value* itself | never NaN, in any state |

The "extra" autodiff entries are NaN, not derivatives. `tendon_force`'s
exponential toe region overflows at large tendon strain; `jnp.where` discards
that branch's *value*, but reverse-mode differentiation multiplies its `inf`
derivative by a zero cotangent and gets NaN. Forward-mode JVP selects the tangent
instead and never evaluates the overflowing branch, which is why the structured
path is clean *at the states measured above*.

**The structured path was never clean everywhere**, and the row above should not
be read as "0 NaN, always" -- it was measured at one state and generalised.
`scratch/probe_nan_band.py` scans pose-perturbation magnitude and found the
picture was not even monotonic in tendon strain:

| q spread | peak strain | autodiff NaN | structured NaN |
|---|---|---|---|
| 0.60 | 4.63 | 0 | 0 |
| 0.90 | 5.26 | 1104 | **368** |
| 1.20 | 5.66 | 736 | 0 |
| 1.20 (Lce >= 0.25) | 6.64 | 2208 | 0 |

Forward mode avoids reverse mode's `inf * 0` trap specifically; it does not make
`tendon_force` finite, and at some states it failed too.

### The fix, and what it was worth

`tendon_force` now clamps the toe branch's input with the same predicate the
outer `jnp.where` uses:

```python
in_toe = eps_t <= eps_toe
eps_for_toe = jnp.where(in_toe, eps_t, eps_toe)
toe = C * (jnp.exp(_K_TOE * eps_for_toe / jnp.maximum(eps_toe, 1e-9)) - 1.0)
```

The exponent is bounded by `_K_TOE = 3`, so `exp` never exceeds ~20. Where the
toe branch is *selected* the input is unchanged, so value and derivative are
pointwise identical -- `tests/test_thelen2003_against_opensim.py` still pins the
curve against OpenSim to 6.4e-4 of Fmax and passes unmodified. Only the discarded
branch changes, from `inf` to finite.

Measured after: **every row of the band scan reads 0 / 0**, and the muscle
problem's declared sparsity fell from 67,517 to **61,963** nonzeros with the
detector converging in 20 fewer samples. (The larger drop from the 147,165 in the
table above came earlier, from the corrected muscle path fit: the old separable
fit overestimated muscle-tendon length by up to 80 mm at extreme poses, which is
what drove strain into the overflow region during bounded sampling. The clamp
makes that structural rather than contingent on the fit keeping strains low.)

The test that used to guard this indirectly -- counting NaNs in the assembled
muscle Jacobian at a witness state -- is retired. It needed a 4-minute model
build and a witness that had to be re-found whenever the path fit changed. The
property is now checked directly on the curve, in milliseconds, in
`test_tendon_force_is_finite_and_differentiable_at_extreme_strain`.

Two consequences, both pre-existing and independent of the performance work:

* **Every muscle-driven problem has been handing IPOPT a Jacobian whose sparsity
  pattern is partly composed of NaN sites** -- 65,719 of 147,165 entries here,
  45%. They are declared present, so IPOPT allocates and factorises around them.
* At the pose where the NaNs appear, the shipped Jacobian is simply wrong: a NaN
  row is not a derivative. The constraint value is finite there, so nothing
  raises; IPOPT would take a garbage step and recover, or not.

The sparsity detector treating NaN as nonzero is worth fixing on its own, since
it will mask the same problem in any other model. `tendon_force` would also
benefit from the standard double-`where` guard, so the overflowing branch is
never evaluated at all.

### C5. `Millard2012` was not Millard2012

Found while asking whether switching muscle model would have avoided C4. It
would have -- but not for the reason that mattered, and biosym's `Millard2012`
was not the model to switch to.

The class was registered for the `Millard2012EquilibriumMuscle` XML tag
(`actuator_parser.py:160`) while implementing Hill2d-family curve shapes with
**hardcoded** constants: a fixed-width Gaussian (`_ACTIVE_FL_WIDTH = 0.45`), a
hand-rolled Hill hyperbola (`_AREL = 0.25`), an exponential passive curve
(`kPE = 4.0`) and a quadratic tendon. So it silently ignored whatever curve
properties the model file specified -- and **nothing tested it against OpenSim**,
unlike `Thelen2003`.

**What OpenSim actually has**, measured from the curve objects directly:

| curve | domain | slope above domain | value far outside |
|---|---|---|---|
| tendon force-length | [1.000, 1.037] | constant 28.06 | 13.66 at x = 1.5 |
| fiber force-length | [1.000, 1.700] | constant 2.857 | 11.0 |
| active force-length | [0.444, 1.812] | 0 (flat) | 0.1 |
| force-velocity | [-1, 1] | 0 (flat) | 1.4 |

Four piecewise quintic Bezier splines with **linear extrapolation** outside their
domain. Bounded slope everywhere, finite and differentiable at any input -- a
structural immunity to the whole C4 class, where Thelen's tendon is an unbounded
exponential evaluated outside its valid branch. Note the extrapolation is not a
safety fallback: the tendon curve reaches only 0.667 at the end of its Bezier
domain, and the *linear* region carries it to exactly 1.0 at the muscle's
`strain_at_one_norm_force`. Clamping instead of extrapolating would cap every
tendon in the model at two thirds of its force.

**How they are now evaluated.** `SmoothSegmentedFunction` is parametric --
`x(u)`, `y(u)` -- so evaluating `y` at a given `x` needs a Newton inversion of
`x(u)`, which is not something to put inside a collocation constraint. Instead
`OsimParser._sample_millard_curves` samples each muscle's own curve objects and
stores a piecewise **quintic Hermite** spline in `x`, matching value, first and
second derivative at every knot -- C2, the same smoothness class as the Bezier,
and the property that distinguishes these curves from Thelen's C0/C1 branch
points. This reuses the pattern already built for the muscle paths.

Error falls as `h^6` and **knot count costs storage, not evaluation time** (the
gather reads `(n_muscles, n_samples, 6)` whatever the table size):

| knots | value err | slope err | bytes/muscle |
|---|---|---|---|
| 65 | 1.5e-04 | 1.7e-02 | 12 KB |
| **257** | **7.2e-08** | **4.6e-05** | **49 KB** |
| 513 | 6.6e-09 | 7.2e-06 | 98 KB |

`fiber_damping` is now read per muscle too (OpenSim default 0.1), replacing a
hardcoded `1e-3`.

**Scope**: `gait3d_pelvis213.osim` ships `Thelen2003Muscle`, so none of this
changes the current 3D walking problem. It makes Millard-based models correct and
usable, which is what a muscle-driven Rajagopal2016 needs.

Two implementation traps worth not re-discovering, both the same family as C4:

* **SWIG curve references dangle.** `getTendonForceLengthCurve()` returns a
  reference *into* the muscle. Letting the muscle be garbage-collected segfaults
  the interpreter on the next `calcValue` -- no traceback, just a dead process.
* **`jnp.clip` splits its gradient 50/50 at a tie.** Clipping the spline's local
  coordinate to [0, 1] halved the derivative at exactly `x = hi`, giving 14.03
  against OpenSim's 28.06, because `t == 1` is a legitimate interior value rather
  than an out-of-range one. The fix is the same double-`where` used for the
  tendon clamp: select with the predicate, do not clamp across it.

### What to do about C1 and C2 -- and what actually worked

The fix for both is a **single multivariate polynomial per muscle in the
coordinates it crosses**, replacing the sum of per-coordinate 1-D polynomials.
That is now implemented (`_fit_muscle_paths`, `Millard2012._length_and_moment_arm`).
Getting there took four measured rounds, and three of the four things the
original recommendation above assumed turned out to be wrong. They are recorded
here because each is a trap worth not re-entering.

**What was assumed, and what measured.** Configurations were scored on held-out
poses against OpenSim by `scratch/sweep_path_fit_config.py`, in two regimes:
`gait` (every coordinate within +/-25 deg of its default, the regime a gait cycle
visits) and `full` (every coordinate over its whole declared range, where an
optimiser can wander).

Measured on the whole 92-muscle set (`scratch/check_path_fit_vs_displacement.py`,
`scratch/diagnose_moment_arm_error.py`), against the separable fit's own
recorded baselines:

| | old separable d5 | final |
|---|---|---|
| moment arm, 20 deg from default pose | 6.3% | **2.6%** |
| moment arm, 30 deg from default pose | 10.2% | **3.5%** |
| length error at the default pose | 0 (pinned) | **0** (pinned) |
| moment arm at the default pose | 2.9% | **0** (pinned) |
| off-axis length error, k = 3 | 12.5 mm | **0.68 mm** |
| endpoint moment-arm error, median | 8.09 mm | **2.65 mm** |
| endpoint moment-arm error, **max** | 67.5 mm | **91.9 mm** |

**The last row is not a typo, and it is the honest limit of this work.** Typical
accuracy is transformed and the specific sign errors C2 named (`vas_lat`,
`vas_med`) are gone, but the worst case *at the exact range limits* is still
worse than the fit this replaces. What remains there is `iliacus` and `psoas`
about hip flexion and `rect_fem` about the knee -- and `iliacus`'s moment arm
genuinely swings -17.9 -> +44.3 -> -39.9 mm across its range, so the polynomial
is failing to track a real, sharp reversal rather than inventing a false one.
That is a limit of using a single global polynomial per muscle. Closing it needs
a different representation (a spline, or a piecewise fit), not more degree --
see finding 6 below.

1. **"A modest total degree" is wrong -- degree is the dominant term, by far.**
   Total degree 3, which the recommendation above implies is enough, is a clear
   regression: gait moment-arm p95 goes to 28.9 mm, four times worse than the
   fit it replaces. Cross terms *did* fix what they were meant to (the
   on-axis/off-axis gap closed from 12.5 mm to nothing), but degree 3 gave back
   more than separability ever cost. Degree 7 is where the new fit wins
   everywhere; degree 6 still loses on length at k = 4.

2. **The cross terms are the expensive part, and they cannot be economised.**
   The obvious cost saving -- full degree along each coordinate, cheap low-order
   cross terms, on the theory that coupling is a second-order wrapping effect --
   does not work. Capping cross terms at total degree 3 stalls the error at
   6.0 mm no matter what the main degree is (raising it 5 -> 7 moves 1.92 -> 1.82),
   while raising the cross cap 2 -> 3 halves it. Coupling is not second order.

3. **Fitting the moment arm jointly makes things worse, not better.** C2's
   premise -- sample `computeMomentArm` and fit length and derivative from one
   least-squares system -- was implemented and measured, and it *costs* accuracy
   where it matters: derivative rows at weight 1.0 move gait moment-arm p95 from
   10.4 mm to 12.1 mm and gait length p95 from 3.8 mm to 4.5 mm. Weights of 0.15
   and 0.4 are also worse. The reason is that derivative observations are spread
   over the whole declared range, so they buy accuracy at extreme poses by
   spending it in the middle. The knob (`moment_arm_weight`) is kept and defaults
   to off.

4. **Restricting the fit range is the best gait-regime configuration and is
   unusable.** Fitting over 70% of each range gives the best near-pose numbers of
   anything tried (moment-arm p95 4.57 mm), and reaches 149 mm error outside the
   fitted window -- polynomial extrapolation, as expected. The optimiser does visit
   those poses. `range_fraction` exists and defaults to 1.0.

5. **Sampling uniformly is wrong at high degree, and the `full` regime hides
   it.** This one nearly shipped. Scored on uniformly-random poses, degree 7 on a
   uniform grid looked excellent (full-range length p95 5.1 mm against the old
   fit's 80.5 mm). But random poses over a range essentially never land *on* a
   range limit, and the limits are exactly where an equispaced high-degree
   polynomial oscillates -- the Runge phenomenon. Checked at the limits
   themselves, that fit put `vas_lat`'s knee moment arm at **-104.9 mm where
   OpenSim says +14.9 mm**: C2's original sign error, twice as large as the
   -52.6 mm it was supposed to fix.

   This matters because a coordinate's range limits are its IPOPT variable
   bounds. The optimiser does not merely pass near them, it sits on them.

   The fix is Chebyshev-Lobatto sample spacing, which clusters towards the ends,
   plus pinning the polynomial's *derivative* at the default pose to OpenSim's
   own moment arm there (which costs nothing and recovers the near-pose accuracy
   that clustering samples at the ends gives up). The `edge` regime in the sweep
   exists to make this class of error visible and should not be removed -- it is
   the only one that samples the bounds.

6. **Degree has a ceiling, and every average will tell you to go past it.**
   Beyond degree 7 the near-pose error keeps falling while the error at the
   range limits climbs: degree 8 improves the 20 deg moment-arm error from 2.6%
   to 1.8% and simultaneously takes the endpoint worst case from 91.9 mm to
   102.3 mm, putting `vas_lat`'s knee moment arm back at the wrong sign
   (-63.7 mm against +14.9 mm). A 0.15 mm average gain bought with a defect that
   says the quadriceps flexes the knee -- the exact thing C2 is about.

   Worse, **the turning point moves with how much you measure**: on an
   11-muscle subset degree 8 still looked best and the regression only appeared
   at degree 9; on all 92 it appears at 8. Degree 8 was in fact selected on the
   subset and reverted after the full-model check. Any change to
   `_FIT_DEGREE_BY_NCROSS` must be verified with
   `scratch/diagnose_moment_arm_error.py` over the whole muscle set, not with
   the sweep's summary statistics.

What *did* carry the improvement was, in order: polynomial degree, the
multivariate basis, and pinning the polynomial to vanish at the default pose.
The last is small but free -- fitting the constant by least squares alongside
everything else left 4.6 mm of length error at the default pose itself, which is
more than the tendon's entire elastic range.

**Cost.** Term count is C(k+d, k) -- 8, 36, 120, 330 for k = 1..4 at degree 7 --
so `Millard2012` groups muscles by crossing count instead of padding all 92 to
the widest. 14 of gait3d's 92 muscles cross four coordinates; padding would have
made the other 78 carry 330 terms each.

**The missing test is the real lesson.** Both C1 and C2 stood because nothing
compared the fitted path against the geometry it replaces.
`tests/test_muscle_path_fit_against_opensim.py` now does, in three pose regimes,
and deliberately asserts **no sign rule**: `iliacus` and `quad_fem` genuinely
reverse near their range ends, so "extensors stay positive" would have caught
C2's `vas_lat` sign error by being wrong about muscles in general.

---

## The performance findings

### Where the muscle-driven problem actually spends its time

End-to-end first, because it sets how much any of the below is worth. Both
problems at 20 nodes, 500 IPOPT iterations, fused contact, own process and empty
XLA cache (`3d_simulations/scripts/bench_duration.py`):

| | torque-driven (27 actuators) | muscle-driven (92 Thelen2003) |
|---|---|---|
| constraints / variables | 1413 / 1955 | 5342 / 7184 |
| problem setup | 25.1 s | 42.0-42.1 s |
| **per iteration** | **44 ms** | **535 ms** |
| primal-dual solve (MUMPS) | 62% | **70%** |
| constraint Jacobian | 20% (8.6 ms/it) | **28% (147 ms/it)** |
| `confun` | 13% | 1.5% |

Two independent muscle-driven runs, own process and empty cache each: 535.0 and
534.6 ms/iteration, MUMPS 69.6% and 69.9%, Jacobian 148.1 and 146.3 ms/iteration,
identical objective (2.892674e+01) and violation (2.68e-01). Reproducible to 0.1%,
which given how often contention has corrupted a number in this codebase is worth
stating rather than assuming.

The muscle problem costs **12x per iteration** for 3.8x the constraints, and it is
*more* linear-solver-bound than the torque one, not less.

**That caps what the Jacobian work below is worth end-to-end.** The constraint
Jacobian is 148 ms of a 535 ms iteration; even eliminating the muscle block
entirely (75 ms standalone, likely less inside the compiled path -- see P1) buys
roughly 1.15x on the solve. The case for doing it rests on setup/compile time and
on smaller problems where the Jacobian share is higher, not on this figure.

The model build is separate and one-off: fitting 92 muscle paths costs ~169 s the
first time and is then cached in `~/.biosym`.

### Component attribution

Component profile of the muscle-driven walking problem
(`benchmarks/bench_ocp_components.py`, 20 nodes, blocking, fresh cache):

| stage | compile | steady |
|---|---|---|
| `rnea` jacobian | 13.2 s | 1.745 ms |
| `conf_zero` jacobian (the per-node dynamics Jacobian) | 18.6 s | 3.235 ms |
| actuator constraints (3680 rows) | 0.24 s | 0.301 ms |
| **actuator constraint jacobian** | 1.47 s | **132.739 ms** |
| dynamics: jacobian, all nodes | 43.2 s | 335.233 ms |
| `problem.jacobian(x)` (what IPOPT calls) | -- | 200.064 ms |

Measured in isolation on a quiet machine the actuator block is **75.4 ms**; the
132.7 ms above was taken during a run doing many other compiles. Either way it is
the largest single term in the NLP Jacobian, and its own constraint costs
0.301 ms -- a Jacobian **250-440x its own primal**.

### P1. The constraint Jacobian is dense where the constraint is not

Differentiating the actuator constraint block field by field gives its true
dependency structure:

| field | shape | nonzero | per row |
|---|---|---|---|
| `q` | (3680, 21, 33) | 3,700 | 1.01 |
| `qd` | (3680, 21, 33) | **0** | 0 |
| `gc_model` | (3680, 21, 0) | **0** | 0 |
| `actuator_model` | (3680, 21, 276) | 11,040 | 3.00 |

against a **declared 2,520,800** -- 171x. The block declares each row dense over
the per-node vector (342 columns), twice (current and predecessor node), plus a
`dur` column: 685 columns per row where 4 are real.

Of the 3680 rows, 1320 depend on `q` at all (the rest are activation dynamics,
which do not), with a median of 3 nonzeros each -- matching the crossed-coordinate
counts exactly, 0 mismatches.

The structure is stronger than "sparse". A muscle's equilibrium constraint depends
on `q` **only through its own scalar muscle-tendon length**:

```
dc1_i/dq_j = (dc1_i/dLm_i) * (dLm_i/dq_j),   dLm_i/dq_j = -moment_arm_ij
```

Tested as the residual of a rank-1 fit against the moment arm the model already
computes: **4.06e-16**. So the constraint is, per muscle, a scalar function of
four scalars -- `(Lm, Lce, a, Lce_dot)` -- and all four partials come from four
forward-mode JVPs evaluated on the whole (92, 20) array at once, independent of
muscle, node and coordinate counts.

Prototyped in `scratch/proto_muscle_jacobian.py`, calling the model's own
constitutive curves rather than reimplementing them:

| | |
|---|---|
| factored constraint vs `constraints()` | max diff **3.9e-18** |
| structured q-block vs autodiff Jacobian | worst relative diff **3.3e-14** |
| current `act.jacobian` (jitted, isolated) | **75.4 ms** |
| structured: 4 JVPs + moment arm | **0.206 ms** |
| the constraint itself, for reference | 0.184 ms |

The structured Jacobian costs **1.1x the constraint it differentiates**, which is
about right for four JVPs of an elementwise function.

**Do not read 366x as the end-to-end figure.** The 0.206 ms covers the
force-equilibrium partials only. A complete replacement also needs the activation
dynamics rows (`a_curr - a_pred(a_prev, e_prev, h)` -- three more partials of a
much cheaper function) and the assembly of `rows`/`cols`/`data`. Assembly is a
gather of ~15,000 entries against the current 2,520,800, so it should shrink too,
but it is not measured here. **Two orders of magnitude is the defensible claim**,
not three.

### P2. The path polynomial is dense over coordinates

`_length_coeffs` is (92 muscles, 33 coordinates, 6 coefficients) = 18,216 numbers,
of which **262 polynomials (8.6%) are nonzero**. Muscles cross 1-4 coordinates
(median 3), so ~91% of the Horner arithmetic is on all-zero coefficients. 16
coordinates are crossed by no muscle at all (6 pelvis, 10 arm).

Gathering each muscle's own crossed coordinates -- a (92, 4, 6) tensor, padded to
index 0 with zero coefficients so padding needs no mask -- reproduces the dense
result **exactly** (0.0 difference on both length and moment arm):

| | dense (92 x 33) | gathered (92 x 4) | |
|---|---|---|---|
| length only (what `constraints()` needs) | 0.0993 ms | 0.0509 ms | 2.0x |
| length + moment arm (`forward()`, the Jacobian) | 0.2714 ms | 0.0645 ms | 4.2x |

Below the 12x arithmetic bound because XLA already folds some of the zero
coefficients -- they are compile-time constants -- which is worth knowing before
assuming a sparse layout buys the full ratio.

**This is second-order.** The whole actuator constraint block is 0.119 ms against
a 75 ms Jacobian. P2 is worth doing after P1, not before.

---

## What is *not* wrong

Three hypotheses worth stating as ruled out, because they are the natural guesses.

**N1. The muscle model is already vectorised.** There is no per-muscle Python
loop and no per-muscle dispatch anywhere in the evaluation path. `muscle_constants`
are (n_muscles, 1) columns; the constitutive curves are elementwise `jnp`
expressions over the whole muscle array; the path polynomials are one padded
shared-degree tensor evaluated with a single batched Horner whose only Python loop
is over the 6 coefficients (the standard unrolled-at-trace-time form). A
"vectorise it with a shared-size polynomial" change is already the shipped design.
The remaining inefficiency (P2) is padding over *coordinates*, not over muscles or
degrees.

**N2. `MultiActuator` is not in this path.** `actuator_parser._assemble` groups by
*type*, not per muscle, so 92 muscles become one `Thelen2003` instance and the
wrapper is never constructed here. Worth knowing anyway, because it is a live
trap: `MultiActuator.jacobian` deliberately declines to reproduce the per-node
sparse structure and instead takes a plain `jax.jacobian` of the whole
concatenated constraint vector, declaring `n_constraints * (nnodes * nvpn + 1)`
entries. For this problem that would be **~25 million** against Hill2d's 2.5
million. So adding a second actuator type -- even one contributing *no
constraints*, like the arm `CoordinateActuator`s `gait3d_muscle.yaml` intends --
would multiply this block's cost by roughly the node count. If P1 is implemented,
`MultiActuator` should delegate to the single constraint-bearing member when there
is exactly one, rather than fall back to the dense path.

**N3. Muscles are independent of RNEA, and already computed first.**
`calc_actuator_forces` reads only `states` and `constants`;
`Millard2012.forward` needs `q` and its own actuator states, nothing else. In
`dynamics._conf_core` the fused-contact path already evaluates actuators *before*
`run["rnea_contact"]`. So the ordering intuition is right, and it is already what
happens. Note also that the contact-fusion trick does **not** transfer to muscles:
contact needed per-body forward kinematics, which RNEA's first pass already
carries, whereas muscles need only `q`, which is an input. There is nothing to
harvest from the recursion.

---

## Recommendations

### P1 as implemented

Shipped as `Hill2d._structured_equilibrium_blocks`, with the constitutive curves
factored into `Millard2012._muscle_equations_from_length` /
`Thelen2003._muscle_equations_from_length` so muscle-tendon length can be passed
in rather than recomputed from `q`. No curve is duplicated -- the factored methods
*are* the curves, and `muscle_equations` now only unpacks states and evaluates the
path polynomial.

**The emitted `rows`, `cols` and `get_nnz` are unchanged.** Only how the data is
computed differs. That was deliberate: cyipopt requires the returned `data`
length to equal what `jacobianstructure()` first declared, exactly, so leaving
the structure alone removes the one way this change could break the solve
silently. Shrinking the declared pattern is a separate step.

`Hill2d`'s own gait2d curves have no `_muscle_equations_from_length`, so the
structured path feature-detects and falls back to autodiff for them -- the
dorschky2019 2D path is untouched.

Verified through the library, forcing each path with `jax.clear_caches()` between
(without which JAX reuses the other path's trace, and both legs run the same code
while appearing to match perfectly -- that happened, and briefly looked like a
clean result):

| | |
|---|---|
| relative difference vs autodiff | **3.3e-16** |
| `rows` / `cols` identical | yes |
| emitted length vs `get_nnz()` | 2,520,800 = 2,520,800 |
| nonzero sets | identical, 15,220 each |
| **block cost** | 91.6 -> **11.5 ms (8.0x)** |
| full test suite | 153 passed, 4 skipped (unchanged) |

8.0x rather than the 40x the isolated prototype showed, because only the vmapped
`c1` (force-equilibrium) block is structured. The `c2` activation-dynamics block
still takes one reverse pass per muscle; its function is far cheaper, but it is
now the largest remaining term and is the obvious next step.

#### What it bought end to end

Same process, both Collocations built back to back, evaluated at the same initial
guess (each leg builds its own, because the two paths detect different sparsity
and that difference is part of the effect):

| | autodiff | structured | |
|---|---|---|---|
| `problem.jacobian(x)` | 215.58 ms | **98.95 ms** | 2.18x |
| `problem.constraints(x)` | 1.709 ms | 1.137 ms | 1.50x |
| declared sparsity | 147,165 | **81,446** | 1.81x fewer |

And on the 500-iteration walking solve:

| | before | after |
|---|---|---|
| **per iteration** | 534.6 ms | **297.7 ms (1.80x)** |
| MUMPS augmented system | 373.8 ms/it | **110.8 ms/it (3.37x)** |
| final objective / violation | 2.89e+01 / 2.68e-01 | 1.05e+01 / 1.08e-01 |

**Most of that came from C4, not from P1.** The 8x on the block barely reaches
`problem.jacobian` -- XLA was already dead-coding much of the dense block inside
the compiled path, exactly as this document warned before the change was made.
What actually paid was removing 65,719 NaN sites from the sparsity pattern, which
made the sparse factorisation 3.4x faster: 1.81x fewer nonzeros buying 3.37x is
the usual superlinear scaling of sparse LU. The performance change delivered
through the correctness bug it exposed.

Note the two runs no longer follow the same trajectory -- a different Jacobian
pattern means a different route through the same problem -- so per-iteration is
the comparable figure and the objective/violation improvement is a separate
(favourable) observation rather than a speedup. An earlier reading of this table
concluded "the Jacobian is unchanged end to end", which was wrong: it compared
per-call costs measured at each run's *own* final iterate, i.e. at two different
states.

Regression test: `tests/test_muscle_jacobian_structure.py`. It checks the match at
a state where `Lce_dot != 0` -- the natural test state repeats one pose across
nodes, making the `dur`-column derivative identically zero on both sides, so it
would "match" without being exercised -- and asserts the NaN property of C4.

### The original plan, for reference

**Minimal change, P1** -- stay inside `Hill2d.jacobian`, which already has the
right per-node vmapped block structure and the right column bookkeeping. The waste
is entirely that each inner `jax.jacobian(c1_pair, argnums=(0,1,2))` differentiates
w.r.t. the whole `States` object and then emits all `nvpn` columns per row.
Replace those with the four JVPs above and emit only the columns that exist: each
muscle's crossed coordinates, its own `Lce`/`a`, the predecessor's `Lce`, and the
`dur` column. `get_nnz` must be updated to match exactly -- cyipopt requires the
returned `data` length to equal what `jacobianstructure()` first declared, which
is the constraint that makes this a careful change rather than a small one. The
same treatment applies to the `c2`/`c3` activation rows, where the dependency
(`a_curr`, `a_prev`, `e_prev`, `h`) is even simpler.

Expected gain, stated carefully. The block costs 75 ms measured standalone and
would cost ~1 ms structured. But **75 ms is an upper bound on the end-to-end
saving, not the saving itself**, and the profile says so: the raw
`dynamics: jacobian (all nodes)` is 335 ms while `problem.jacobian(x)` -- the same
Jacobian, compiled through the pruned sparsity pattern -- is 200 ms. XLA is
already eliminating some work for entries the gather never reads, so part of the
dense block may already be dead code. How much is not measured here.

So: somewhere between "noticeable" and "1.6x on the whole Jacobian", and the
honest way to settle it is to implement it and re-run
`bench_duration.py --problem walking-muscle`. Amdahl applies either way -- the
remaining ~125 ms is the dynamics block and the contact Jacobian, neither of which
this touches.

**Best change, P1 + P2 + the sparsity declaration.** Declaring the true sparsity
(~15,000 entries rather than 2,520,800) is what makes the gain reach IPOPT rather
than stopping at the block: today the problem's sampled sparsity detection already
prunes 2,768,960 declared entries down to 147,165, so the dense block is computed
and then thrown away. Declaring it correctly removes both the computation and the
20 MB of data movement per call.

**Cheapest thing on this page, and unrelated to speed:** a test comparing fitted
muscle-tendon lengths and moment arms against OpenSim across each coordinate's
range, and at off-axis poses. Both C1 and C2 would have been caught by it, and
`scratch/check_muscle_path_fit.py` is most of the way to being it.

**Order.** With C1 measured properly at gait amplitudes (6-10%, not 60%) the case
is closer than it first looked, so here it is as a judgement rather than a verdict:

* **The test is unambiguously first.** Comparing fitted lengths and moment arms
  against OpenSim costs an afternoon, would have caught both C1 and C2, and turns
  every later change into something checkable.
* **C2 next.** A wrong-*sign* moment arm is a different category of error from a
  10% one, the affected muscles are named, and mitigation is cheap (fit over the
  used sub-range, or constrain the endpoint derivatives).
* **C1 versus P1 is a real trade.** A multivariate refit buys 6-10% accuracy at
  gait amplitudes for a substantial change to the fitting code; P1 buys ~1.15x on
  solve time for a careful but localised change. Neither dominates. If C1 is done,
  do it before P2 -- it changes the coefficient tensor's shape, which is exactly
  what P2 reorganises, so P2 first means doing P2 twice.

If the goal is faster muscle-driven gait rather than more correct muscle-driven
gait, **the linear solver is the lever, not the muscle model**: `ma57`/`ma97` in
place of MUMPS, already the standing recommendation in
`performance_bottlenecks.md` and now implicated in a fourth problem at 70%.

---

## Reproducing

From the biosym repo root, with `../biosym_projects/3d_simulations` alongside:

```bash
# Component attribution (P1's headline; ~10 min, mostly compiling)
.venv/bin/python3 benchmarks/bench_ocp_components.py \
    --config configs/walking3d_muscle.yaml --chdir ../biosym_projects/3d_simulations

# The constraint block's true structure, and the rank-1 test (P1)
.venv/bin/python3 scratch/probe_muscle_structure.py \
    --config configs/walking3d_muscle.yaml --chdir ../biosym_projects/3d_simulations

# The structured Jacobian: correctness and cost (P1)
.venv/bin/python3 scratch/proto_muscle_jacobian.py \
    --config configs/walking3d_muscle.yaml --chdir ../biosym_projects/3d_simulations

# Dense vs gathered path polynomial (P2)
.venv/bin/python3 scratch/proto_muscle_path_gather.py \
    --config configs/walking3d_muscle.yaml --chdir ../biosym_projects/3d_simulations

# Path fit against OpenSim: separability (C1). Needs the opensim package.
.venv/bin/python3 scratch/check_muscle_path_fit.py \
    --osim ../biosym_projects/3d_simulations/models/gait3d_pelvis213.osim \
    --config configs/walking3d_muscle.yaml --chdir ../biosym_projects/3d_simulations

# Endpoint derivative errors and sign flips (C2)
.venv/bin/python3 scratch/diagnose_moment_arm_error.py \
    --osim ../biosym_projects/3d_simulations/models/gait3d_pelvis213.osim \
    --config configs/walking3d_muscle.yaml --chdir ../biosym_projects/3d_simulations

# How C1's error grows with displacement from the fit pose -- the table to quote
.venv/bin/python3 scratch/check_path_fit_vs_displacement.py \
    --osim ../biosym_projects/3d_simulations/models/gait3d_pelvis213.osim \
    --config configs/walking3d_muscle.yaml --chdir ../biosym_projects/3d_simulations

# Which fit configuration to use, scored on held-out poses (the four rounds that
# chose degree 7). Talks to OpenSim directly and never builds a biosym model, so
# a configuration costs seconds rather than a ~4 min rebuild.
.venv/bin/python3 scratch/sweep_path_fit_config.py \
    --osim ../biosym_projects/3d_simulations/models/gait3d_pelvis213.osim

# What the chosen basis costs to evaluate, by term count
.venv/bin/python3 scratch/bench_path_eval_cost.py

# The path evaluation against a NumPy reference and jax.jacobian -- no OpenSim,
# no model build, so this is the one to run after touching the evaluation
.venv/bin/python3 scratch/check_multivariate_eval.py

# Where reverse mode fails and forward mode does not (C4). Every row should now
# read 0 / 0; a nonzero column means a muscle curve has an unbounded branch again
.venv/bin/python3 scratch/probe_nan_band.py

# The Millard curve splines against OpenSim's Bezier, and the knot-count trade
# (C5). Needs only the `opensim` package -- no model file, no build
.venv/bin/python3 scratch/check_millard_curve_fit.py
```

Note that the three OpenSim checkers each rebuild the model (~4 min) because
`biosym_fit` calls `BiosymModel` directly rather than `load_model`. That is
deliberate: the model cache is keyed on the model file's contents and the fit
flags, **not** on the fitting code, so a cached entry built by a previous version
of the fit would be served silently and the checker would grade the wrong
polynomial. After changing `_fit_muscle_paths`, delete `~/.biosym/*_musclefit.cpkl`
before running anything that does go through the cache.

And from `biosym_projects/3d_simulations`, for the end-to-end numbers (~5 min each
after the model cache is warm; the first muscle build costs ~169 s more):

```bash
$BIOSYM scripts/bench_duration.py --problem walking-muscle --paths fused --max-iter 500
$BIOSYM scripts/bench_duration.py --problem walking        --paths fused --max-iter 500
```

Neither muscle-driven run converges -- both stop on the iteration cap at
`max|g|` 2.68e-01, which is a large violation, not a nearly-feasible one. The
per-iteration costs are still valid (both runs follow the identical trajectory),
but nothing here should be read as "a muscle-driven gait solution". C3's
unactuated arms and C1's path error are both plausible contributors, and
separating them is future work.
