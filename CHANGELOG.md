# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) (+ the Migration Guide),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] -

### Changed

* ``additional_parameters.transform_fit`` (model yaml, OpenSim models) now defaults to ``toolbox``: a ``SimmSpline`` transform axis (knee translations, patella) becomes the degree-4 least-squares ``polyfit`` through the spline knots that the BioMAC-Sim-Toolbox uses, instead of the anchored fit up to degree 7 (``transform_fit: anchored`` restores it). The two differ by 0.1-0.4 mm at the foot, which is a 1-3 % body-weight change of the contact forces.
* `metabolics.bhargava_act_rate`: the shortening-lengthening heat is the nominal Bhargava model's again, and the slow-twitch activation heat is `4/pi * a` instead of `sin(pi/2 a)`. The BioMAC-Sim-Toolbox's smooth variants (`getEratec_bhargava`, `bhargavaact`) attach the shortening coefficient `0.16 a F_iso F_max + 0.18 F_ce` to the lengthening velocity and `0.157 F_ce` to the shortening velocity (against their own comments and the nominal `getErate_bhargava`), which gives a large heat credit while the muscle lengthens and a shortening heat about three times too small. biosym uses `S = -(0.16 a F_iso F_max + 0.18 F_ce) v_s - 0.157 smoothmax(0, F_ce v_ce l_ceopt)`, i.e. the larger coefficient on shortening and the nominal model's small credit while lengthening, written as 0.157 times the power the muscle absorbs with the smoothing of the work term (`0.5 (x + sqrt(x^2 + epsilon^2))`) instead of `0.157 F_ce v_l` with a smoothed lengthening velocity, which left `epsilon l_ceopt / 2` of lengthening velocity at zero velocity (a credit of a few mW per muscle, up to six times the absorbed power in the 1.2 m/s solutions; now at most 0.189 times, against 0.157 for `|v| >> epsilon`). The sine `sin(pi/2 a)` is concave in `a`, which makes the activation heat of slow-twitch muscles reward switching activation on and off; the line has the same integral over `a` in [0, 1] (the slope stays `4/pi` beyond `a = 1`). The activation terms switch at `a = 1` through a smooth maximum (width 0.01) instead of the toolbox's `max(a - 1, 0)` and `min(a, 1)`, whose second derivative jumps from 0 to 2 there; the rate changes by less than 1e-4 of the activation heat away from `a = 1`. Restoring the nominal heat alone raises the metabolic rate of the 1.2 m/s solutions optimised with the toolbox's heat by about 14 %. The fast-twitch activation, maintenance and work terms are the toolbox's, and the MATLAB reference test (with the changed terms swapped) still matches. The module docstring of `biosym.model.actuators.metabolics` lists every difference from the nominal model. Solutions optimised with the toolbox form are not optima of this cost.
* `tests/test_metabolics.py` (regression of `bhargava_act_rate` against MATLAB `getEratec_bhargavaact`) is removed: the function now differs from the toolbox on purpose, and a test against a rewritten reference would only repeat the code. `tests/data/bhargavaact_reference*.npz` are no longer used.
* `gait3d_muscle_data`: the muscle paths are fitted as the BioMAC-Sim-Toolbox does (`Gait3d/computeMomentArms.m`) and no longer as the degree-7 multivariate fit: stepwise regression of a polynomial of the coordinates on the OpenSim moment arms, uniform 6-point grid per coordinate, total degree at most 4, at most 40 terms, stop at 5 % RMS moment-arm error or when a term gains less than 1 % (`OsimParser._fit_muscle_paths(path_fit="toolbox")`, `_stepwise_select`). The polynomials have a few terms (toolbox: 4-11 per muscle) instead of up to 330. `GENERATOR_VERSION` is 2, so cached muscle data is refitted. `shifted_terms` drops terms that cancel exactly.
* `cot_term`: the error for a muscle model without `gamma` no longer says "Thelen2003 only" (`Gait3dMuscle` is supported as well).
* `biosym.results`: the default `load_frac` (a contact counts as loaded above this fraction of body weight) is raised from 2 % to 5 % BW, which changes duty factors, footfall diagrams and touchdown/liftoff.

### Added

* `metabolic_cost_term` objective: gravity times the cost of transport, `((mean Edot) / m + 1 W/kg) / speed` in J/(kg m), without the logarithm or exponent of `cot_term`; same options and requirements as `cot_term`.
* Every `*_term` objective is also available without the suffix (`effort`, `jerk`, `cot`, `state_prior`, `heelstrike_variance`, `metabolic_cost`, ...), and the state prior as `biomechpriorvae` and `biomechprior`, e.g. `- name: effort` in a yaml.
* Implicit ground contact (`implicit="true"`): `contact_states="cop"` (contact XML) takes the force, the centre of pressure relative to the body origin and the free vertical moment as the states of each body (`Fx Fy Fz Rx Ry Rz My`) and computes the moment as `R x F + My e_y` in the dynamics, with one more row per body tying `R` to the ground plane; `cop_bound` (default 1 m) bounds `R`. `contact_states="wrench"` (force and moment, 6 per body) stays the default. Contact models can give their own state bounds (`state_bounds`), used by `ocp.utils.settings`; the periodicity mirror flips `Rz` as it does `Fz`, `Mx`, `My`.
* `biosym-view` / `viewer3d.view_solution` / `Collocation.view` open the viewer in the default browser, as the optimisation dashboard does (`open_browser=True`, `--no-browser` on the command line).
* `gait3d_muscle_data` (`biosym/model/actuators/gait3d_muscle_data.py`): the muscle data of `Gait3dMuscle` made from the `.osim` alone (parameters from the `Thelen2003Muscle` entries, paths from the multivariate polynomial fit, fitted over the passive ranges of the yaml's joints and rewritten as polynomials of the coordinates) as a managed cache: `muscle_model: gait3d` without `muscle_data` (or `muscle_data: auto`) builds the file on the first model build, keeps it under `~/.biosym/muscle_data` (`$BIOSYM_CACHE_DIR`) and refits when the model, the ranges or the generator change; `muscle_data: file.npz` still names a file (used as it is, made there when missing). Against the toolbox's table of the SIPP model the paths differ by a median of 0.4 mm in length and 1 mm in moment arm (maximum 7 mm and 17 mm).
* The model cache hash includes an explicitly named `muscle_data` file.
* `cot_term` options `lengthening_heat: false` (drops the lengthening term of the Bhargava shortening-lengthening heat, so lengthening is free and earns no heat) and `fast_twitch: <fraction>` (one fast-twitch fibre fraction for every muscle instead of the toolbox's table).
* `cot_term` option `metabolic_model: umberger`: the Umberger et al. (2010) energy model of the BioMAC-Sim-Toolbox (`getErate_Umberger`, `metabolics.umberger_rate`), non-smooth, for post-evaluating the metabolic cost of a solution (J/kg/m = `CoT * g`); `bhargavaact` stays the default.
* `heelstrike_variance_term` objective: the heel-strike variance penalty of the BioMAC-Sim-Toolbox (`heelstrikeVariancePenalty.m`, weight 100 in `running3D.m`). Per contact sphere (right sphere cycle = right half cycle then its left partner shifted by the step `dur * speed`) the force-weighted standard deviation of the loaded x and z positions, `max(0, std - std_limit)^2` summed; it punishes double heel strikes. Same smoothing constants as the toolbox; gradient by autodiff. On the 1.33 m/s solutions it is about 1e-9 for the single-step gaits and 1.2-1.4 for the two double-step ones.

* `BiosymModel`: the symbolic forward kinematics (`run["FK"]`, `"FK_vis"`, `"FK_marker"`, `"FK_dot"`, `"FK_ddot"`), about 95 % of the build time (about 100 s for the SIPP model), is built when one of its entries is first read (`run[key]`, `key in run`, `run.get(key)`) and not with the model. Dynamics (RNEA), contact and the actuators do not read it, so a solve without a constraint or objective on body positions never builds it; `com_height`, `hip_height`, `horizontal_spacing`, `track_markers` and the result plots build it on demand. Cached models stay lazy. There is no switch: a model always builds it on first read.

* Test that every ``tau`` index sits at the position of its own coordinate in the DOF vector (``tests/test_welded_joints.py``).

* Added ``scripts/benchmark_omp_gait2d.py`` to compare standing and walking gait2d IPOPT solve times, iteration counts, and time per iteration with the default OpenMP setting and ``OMP_NUM_THREADS=1``.

* Analytic Jacobian of the muscle joint torque (on by default) (`Millard2012`/`Thelen2003`): the torque is `sum_i M_ij(q) F_see_i(Lm_i(q), Lce_i)` and depends on `q` and `Lce` only, so a `custom_jvp` supplies `dtau/dLce = M * dF/dLce` and `dtau/dq = -sum_i (H_i F_i + M M^T dF/dLm)` (path-polynomial Hessian `H_i`) instead of differentiating the path-polynomial gathers and scatters. On by default; turn it off with `additional_parameters.actuators.fast_torque_jacobian: false` in the model yaml or `BIOSYM_FAST_MUSCLE_JACOBIAN=0`. On the 92-muscle gait3d problem it cuts the dynamics Jacobian from about 325 ms to 23 ms (49 nodes) and agrees with autodiff to 1e-16. Derivatives with respect to the constants are not propagated.
* Integrated the `FossilGaitSim` branch: four passive-torque types (damping, range-limit spring, in-range spring, double-exponential stiffness), hip-height / horizontal-spacing / no-slip / `contact_share` constraints, positive-work objective, opt-in acceleration and cost normalisation by limb length, `effort_term` weighting options (`volumeweighted`, `equal`, `strength`, `custom`), contact forces applied at the contact point (`application_point`), and the new `biosym.results` package (metrics, plots, writers, tracking) which replaces `biosym.utils.reporting`.
* `biosym.visualization.stickfigure` and `opensim_viewer` moved to `biosym.results`; imports in examples, tests and docs updated.
* Learned state prior (BiomechPriorVAE, 50 features: 23 coordinates, 23 velocities, 4 foot-force channels): `biosym.utils.state_prior` is a JAX-only forward pass of the packaged `biosym/data/priors/state_prior_q_qdot_F_50.npz` (float32, ~3 MB, with SHA-256 provenance of the checkpoint and scaler; workstation checkpoint verified byte-identical to `gambimar/BiomechPriorVAE`, commit 2ae9d2d), and the `state_prior_term` objective scores a gait by the reconstruction NLL of its states (KL is training-only and not used). Numerics follow the PyTorch reference (RMSNorm eps = float32 eps, exact GELU, variance floor 1e-6 with straight-through gradient, knee sign flip) and are regression-tested against it. The exporter `scripts/export_state_prior.py` is the only place that needs PyTorch.
* `cot_term` objective and `biosym.model.actuators.metabolics`: log cost of transport from the smooth, activation-driven Bhargava model (`bhargavaact` of the BioMAC-Sim-Toolbox), regression-tested against the MATLAB function, including activation up to 5 (the toolbox bound). `cot_term` feeds it the toolbox's inputs (contraction length along the tendon `s` and its forward difference, `forceCE = Fmax (a F1 F2 cos(alpha) + 0.001 sdot)`) and evaluates all `nnodes_dur - 1` intervals of a periodic problem.
* `.osim` ground contact: `SmoothSphereHalfSpaceForce` (sphere on half space, Hertz + Hunt-Crossley) is read as a Hunt-Crossley contact, and forces with equal parameters are batched into one model (a model with one force per sphere no longer yields one contact model per sphere).
* `biosym.results.viewer3d`: a half-cycle solution (periodicity `symmetry: true`) is expanded to the full gait cycle before it is played (`expand_half_cycle`: left/right swapped, the `mirror_negate` coordinates sign-flipped, `pelvis_tx` carried on), instead of tiling the half cycle, which jumped at every wrap. `ocp.view()` and `biosym-view` read the symmetry from the saved settings.
* The default IPOPT linear solver is `ma97` when HSL is found (was `ma57`; `mumps` without HSL). On 300 iterations of the 3D muscle-driven walking problem ma97 solved in 88 s against 99 s for ma57 and 112 s for mumps (factorisation 24 s against 43 s for ma57); the iteration paths differ between solvers, so the objective values at 300 iterations are not comparable.
* `Gait3dMuscle` (`actuator_models/gait3d_muscle.py`, selected with `muscle_model: gait3d`): the muscle of the BioMAC-Sim-Toolbox's Gait3d model (`gait3d_pelvis213.c`), equation by equation: its contraction dynamics (activation-dependent maximal shortening speed, slope-matched lengthening branch, quadratic passive and tendon curves, damping on `sdot`, constant fibre thickness), its muscle-path polynomials with their coefficients read from `muscle_data` and the linear continuation of every power outside the fitted range, its implicit-Euler activation dynamics and its state bounds (activation and excitation up to 5, fibre length up to 3). Selected with `additional_parameters.actuators: {muscle_model: biomac, muscle_data: <npz>}` in the model yaml (data from `scripts/make_biomac_muscle_data.py`). At a converged toolbox solution used as a biosym initial guess the force-equilibrium residual drops from 6.4 (De Groote) to 1e-3 of Fmax and the activation residual from 0.63 to 1e-8. `Hill2d` gained an overridable `_activation_residual` (default unchanged; an override gets its constraint Jacobian by autodiff).
* `ImplicitContact` (`contact/implicit_contact.py`, `implicit="true"` on a contact XML): the contact forces and moments of every contact body are states in body weights, the dynamics read them, and a constraint per node ties them to the wrapped law; initial guesses without them are filled from the law, and the periodicity mirror flips `Fz`, `Mx`, `My` (and `Rz` with `contact_states="cop"`). On the SIPP walking problem it converged to a better objective than the explicit law (-2.50 against -2.1) at the same cost per iteration.
* `DeGroote2016` muscle (`actuator_models/degroote2016.py`): the Hill-type muscle of De Groote et al. (2016) with curves designed for direct collocation (sum-of-Gaussians active force-length, asinh force-velocity, exponential passive and tendon curves; no branches or zero clamps, exponentials capped against overflow, tendon exponent from the muscle's `FmaxTendonStrain`). It shares the structure of `Thelen2003` (states, activation dynamics, fitted paths, analytic torque Jacobian). `DeGrooteFregly2016Muscle` is read natively, and the model yaml can build OpenSim `Thelen2003Muscle`s as `DeGroote2016` with `additional_parameters.actuators: {muscle_model: degroote2016}` (or as `Gait3dMuscle` with `muscle_model: gait3d`). `Thelen2003` stays the default for `Thelen2003Muscle`s and now warns that it is not suited for simulation (non-smooth force-velocity at zero velocity, zero-clamped passive and tendon curves) and names the override. The OpenSim file's `Af`, `Flen` and `KshapeActive` are ignored (`KshapeActive` only feeds the Bhargava cost).
* `biosym.results.viewer3d`: the contact spheres of the model are drawn (blue, red while they penetrate the ground; switch in the panel), and the muscles as lines through their `.osim` path points, coloured by the solution's activation (`muscle_paths`; moving path points are skipped, wrapping is ignored; switch in the panel). The "Follow pelvis" switch became "Lock pelvis" (on by default): the pelvis travel loses its straight start-to-end line and its mean (`pelvis_drift`), so the model sways in place and ends where it started while the floor grid moves with it.
* `PassiveTorques`: opt-in quadratic range wall of the BioMAC-Sim-Toolbox, `limit_quadratic` [N.m/rad^2] with its own `passive_lower` / `passive_upper` (default: the joint range): `K2 max(p_lo - q, 0)^2 - K2 max(q - p_hi, 0)^2`, exactly zero inside the range. With `spring_stiffness` / `spring_ref` (K1 about the neutral angle) and `damping` it reproduces the toolbox's passive joint moment (`gait3d_pelvis213.c`); `components()` reports it as `quadratic`. The toolbox's passive ranges are the muscle-path fitting ranges (ankle +-38 deg, mtp -8..48 deg, ...), not the .osim ranges, which biosym's linear 5000 N.m/rad softplus wall used.
* `HuntCrossley` friction acts at the contact station `R - x_+/2` below the sphere centre: the slip velocity is the centre's tangential velocity plus `omega x (-(R - x_+/2) n)`, so a rolling foot does not slip. The contact base class now passes the angular velocity of every geometry's body (`pen["angular_velocity"]`, ground frame) to force laws, from both the autodiff and the RNEA kinematics paths.
* Contact XML files accept optional `eps_depth`, `eps_diss` and `grad_bias` for Hunt-Crossley, so smoothing constants that an `.osim` cannot hold can be supplied as an extra XML. The 3D viewer reads OpenSim 4 geometry (`attached_geometry` / `Mesh`) as well as OpenSim 3 (`VisibleObject`).
* `MultiActuator` (muscles plus torque actuators) provides `state_vector` and the periodic-wrap mirror of its combined actuator states, so symmetric (half-cycle) periodicity works for such models; Hill-type members map their state indices through their start in the combined block.
* `MultiActuator.jacobian` assembles the members' own sparse Jacobians (each on its slice of the states, columns moved into the combined layout) instead of a fully dense autodiff block, which for a 3D muscle model had about 165 million entries; the dense version is kept as `_jacobian_dense_reference` and the two agree to 1e-12.
* Symmetric (half-cycle) periodicity can use a true left/right mirror: `periodicity: {symmetry: true, mirror_negate: [pelvis_rotation, pelvis_obliquity, pelvis_tz, lumbar_bending, lumbar_rotation]}` multiplies the mirrored last node by -1 for the named coordinates (and their velocities), in the periodicity constraint and Jacobian and in the wrap velocity of the dynamics. Without `mirror_negate` the mirror is the pure left/right permutation, as before (with the existing warning). `periodicity.mirror_pose_error(model, negate)` checks a choice against the model's own forward kinematics (for the gait3d model the permutation alone is off by 1.1 m, with the five coordinates negated by 1e-7 m). The wrong mirror produced fibre-length jumps of up to a full optimal length across the wrap interval for the trunk muscles (`intobl`, `extobl`, `ercspn`), because their path lengths differ by up to 6.8 cm between the permuted poses.
* `bounds.coordinate_ranges` (with `coordinate_ranges_unit: deg`): narrow coordinate ranges by name or `fnmatch` pattern, at every node.
* `effort_term` on models with several actuator groups (e.g. muscles plus arm torque actuators): `select: muscles | torques | all`, per-group columns and weights, `gear_normalized` (default true) so torque actuators are penalised through their normalised control as in the BioMAC toolbox, and an explicit `gear` (scalar or per actuator) for models whose file folds the gear ratio into the control bounds, leaving the actuator's `optimal_force` at 1.
* `biosym.results.viewer3d`, `ocp.view()` and the `biosym-view` command: interactive 3D viewer (viser, a regular dependency). Loads the model's `.vtp` geometry (found next to the `.osim`, or via `BIOSYM_GEOMETRY_DIR`; stick-figure fallback), poses it with the model's forward kinematics and plays a solution in the browser with speed, frame, camera-preset and follow-pelvis controls; `biosym-view --still out.png --frame N` (and `viewer3d.save_still`) writes a multi-view image without a browser.
* Example `examples/advanced/gait3d_state_prior/`: muscle-driven 3D walking with the state prior.
* `additional_parameters.joints` accepts both the global `jointK2`/`jointD`/`exclude` defaults and per-joint passive overrides (`damping`, `spring_stiffness`, ...). The speed constraint accepts `speed_coordinate` as an alias of `coordinate`.

### Changed

* Contact: ground contact is evaluated by the array-based pipeline (batched `_pair_force`, numeric `BodyKinematics`); the fused RNEA contact path (`kinematics_spec` / `forward_from_kinematics`) now reuses it through `_contributions_from_geometry`. The Hertz coefficient of `HuntCrossley` stays per pair (scales with sqrt(radius)). `BodyKinematics` now applies rotated joint frames (`body_orientation`) and driven joints (CustomJoint secondary axes), so it agrees with the model's forward kinematics on 3D OpenSim models.
* Actuators: `optimal_force` is folded into the control bounds by the actuator parser; the actuator-side `optimal_force` factor stays at 1.0 so it is not applied twice.

### Fixed

* `CoordinateActuator.forward` and `TorqueActuator.forward` indexed the generalized-force vector with the position of the joint in `model.dicts["joints"]` (every flat joint, with the locked, welded and driven ones) instead of the coordinate index. On the SIPP runmad model the right arm actuators therefore acted on the coordinates four places further on (`arm_flex_r_act` on `pro_sup_r`, `arm_add_r_act` on `arm_flex_l`, ...), the left arm actuators wrote outside the vector and acted on nothing, and five arm coordinates had no actuator. The force now lands on the coordinate the actuator names (`tests/test_coordinate_actuator_index.py`); a joint without coordinate is an error for a `CoordinateActuator` and carries no torque for a `TorqueActuator`.

* Models with zero gravity (`<gravity>0 0 0</gravity>`) gave NaN dynamics residuals: the residual normaliser (`bodymass * |g|`) in `dynamics` and `Model.reference_body_weight()` was zero. Both fall back to standard gravity as a scale when the model has none.

* Joint torques were applied to the wrong coordinates on models with driven or locked joints (``model.tau.combined_idx`` was built over every flat joint, including the coupled knee axes and the wrists, but used to index the vector of degrees of freedom). On the SIPP model this left ``ankle_angle_r``, ``subtalar_angle_r``, ``mtp_angle_l``, ``lumbar_extension`` and ``pro_sup_l`` without any muscle or passive torque, and silently dropped the last tau entries. The indices now count over the DOF joints only; the model cache filename carries a schema version so models cached before the fix are rebuilt.
* Documented the contact XML options ``application_point`` (``contact``/``center``) and ``contact_velocity`` (``instantaneous``/``backward_difference``) and the yaml option ``additional_parameters.actuators.state_bounds``.

* Integrated develop dynamics and solver updates with shared tracking data. GRF tracking now derives contact forces from optimization states while preserving selected channel order.
* Materialized derived state fields for marker position calculations and removed the marker objective's circular dependency on collocation utilities.
* Restored develop's pelvis bounds in the shared gait2d model while retaining experimental tracking markers.
* Preserved variance weighting and prefixed coordinate exclusions for angle tracking, and slope-aware contact visualization with body links.

## [0.1.12]

* No changes made, release 0.1.11 was messed up.

## [0.1.11]

* Fixed a body-weight/units bug in the `dynamics` constraint and the ground-contact model handoff: `body_weight` was being computed and passed around as raw mass (kg) instead of a force in Newtons (`mass * g`). Since the dynamics residual is force-valued, normalizing it by mass instead of weight left a leftover factor of `g` for any unresolved force imbalance, causing standing/walking collocation problems to stall (IPOPT constraint violation pegged at exactly `9.81`, ending in local infeasibility). Fixed in `constraints/dynamics.py`, `ocp/confun.py`, `model/model.py`, `contact_springdamper.py`, and `contact_models/gait2dc_contact.py` (removed a fragile `bw_n < 200` kg-vs-Newtons guessing heuristic that had papered over the same bug).
* Deprecated the `"1/BW"` special-case constraint weight (`confun.py`, `utils/reporting.py`): constraints needing body-weight normalization (e.g. `dynamics`) now do so internally and correctly in Newtons, so their residuals are already O(1) — a plain numeric weight (typically `1.0`) should be used instead. Using `"1/BW"` now raises a clear `ValueError`.
* Updated `examples/gait2d.py` and its generated docs gallery pages, plus the `dorschky2019` project's `standing2d.yaml`, to use `weight: 1.0` instead of the now-unsupported `"1/BW"`.
* Added full 3D model support, verified against `rajogopal2016.osim` (Rajagopal et al. 2016; 22 bodies, 39 DOF, 80 muscles): `CustomJoint`/`UniversalJoint` parsing (`biosym/model/joints/joint_models/custom_joint.py`, `universal_joint.py`), decomposed into biosym's existing hinge/slide `flat_joints` convention.
* Added a `dynamics_backend="aba"|"sympy"` option on `SimulationEnvironment` (`biosym/forward/simulation.py`), defaulting to the pure-JAX ABA kernel (`biosym/utils/aba.py`) for forward dynamics; the SymPy/Kane pipeline remains available and is still the better choice for small/2D models, where its compile cost is negligible. Implemented `SimulationEnvironment.run()` (previously an empty stub) as a fixed-step trajectory rollout, and added a `SimState` dataclass to carry state snapshots.
* Added muscle-path polynomial fitting from live OpenSim geometry (`OsimParser._fit_muscle_paths`, opt-in via `fit_muscle_paths=True` on `OsimParser`/`BiosymModel`, off by default since fitting a full muscle set is expensive — see `performance_bottlenecks.md`).
* `model.py`'s `load_model` (hash-based model cache) now accepts and caches on `fit_muscle_paths` (previously it wasn't even a `load_model` parameter, so any caller wanting muscles had to call `BiosymModel(..., fit_muscle_paths=True)` directly, bypassing the cache and re-paying the multi-minute fit on every run). The cache filename now also encodes `compile_eom`/`fit_muscle_paths` (previously the cache key came only from `BiosymModel._get_hash()`, which hashes file contents and is agnostic to either flag) — this closes a latent correctness gap too: switching either flag for the same model file could previously silently return a cached model built with the other flag's value. `biosym.ocp.collocation.Collocation`'s YAML `settings.fit_muscle_paths` option threads this through for OCP configs, mirroring `settings.compile_eom`.
* Added the `Millard2012` muscle actuator model (`biosym/model/actuators/actuator_models/millard2012.py`), consuming the fitted path polynomials for state-dependent length/moment arms, with real per-muscle curve parameters (force-length, force-velocity, tendon compliance, pennation) read from the OSIM XML. Wired into `actuator_parser` (`Millard2012EquilibriumMuscle` OSIM reader/builder), gracefully skipping muscles without fitted path data instead of failing model load.
* `actuator_parser` now reads OpenSim's `optimal_force` on `CoordinateActuator`/`TorqueActuator` and applies it as a control-to-generalized-force scale (previously ignored); non-finite `min_control`/`max_control` now fall back to a nominal +/-1 activation range instead of leaving unusable infinite bounds.
* Added a YAML-configurable actuator torque scale override (`additional_parameters.actuators.scale` block in `model.py`, per-joint or `default`, with an optional `max_activation`), and made the YAML `additional_parameters.actuators` block itself optional (previously mandatory whenever `additional_parameters` was present at all, even for contact-only YAMLs).
* Fixed `MultiActuator` (`biosym/model/actuators/multi_actuator.py`) to support combining two or more state-bearing actuator types in one model (e.g. muscles + coordinate actuators, as in Rajagopal2016): `forward()`/`reset()` now slice each member's own segment of the combined `states.actuator_model`/`constants.actuator_model` vectors instead of handing every member the full combined vector; added a `.bounds` property needed by OCP variable-bounds setup. Previously this only worked by accident because no existing model combined two state-bearing actuator types.
* `effort_term` now supports a `weighting` option ("volumeweighted" or "equal"), matching BioMAC-Sim-Toolbox's `effortTermMuscles.m`/`effortTermMusclesAct.m`: "volumeweighted" weights each actuator by `fmax * lceopt` (a muscle volume/mass proxy), normalized to sum to 1, and is now the **default** for muscle actuator models (falls back to "equal", i.e. `1/n_actuators`, for non-muscle/torque-driven models). **Behavior change:** the objective value is now a properly normalized weighted mean over actuators (weights summing to 1) instead of an unweighted, unnormalized sum — existing configs relying on the old raw-sum magnitude (e.g. tuned `effort_term` weights) will see a different effective scale (roughly divided by the number of actuators) and may need re-tuning.
* `effort_term` now also works for pure torque/coordinate-actuator models (previously `n_actuators = model.actuators.idx["a"].shape[0]` and `range_actuators = model.actuators.idx["a"]` assumed a Hill2d/Millard2012-style actuator exposing an `.idx["a"]` activation slice; `CoordinateActuator`/`TorqueActuator` have no such split, since their whole `actuator_model` state block already is one commanded-force value per actuator). Now uses `model.actuators.get_n_actuators()` and falls back to `jnp.arange(n_actuators)` when `.idx` isn't present.
* Added `model.run["mass_matrix"]`/`["forcing"]` computed via RNEA (`BiosymModel._register_rnea_mass_matrix_forcing`, `model.py`), used automatically whenever a model is built with `compile_eom=False` (previously these simply didn't exist for such models, since only the SymPy/Kane path registered them) — a drop-in replacement for `SimulationEnvironment`'s `"sympy"` forward-dynamics backend on such models.
* `biosym/constraints/dynamics.py`'s OCP `dynamics` constraint now uses a **direct RNEA residual** (`confun_rnea_tau`: `model.run["rnea"](states, constants) - tau_applied`) instead of the mass_matrix/forcing formulation whenever `compile_eom=False`. RNEA already fuses `M(q) qdd + C(q,qd) + g(q)` into one O(n) pass without forming `M` or the bias term separately, so reconstructing them (`n+2` extra RNEA calls) to then recompose `M @ qdd - forcing` is pure overhead when `qdd` is already known (an OCP decision variable, not something to solve for). Benchmarked on `rajogopal2016.osim` (39 DOF, `scratch/benchmark_rnea_vs_rnea_massmatrix.py`): the direct residual is ~3x faster per call and its Jacobian ~4.3x faster (both numerically identical to the reconstructed version) — since IPOPT calls the Jacobian roughly as often as the constraint itself in practice, the Jacobian cost dominates, and a naive per-call-only comparison would have understated the win (~3.9x faster end to end, weighting 2 constraint evals + 1 Jacobian eval per the observed IPOPT call pattern). No custom `jax.custom_jvp` was needed for this path either — unlike the mass_matrix/forcing formulation (which needs one to avoid differentiating through the full O(n^2) mass matrix), RNEA's own forward pass has no such intermediate to avoid, so plain reverse-mode `jax.jacobian` (already what `get_jacobian()` uses generically) is already efficient here, consistent with the earlier RNEA-Jacobian investigation. Unblocks OCP-based problems (e.g. a standing/equilibrium solve) on large 3D models like Rajagopal2016, where the SymPy/Kane symbolic derivation does not finish in practical time (confirmed: still running after 18+ minutes, vs. ~7s to build the same model with `compile_eom=False`).
* `biosym/constraints/dynamics.py`'s and `biosym/ocp/confun.py`'s `Constraint.ncons_model`/`Constraints.ncons_model` (the per-node dynamics-equation count) no longer requires `model.fr` (SymPy/Kane's residual vector, `compile_eom=True` only) — falls back to `model.coordinates.n` (the same value) for `compile_eom=False` models, needed for the OCP `dynamics` constraint to work at all on RNEA-backed models.
* Added `biosym.ocp.collocation.Collocation`'s YAML `settings.compile_eom` option (defaults to `True`, matching `BiosymModel`'s default), threaded through to `load_model`, so a collocation config can opt a model into the RNEA-backed dynamics path above.
* `MultiActuator` (`biosym/model/actuators/multi_actuator.py`) now proxies `constraints()`/`jacobian()` to constraint-bearing members (e.g. Hill2d/Millard2012's force-equilibrium + activation-dynamics constraints) — previously entirely missing, so any model mixing a constraint-bearing muscle actuator with another actuator type (e.g. Rajagopal2016's muscles + coordinate actuators) crashed with `AttributeError` the instant an OCP was built. `constraints()` forwards to each member (same per-member `_member_slices()` offsets `forward()` already uses) and concatenates. `jacobian()` deliberately does *not* hand-derive its own sparse structure the way Hill2d does (per-node/predecessor-node/dur-column bookkeeping) — instead it's a plain `jax.jacobian` of `MultiActuator`'s own `constraints()`, declaring every structurally-possible entry present (a fully dense block per constraint row, mirroring the same tradeoff `dynamics.py`'s own `nnodes==1` block already makes) rather than inventing new per-actuator-type sparse-Jacobian math. `get_nnz()` is overridden to match exactly (cyipopt requires this). Verified against a single-member Hill2d wrap (bit-for-bit identical constraints/Jacobian to calling Hill2d directly) and the real 97-actuator Rajagopal2016 model (66,665 nonzeros for the whole `dynamics` block — small and tractable, not the ~66x-worse naive estimate first feared).


## [0.1.10]

* Added a new advanced example (`examples/advanced/sliding_contact_gait2d.py`) demonstrating a sliding ground-contact gait2d model, plus matching XML/YAML model files and generated docs gallery pages.
* Updated the `gait2d.py` example and `standing2d.yaml`/`walking2d.yaml` example configs.
* Added `register_contact_model` in `contact_parser.py`, letting a user plug in a custom stateful ground-contact model (selected via `<ground_contact_model type="...">`) without editing the parser module.
* Minor updates to `hill2d.py` actuator model, `effort_term.py`/`track_grf.py` objectives, and `stickfigure.py` visualization.

## [0.1.9]

* Added a missing `gait2d_huntcrossley` model (actuators, ground contact, and YAML config) to the downloadable models.
* Added a `docs/downloads.rst` page for downloadable models.

## [0.1.8]

* Restructured the docs changelog: removed `docs/changelog.rst` in favor of including the root `CHANGELOG.md` directly.
* Added a downloadable-models section to the docs guides.
* Fixed the `uv.lock` file.

## [0.1.7]

* Unified the `dynamics` constraint: removed the separate `actuators` and `ground_contact` constraint modules (and `dynamics_unified.py`), folding their logic into a single expanded `dynamics.py` constraint. Example YAMLs and the `gait2d.py` example script were updated to drop the now-redundant constraint entries.
* Added an `opt_states` template (q + qd + gc + actuators) for the collocation state vector, with matching updates to objectives, initial-guess, and settings utilities.
* Fixed contact model bias terms in `contact_huntcrossley.py` and `contact_springdamper.py` so the solver always has a gradient toward the ground.
* Corrected constraint bookkeeping in the iteration logger and implemented a random initial guess for the standing problem.

## [0.1.6] - Refactor Changelog & Migration

This section details the API updates, structure changes, and deprecations introduced in version **0.1.6**.

### Summary of Key Changes

* **Transition to Namedtuples**: All model symbols and constants are now exposed as namedtuples instead of dictionaries.
* **Dot Notation Access**: Namedtuple values must be accessed using dot notation (e.g., `model.coordinates.names`) instead of dictionary bracket lookup (e.g., `model.coordinates['names']`).
* **Updated Data Structures**: The `States` and `Constants` structures in `biosym.utils.states` have been updated with the new state/constant symbols.

### Detailed Changes & Migration Instructions

#### 1. State Vectors & Symbols

All dynamic state variables and symbols are now organized into distinct namedtuples under the `model` class:

| Namedtuple | Description |
| --- | --- |
| `model.coordinates` | Model degrees of freedom / coordinates. |
| `model.speeds` | Generalized speeds. |
| `model.accs` | Generalized accelerations. |
| `model.tau` (formerly `model.forces`) | Generalized forces corresponding to the coordinates. |
| `model.ext_forces` | External forces acting on the system. |
| `model.ext_torques` | External torques acting on the system. |

> **Migration Tip:** These structures were previously dictionaries. You must now use **dot notation** to access their contents. For example, change `model.coordinates['names']` to `model.coordinates.names`.

#### 2. Model Constants

Similarly, physical constants have been converted from dictionaries to namedtuples. They are still located under the following attributes:

- `model.g`
- `model.mass` (previously `model.masses`)
- `model.inertia`
- `model.com`
- `model.offset`
- (and others...)

Like the state symbols, access these constants using **dot notation** instead of bracket notation.

#### 3. States & Constants Data Structures

The data structures in `biosym.utils.states` (e.g., the `States` and `Constants` classes) have been updated to support the new state and constant symbols:

* Contains `states.q`, `states.qd`, etc.
* **Breaking Change**: `states.model` and `constants.model` have been removed.
* **Breaking Change**: The `utils.states.StatesDict` class has been removed. Instead, please use `States` and `Constants` dataclasses directly.
* Older compatibility layers for accessing variables have been removed. Use the new JAX-compatible structures directly instead of accessing the legacy `model.coordinates` or `model.speeds` representations.
* States and Constants can be filtered by name using the `filter` method:

```python
filtered_states = model.default_states.filter(["q", "qd"])
filtered_constants = model.default_constants.filter(["g", "mass"])

# For convinience, all states / constants that were in the "model" field, can be accessed via:
model_states = model.default_states.filter("model").to_array()
model_constants = model.default_constants.filter("model").to_array()

# --> Can be concatenated to get the old model.states / model.constants
```

* **Deprecations**: `stack_dataclasses`, `reduce_dataclasses` and `dict_to_dataclass` were removed:
  - `concatenate` (from `dataclasses` module) should be used instead of `stack_dataclasses`.
  - `resample` is a new function for down/up sampling of states.
  - `reduce_dataclasses` is an open todo, lets see what this breaks.

#### 4. Internal SymPy Cleanups

* The large internal SymPy matrix bases `_v` and `_constants` have been removed. `_v` is reintroduced as `_symbols` as a convinient export helper.
* The `self._dynamic` SymPy matrix is now split into `self._dynamic_qd` (speeds) and `self._dynamic_qdd` (accelerations).

#### 5. Refactored parts of biosym

I hope that I have found all breaking changes (and continous ones) in the code base.

Currently, these files have been updated to the new state & constants representation:
* `model.model.py`
* `utils.states.py`
* `model.contact.contact_model.contact_points.py`
* `model.actuators.actuator_model.hill2d.py`
* `ocp`

This list is very non-exhaustive, there is a few lines that needed to be changed in every constraint and objective tbh :) (and in OCP etc.)

#### 6. New features: ABA and RNEA

Introduced RNEA and ABA, now with faster jacobians.

#### 7. Model.run dictionary

You can now call model.run functions with n-dimensional inputs, as long as the model states/constant dimenstions are last.
* **Breaking Change** Renamed `confun` and `jacobian` to `kane` and `kane_jacobian` to better reflect what they actually do.
* Added `rnea`, `aba`, `rnea_jacobian` and `aba_jacobian` functions.

#### 8. OCP Refactoring

The `biosym.ocp` module has been reorganised and updated to the new `States`/`Constants` structures.

**Module restructuring**

* `biosym/ocp/` now contains dedicated sub-modules:

  - `utils/initial_guess.py` – initial-guess helpers (migrated out of `collocation.py`)
  - `utils/settings.py` – settings processing (migrated out of `collocation.py`)
  - `utils/vectorize.py` – vectorisation utilities (formerly `ocp/utils.py`)
  - `utils/problem.py` – cyipopt interface (formerly inline in `collocation.py`)

**Breaking changes in constraints & objectives**

* All old dict-style accesses on `_ModelProperties` / `_ForceProperties` namedtuples have been removed. Use dot notation:

  | Old (broken) | New |
  | --- | --- |
  | `model.tau["n"]` | `model.tau.n` |
  | `model.tau["idx"]` | `model.tau.combined_idx` |
  | `model.coordinates["n"]` | `model.coordinates.n` |
  | `model.speeds["n"]` | `model.speeds.n` |

  Affected files: `constraints/actuators.py`, `objectives/effort_term.py`,
  `model/actuators/actuator_models/hill2d.py`,
  `model/contact/contact_models/gait2dc_contact.py`,
  `model/contact/contact_models/contact_points.py`.

* Constraint functions in `constraints/discretization.py`, `constraints/adaptive_h.py`,
  and `constraints/dynamics_unified.py` no longer access `states.h` or `states.states`.
  Step-size `h` is now read from `globals_dict.h` directly.

* `Collocation.solve` now returns a `namedtuple` for easier access and more intuitive result interactions.

**Conceptual change in periodicity**

(only planned yet) - don't have an extra node, we can just verify against the first
It may be that there is a periodic_expand function that mimics the creation of the last node.

#### 9. Misc updates

* Corrected plotting & framerate in stickfigure
* Performance optimizations in confun
* `constraints.dynamics` is set up to hold RNEA, ABA, Kane's method options for the future.

#### 10. Contact & Actuator Model refactor

* Now supports multiple contact point and multiple actuator models to be mixed.
* The base classes, `ContactModel` and `ActuatorModel`, have been refactored (...)
* Contact is split into `contact_geometries` and `contact_models`.
