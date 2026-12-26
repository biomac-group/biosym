# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) (+ the Migration Guide),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.3]

### Added

* `cot_term` / `metabolic_cost_term` option `fast_twitch_by_muscle`: the fast-twitch fibre fraction of single muscles, for example `{soleus: 0.27}` (names without `_r`/`_l`, both sides change; the other muscles keep the table value). Unknown muscle names, fractions outside [0, 1] and the combination with `fast_twitch` raise an error.

### Fixed

* Model cache: the file name of a cached model holds the JAX version. The pickled functions contain code of the JAX release that built them, so a model cached under one version could fail under another (cache written with 0.12.1, read with 0.12.2: `TypeError: _get_fastpath_data() takes 7 positional arguments but 8 were given`). Models are built once more after this update and after every JAX update.
* The examples `basic/01_model_loading_and_usage.py` and `basic/03_batching_and_model_functions.py` run again: they use the symbolic equations (`model.run["kane"]`) and now load the model with `compile_eom=True`, which is no longer the default of `load_model`. Before, they stopped with `KeyError: 'kane'`.
* Discretization setting `mode`: any value other than `backward` raises a `ValueError`. Before, every other value, also a misspelt one, silently took the velocity of the current node in the position rows, while accelerations and muscles stayed backward Euler.

### Changed

* `cot_term` / `metabolic_cost_term`: the metabolic rate of an interval is evaluated with the muscle state (activation, fibre length, excitation) at the end of the interval, the node its fibre velocity `(s[k+1] - s[k]) / h` belongs to in the muscle equations of the dynamics constraint (backward Euler). Up to 0.2.2 the same velocity was combined with the state at the start of the interval (forward difference, as in the BioMAC-Sim-Toolbox), so the cost used a muscle force that the dynamics never see, and the optimiser could lower the cost with node-to-node oscillations of the activations. In 3D walking at 1.3 m/s (one body, 3 initial guesses, 50 nodes per half cycle; `sensitivity` project, 2026-12-26) the mid-stance ripple fell by a factor of about 5 to 24 in the vertical ground reaction force and 12 to 44 in the activations. On the same motion the cost of transport reads 10-13 % higher than before. Objective values and solutions of 0.2.2 and earlier are not comparable with those of 0.2.3; the stored example solutions were not recomputed.

## [0.2.2]

### Fixed

* Tracking objectives: a relative `trc_file`, `grf_file` or `ik_file` in `tracking_data` (for example `data/tier1/markers.trc`) is looked up in the working directory, like the model, initial guess and output paths. In 0.2.1 it was looked up in the folder above the installed package (`site-packages/` for a pip install), so a YAML that worked in a source checkout failed with `FileNotFoundError` after `pip install biosym`. The lookup is `utils.segment_gait_cycles.resolve_data_path` (absolute, then `data_dir` if given, else the working directory, then the source checkout's root and `example_data/`); a missing file raises `FileNotFoundError` that lists the places searched. `read_tracking_objective_files` no longer claims to return None for a missing file (it never did).

### Changed

* `metabolics.bhargava_act_rate`: the slow-twitch activation term is the BioMAC-Sim-Toolbox's again, `sin(pi/2 min(a, 1)) + delta^2` (`delta = max(a - 1, 0)`, smoothed as before), instead of `4/pi * a + delta^2` (v0.2.1). `SLOW_TWITCH_SLOPE` is removed. Walking solves with the line term and a work smoothing of 1 W reached the 1.7 m/s speed bound; with the toolbox term and the speed bound at 1.5 m/s the free walking speed was 1.1-1.2 m/s (3 seeds each, `sensitivity` project, 2026-12-22). Only the shortening-lengthening heat now differs from the toolbox's `getEratec_bhargavaact`.
* `cot_term` / `metabolic_cost_term` option `epsilon_work` (and `bhargava_act_rate(..., epsilon_work=None)`): smoothing constant of the work term alone, in W. Default: `epsilon`, so nothing changes unless it is set.

## [0.2.1]

### Changed

* Model visualizations now rotate to match the specified slope, including the skeleton, markers, muscles, and ground reaction forces.

### Added

* A 3D walking tracking example uses the SIPP muscle model to track marker, ground reaction force, and inverse kinematics data.
* An uphill walking tutorial in Python and Jupyter demonstrates `slope_deg` and explains how `global` and `slope_aligned` frames are used for marker, ground reaction force, and inverse kinematics data.

## [0.2.0] -

### Changed

* The 3D viewer can plot every model coordinate through coordinate selectors or `ocp.view(joint_angles=[...])` and `biosym-view --joint-angles ...`. Hip, knee, and ankle remain the initial selection. Experimental channel mapping is shared with the angle-tracking objective. Plot preparation lives in `viewer3d.py` and handles translations, missing measurements, and mirrored coordinate signs.
* `cot_term` works with the rigid-tendon `MujocoMuscle`: `MujocoMuscle.get_lce(states)` gives the fibre length (MuJoCo's normalised length) and velocity (`v / L0`) from `q` and `qd`, the contractile force is the active force `fmax a FL FV`, `alpha0` is 0, and `gamma` (the force-length width of the Bhargava model, which MuJoCo's curve lacks) is matched to the half-maximum width of MuJoCo's FL, `((lmax - lmin) / 4)^2 / ln 2`, with a warning. `additional_parameters.actuators.muscle_model` (gait3d, degroote2016) replaces OpenSim muscles only; with a MuJoCo `<mujoco_muscle>` model it raises instead of rerouting.
* The total objective and its gradient (`ObjectiveFunction.objfun`, `gradfun`) are no longer one `jax.jit` of all terms. Every objective term keeps its own executable and only the weighted sum is jitted on top (`objfun._weighted_sum`). One jit inlines all terms into a single XLA module, and XLA's CPU compile time grows faster than linearly with module size: for the MyoFullBody walking problem the gradient compiled in 460 s as one module, against 0.1 s + 50 s + 46 s for its three terms alone. The term executables are the ones the iteration logger and the result summaries call, so they are no longer compiled a second time.
* `BodyKinematics(model, bodies=...)` and `BodyKinematics.restrict(bodies)` walk only the given bodies and their ancestors; the other bodies are output as identity and zero, so the output layout is unchanged. Contact models walk only the bodies that carry their geometries (also for models loaded from the model cache, `BaseContact.__setstate__`). JAX cannot prune the unused bodies itself (they are stacked before rows are picked), and on large models they dominated the compile time of everything differentiated through the contact kinematics (MyoFullBody's feet need 11 of 69 bodies).

* Docs: the sprint start example (`examples/advanced/03_sprint_start.py`) opens with a Blender video of the stored start (`docs/_static/videos/sprint_start_3d.*`, made by `docs/_scripts/make_example_videos.py sprint_start_3d`): the set position held for 10 frames, the start, and one stride of the 5.6 m/s running solution from the phase the start ends in. Its poster, a still of the set position, is the gallery thumbnail. The summaries of the running stride and of the start (`examples/_results/sprint_running_summary.pkl`, `sprint_start_summary.pkl`) were made from the stored solutions without a new solve, so steps 2 and 3 show their plots. The stored start ended at the iteration limit (IPOPT status -1).
* Ground reaction force vectors (`biosym.results.render`, the viser viewer): `viewer3d.foot_groups` joins only the foot bodies (`calcn`, `talus`, `toes`, `toe`, `foot`, `heel`) of each side into one vector. Every other contact body gets its own vector, so a hand with a contact sphere is no longer added to the foot of its side.
* Docs, external projects: "3D Gait with the State Prior" links the preprint (Gambietz et al. 2026, arXiv:2610.08506), and "Realistic Treadmill Controller" names Fleischmann et al. (2026). The spoiler images of the projects (`biosym-projects/*/assets/spoiler.png`, `docs/_static/projects/make_spoilers.py`) carry no text.
* Docs: the "Initial Guess for 3D Standing Simulations" example ends with a Blender render of the pose of `make_prior_guess` (seed 1), made by `docs/_scripts/make_example_videos.py initial_guess_3d` (`docs/_static/videos/initial_guess_3d.png`, also the thumbnail).
* Muscle paths are fitted when the model needs them: `fit_muscle_paths` (`BiosymModel`, `load_model`, `OsimParser`, collocation `settings`) defaults to `None`. A muscle gets its path fitted if its muscle model requires one (`requires_fitted_path`: Millard2012, Thelen2003, DeGroote2016) and the model holds none for it. Nothing is fitted for a muscle model that needs no path or for a muscle that already has one (given as `muscle_paths`, or cached from an earlier fit in `~/.biosym/muscle_paths`). `True` refits every muscle that needs a path, `False` never fits and skips the muscles that need a path. The decision is `actuator_parser.muscle_path_fit_needed`. `Gait3dMuscle` needs no fitted path because its path polynomial comes from its muscle data file; that file is made by its own fit of the `.osim` (`gait3d_muscle_data`, about 30 s the first time) and cached, so `muscle_model: gait3d` models do fit, once, on their own. The model cache has its own entry for the automatic fit (`musclefitauto`), so models cached with the old default are built once more. Loading a plain `.osim` with Thelen muscles (for example `tests/models/gait3d_pelvis213.osim`) takes several minutes the first time; viewers, `docs/_scripts` and `tests/test_mirror_pose.py` pass `fit_muscle_paths=False` since they need no muscles.
* `examples/running3d.yaml` and `standing3d.yaml` only list settings that differ from the library defaults. `Collocation` now defaults `settings.compile_eom` to `false` (RNEA dynamics, no symbolic Kane equations; `load_model` itself still defaults to `true`), which suits the 33-DOF SIPP model, so its yaml needs no extra keys. The 2D setups (`tests/collocation/*.yaml`, `examples/standing2d.yaml`, `walking2d.yaml`, the sliding-contact setups) set `compile_eom: true` explicitly and keep their symbolic equations. `discretization.args` is optional (`adaptive_h` defaults to false).
* Docs: the gallery examples "Gait 2D", "Running in 3D" and "A Custom Ground-Contact Model: Sliding Contact Point" show a video that plays in the page (webm and mp4, with a poster that is also the gallery thumbnail). `docs/_scripts/make_example_videos.py` makes them in `docs/_static/videos`.
* The 2D examples are kept as before and changed only for 0.2.0: `gait2d.py`, `interacting_with_models.py`, `batching.py`, `tracking_script.py` and `advanced/sliding_contact_gait2d.py` keep their text and code under their new names (`examples/basic/01-03`, `examples/advanced/01-02`); the 2D example is titled "Gait 2D". Changes are file locations (the sliding-contact support files are in `examples/models/sliding_contact/`), the video blocks, and a fix of the sliding-contact XML comment (`--` inside an XML comment is not well-formed and the file did not parse).
* `examples/walking2d.yaml` (Gait 2D): the periodicity constraint uses `symmetry: true`, so the half-cycle solution ends on the right/left-swapped mirror of its first node and both legs move alike. The walking video shows the full stride (the half cycle followed by its mirror image, made in `docs/_scripts/make_example_videos.py`).
* `BaseContact._pair_force` is no longer abstract: a contact model that keeps its forces as states need not provide a pairwise force law (calling the default raises `NotImplementedError`). The fused RNEA contact path is registered only for contact models with body kinematics (`_kin`).
* Examples are sorted into four folders, which are also the headings and the sidebar groups of the docs Examples page: `examples/basic/` (`01_model_loading_and_usage.py`, `02_predictive_simulation_2d.py`, `03_batching_and_model_functions.py`), `examples/simulations_3d/` (initial guess, standing, running), `examples/advanced/` (`01_sliding_contact_gait2d.py`, `02_tracking_simulation.py`, `03_sprint_start.py`) and `examples/projects/` (one short page per project of biosym-projects, with the project image as thumbnail and a link to GitHub). Each folder has a `README.rst` with its heading. The gallery uses `nested_sections` and skips `run.py` and `_results` folders.
* Docs: the running 3D example ends with a comparison to the measured running at 3.5 m/s of Fukuchi et al. (2017) over a full stride; the small data file is `example_data/fukuchi_running_3_5ms.npz` (made by `docs/_scripts/make_fukuchi_reference.py`). The `BIOSYM_EXAMPLE_FULL` solve is hidden from the rendered page and shown as a code block.
* `dash` and `dash-ag-grid` are core dependencies (the `dashboard` extra stays, empty, for compatibility).
* Docs: the "User guides" page is removed; the sections are Getting Started, Examples, API reference, Downloads, Changelog.
* Docs: the `large_models` project card uses a front-view frame of the walking comparison of RunMad-SIPP, MS-Human-700 and MyoFullBody (`docs/_static/projects/large_models.png`).
* Docs: the Examples page is one flat gallery (no Basic/Advanced split) headed by large cards for the external projects: `dorschky2019` and `3d_simulations` (folders of `biosym-projects`) and `realistic_treadmill_sim` (its own repository); the cards use a gait-plot teaser (dorschky2019), a frame of the 1.33 m/s walking video of the BiomechPriorVAE paper (3d_simulations, also played on the project page) and a text card (realistic_treadmill_sim). `examples/advanced/` is gone: the sliding-contact support files are in `examples/models/sliding_contact/`, and the outdated `examples/advanced/gait3d_state_prior/` is removed (the maintained pipeline is in `biosym-projects/3d_simulations`).
* API reference (`docs/modules`) rewritten to cover every public module (model, joints, actuators, contact, ocp, objectives incl. the suffix-free aliases, constraints, results, utils, forward); stale pages removed. `utils.standing_markers` imports `read_trc` from `utils.useful_functions` again; RST fixes in several docstrings.
* ``additional_parameters.transform_fit`` (model yaml, OpenSim models) now defaults to ``toolbox``: a ``SimmSpline`` transform axis (knee translations, patella) becomes the degree-4 least-squares ``polyfit`` through the spline knots that the BioMAC-Sim-Toolbox uses, instead of the anchored fit up to degree 7 (``transform_fit: anchored`` restores it). The two differ by 0.1-0.4 mm at the foot, which is a 1-3 % body-weight change of the contact forces.
* `metabolics.bhargava_act_rate`: the shortening-lengthening heat is the nominal Bhargava model's again, and the slow-twitch activation heat is `4/pi * a` instead of `sin(pi/2 a)`. The BioMAC-Sim-Toolbox's smooth variants (`getEratec_bhargava`, `bhargavaact`) attach the shortening coefficient `0.16 a F_iso F_max + 0.18 F_ce` to the lengthening velocity and `0.157 F_ce` to the shortening velocity (against their own comments and the nominal `getErate_bhargava`), which gives a large heat credit while the muscle lengthens and a shortening heat about three times too small. biosym uses `S = -(0.16 a F_iso F_max + 0.18 F_ce) v_s - 0.157 smoothmax(0, F_ce v_ce l_ceopt)`, i.e. the larger coefficient on shortening and the nominal model's small credit while lengthening, written as 0.157 times the power the muscle absorbs with the smoothing of the work term (`0.5 (x + sqrt(x^2 + epsilon^2))`) instead of `0.157 F_ce v_l` with a smoothed lengthening velocity, which left `epsilon l_ceopt / 2` of lengthening velocity at zero velocity (a credit of a few mW per muscle, up to six times the absorbed power in the 1.2 m/s solutions; now at most 0.189 times, against 0.157 for `|v| >> epsilon`). The sine `sin(pi/2 a)` is concave in `a`, which makes the activation heat of slow-twitch muscles reward switching activation on and off; the line has the same integral over `a` in [0, 1] (the slope stays `4/pi` beyond `a = 1`). The activation terms switch at `a = 1` through a smooth maximum (width 0.01) instead of the toolbox's `max(a - 1, 0)` and `min(a, 1)`, whose second derivative jumps from 0 to 2 there; the rate changes by less than 1e-4 of the activation heat away from `a = 1`. Restoring the nominal heat alone raises the metabolic rate of the 1.2 m/s solutions optimised with the toolbox's heat by about 14 %. The fast-twitch activation, maintenance and work terms are the toolbox's, and the MATLAB reference test (with the changed terms swapped) still matches. The module docstring of `biosym.model.actuators.metabolics` lists every difference from the nominal model. Solutions optimised with the toolbox form are not optima of this cost.
* `tests/test_metabolics.py` (regression of `bhargava_act_rate` against MATLAB `getEratec_bhargavaact`) is removed: the function now differs from the toolbox on purpose, and a test against a rewritten reference would only repeat the code. `tests/data/bhargavaact_reference*.npz` are no longer used.
* `gait3d_muscle_data`: the muscle paths are fitted as the BioMAC-Sim-Toolbox does (`Gait3d/computeMomentArms.m`) and no longer as the degree-7 multivariate fit: stepwise regression of a polynomial of the coordinates on the OpenSim moment arms, uniform 6-point grid per coordinate, total degree at most 4, at most 40 terms, stop at 5 % RMS moment-arm error or when a term gains less than 1 % (`OsimParser._fit_muscle_paths(path_fit="toolbox")`, `_stepwise_select`). The polynomials have a few terms (toolbox: 4-11 per muscle) instead of up to 330. `GENERATOR_VERSION` is 2, so cached muscle data is refitted. `shifted_terms` drops terms that cancel exactly.
* `cot_term`: the error for a muscle model without `gamma` no longer says "Thelen2003 only" (`Gait3dMuscle` is supported as well).
* `biosym.results`: the default `load_frac` (a contact counts as loaded above this fraction of body weight) is raised from 2 % to 5 % BW, which changes duty factors, footfall diagrams and touchdown/liftoff.
* The shipped SIPP runmad model (`docs/_models/sipp_runmad/sipp_runmad.osim`) is regenerated from the new `sipp_generic_runmad.osim` (body segment parameters rebuilt with the corrected left/right mirroring and axis frame). Same 20 bodies, 20 joints, 93 muscles, 10 arm torque actuators, 12 contact spheres and total mass (75.165 kg), but the foot mass is now carried by the calcaneus (0.669 kg each instead of 0.334 kg), the talus is a massless dummy (1e-5 kg), and the centres of mass and inertia tensors of pelvis, torso, legs and arms differ (mostly the lateral and anterior offsets). Results solved with the earlier model (stored example results, title video) are not reproduced by the new one and need to be re-solved.

### Added

* `cot_term` takes the fast-twitch fibre fractions from the muscle model when it has them (`muscle_constants["fast_twitch_fraction"]`; `MujocoMuscle` reads them from a `fasttwitch` attribute of its muscle file) instead of looking them up by the names of the gait3d muscles, which raised a `KeyError` for any other muscle names.
* `BiosymModel`: the symbolic ground velocity of every mass centre (`v2pt_theory` in `_create_sympy_model`) is only set with `compile_eom=True`, where Kane's method needs it. Setting it differentiates the whole chain above each body, which took more than 10 minutes for a deep tree (MS-Human-700: hands 12 hinges below the pelvis); the model now builds in seconds. Without `compile_eom`, sympy derives a velocity on demand if one is ever asked for. The lazy symbolic forward kinematics (`run["FK"]`, used by `com_height`, `hip_height`, `horizontal_spacing`, `periodicity.mirror_pose_error` and result summaries) is still slow for such trees; `BodyKinematics` gives the same poses in JAX.
* Viewer for models without an `.osim`: a model yaml may name a visuals file (`additional_parameters.visuals.file`, an `.npz` with meshes and muscle lines in the body frames, format in `viewer3d.load_model_visuals`). `Collocation.view`, `biosym-view` and `viewer3d.view_solution` draw its meshes and muscle lines (`viewer3d.model_geometry`); the model keeps only the path (`model.visuals_file`). Muscles are coloured by the activations of the solution (red at the value of the slider "Activation for red", default the solution's largest activation; effort-optimal gaits activate most muscles only a few percent, which a fixed 0-1 scale shows as grey), which `viewer3d._muscle_activation` now reads from the actuator model (muscle names and `idx["a"]`) for any muscle model instead of assuming an OpenSim file with the `[Lce, a, e]` layout (that layout stays the fallback).
* `MujocoMuscle` (`biosym.model.actuators.actuator_models.mujoco_muscle`): MuJoCo's muscle actuator (rigid tendon; `dyntype/gaintype/biastype = muscle`) with a polynomial muscle path. Force `F = fmax (a FL(L) FV(V) + FP(L))` with MuJoCo's piecewise quadratic curves (`mju_muscleGain`, `mju_muscleBias`; checked against MuJoCo 4.0 to 5e-13 N), normalised length `L = r0 + (l - lr0) / L0` with `L0 = (lr1 - lr0) / (r1 - r0)`, and the lengthening velocity from `qd` of the same node, so it adds no constraint. States per muscle: activation `a` and excitation `e` (MuJoCo's `ctrl`), tied by MuJoCo's activation dynamics (`mju_muscleDynamics`: `tact (0.5 + 1.5 a)` / `tdeact / (0.5 + 1.5 a)` with MuJoCo's quintic switch; checked against MuJoCo's `act_dot` to 1e-14), backward Euler between nodes plus the mirrored periodic wrap, with a sparse Jacobian of 4 entries per row (checked against `jacfwd` to 1e-14). A muscle with MuJoCo's hard switch (`tausmooth` 0) gets the width `DEFAULT_TAUSMOOTH` (0.05). `additional_parameters.actuators.activation_dynamics: false` makes the activation a free variable instead. The joint torques have an analytic Jacobian (`jax.custom_jvp`, `MujocoMuscle.fast_jacobian`): the path polynomials' value, gradient and Hessian are evaluated once per node in each muscle's crossed coordinates, and the tangent is linear in the tangents, so reverse mode transposes it. It equals autodiff to 1e-15; the per-node dynamics Jacobian of MS-Human-700 (700 muscles) drops from 2.6 s to 0.10 s per 49 nodes. MuJoCo's passive force reads its own parameters (`biasprm`); muscles where they differ from the active ones give `bias_range`, `bias_fmax`, `bias_lmax`, `bias_fpmax`. The path is the `Gait3dMuscle` polynomial with linear continuation outside the fitted range; `muscle_constants` has `fmax` and `lceopt` (= `L0`) for the volume weighting of `effort_term`. Actuator XML files declare it as `<mujoco_muscle name= fmax= lengthrange= ...><path length0= coords= lower= upper= exponents= coeffs=/></mujoco_muscle>` (`actuator_parser`). Note: MuJoCo's passive force is `1.5 fpmax` at `lmax`, not `fpmax` as its documentation says.
* `MujocoParser` reads body `quat` (into `body_orientation`; not for root bodies, whose frame is biosym's world, so the 2D models that rotate their pelvis for MuJoCo's z-up viewer are unchanged), `<inertial diaginertia= quat=>` besides `fullinertia`, and `<equality><joint joint1= joint2= polycoef=>`: the coupled joint moves as the polynomial of its driver (`driven_by`, the same path as OpenSim's coupled coordinates) and is no degree of freedom. A joint without `type` is a hinge and one without `axis` turns about z (MuJoCo's defaults); files without `<default>` or `<option>` load. A hinge with a `pos` away from the body origin is reported, since biosym rotates about the body origin.
* Objectives from outside biosym: an objective `name` in the collocation yaml may be a path to a `.py` file (relative to the working directory) or a dotted module name; its `Objective` class is used (`objfun.load_external_objective`). Model-specific objectives can live with the project that needs them.
* `state_prior_term`: a model whose coordinates are not the prior's subclasses the objective and overrides `_init_coordinates` and `coordinate_map(q)` (one node's coordinates to the 23 prior coordinates in the gait3d convention); the prior velocities are its directional derivative along `qd` (`jax.jvp`). The default is the columns by name, as before.
* `make_prior_guess(..., coordinate_map=None)` and `optimise_pose_on_prior(..., coordinate_map=None)`: with a coordinate map the pose is optimised over the model's own coordinates the map depends on (`mapped_columns`, pelvis excluded). For muscles without fibre-length states (`MujocoMuscle`) the equilibrium step is skipped and the activations are set to 0.02 (`seed_muscle_states`).
* `BiosymModel.fit_muscle_paths(muscles=None, force=False)` fits muscle paths after the model is defined (default: every muscle that needs a path and has none; `force=True` refits), rebuilds the model in place with them and caches the fits for the next load. `BiosymModel` and `OsimParser` take `muscle_paths={name: fit}` for paths the model already contains, and the built model keeps them in `model.muscle_paths`.
* Ground reaction force vectors: `biosym.results.render` (`render_motion(force_vectors=True, force_scale=0.4)`, CLI `--no-force-vectors`) and the viser viewer (`ocp.view()`, `biosym-view`, switch "Force vectors", `--no-force-vectors`) draw one green arrow per foot (thin shaft, cone head) from the centre of pressure along the contact force, 0.4 m per body weight, hidden below 0.02 body weights (flight phase). Forces come from the contact states of an implicit contact law (`viewer3d.contact_wrench`, `foot_forces`, `arrow_mesh`; half-cycle solutions are mirrored with `mirror_wrench`); models without such states show no arrows.
* Docs: the standing example ends with a Blender render of the stored solution with muscles, contact spheres and foot force vectors (`docs/_static/videos/standing_3d.png`, made by `docs/_scripts/make_example_videos.py standing_3d`, also its thumbnail), and shows the three lines to render it. It links the initial-guess example and hides the code that builds the start.

* Example `examples/simulations_3d/01_initial_guess_3d.py` ("Initial Guess for 3D Standing Simulations") explains the steps of `make_prior_guess` and shows them as a flowchart.
* Example `examples/advanced/03_sprint_start.py` (self-contained: the model files, the setup files and the two objectives are written or defined in the script): a sprint start of the 3D muscle model with a Hunt-Crossley contact sphere at each wrist. A static problem finds the equilibrium of an imagined set position (load on both wrists is checked), a running problem gives half a stride at 5.6 m/s, and a dynamic problem of 100 nodes with a free duration starts exactly in the set position and reaches any state of that stride as fast as possible (duration objective plus a smooth-minimum distance to the stride, small effort). Nothing in the biosym package changed for it.
* `biosym.results.render`: contact spheres are drawn as in the interactive viewer (translucent, blue above the ground, red while penetrating, colour per frame), `muscles=True` draws every muscle as a thin translucent tube coloured by activation with the viewer's colour map (one mesh updated per frame), and `render_motion(formats=("mp4", "webm"), poster=...)` writes an H.264 mp4, a VP9 webm and a poster PNG from the same frames (CLI: `--muscles`, `--webm`). The title video script writes `title.mp4`, `title.webm` and `title.png` with spheres and muscles.
* Docs landing page: the annotated `examples/running3d.yaml` (SIPP runmad, 3.5 m/s half-cycle running) with numbered circles and a legend that says what each block means, the minimal Python snippet, and a title video with webm and mp4 sources, poster and controls.
* `biosym.results.render` and `biosym-render` (optional extra `render`, `pip install biosym[render]`): Blender (`bpy`) rendering of a solution to an MP4 or a still on the dark background of the docs theme (`prepare_motion` once, `render_motion` per output). Scripts `docs/_scripts/make_title_video.py` and `make_thumbs.py` make the title video and the gallery thumbnails.
* `biosym.ocp.utils.prior_guess` (`make_prior_guess`, `optimise_pose_on_prior`, `solve_pelvis_height`, `equilibrate_muscles`): a consistent 3D standing initial guess from a seed (pose and foot forces on the learned state prior, pelvis height at one body weight, equilibrated muscles, contact states). `biosym.utils.paths.find_repo_root`.
* Three 3D gallery examples in `examples/simulations_3d/`: the prior-based initial guess, standing, and half-cycle running at 3.5 m/s that starts from the standing solution. They use `examples/standing3d.yaml` and `examples/running3d.yaml` and the shipped `sipp_runmad` model. Standing and running solve only with `BIOSYM_EXAMPLE_FULL=1`; otherwise they plot the stored results in `examples/_results/`. `biosym.results.summary.summarize_states` summarizes states that are not a solution, such as the initial guess.
* Docs: the Objectives and Constraints pages have one section per term (named as in a setup file) with the class documentation only, so the sidebar lists the terms and not every `Objective`/`objfun`. Class docstrings of `effort_term`, `jerk_term`, `torque_term` and of the `adaptive_h`, `discretization`, `dynamics`, `periodicity` and `speed` constraints describe what the term does (they were copies of the base-class text). The Objectives page names the papers behind marker tracking (Nitschke et al., 2023), the state prior and the heel-strike variance term (arXiv:2610.08506), and the Dorschky et al. (2019) project page links its paper. The `heelstrike_variance_term` docstring states that it allows one heel strike per simulation and so enforces a single gait cycle. Fixed reST errors in the docstrings of `effort_term`, `joint_limit_term`, `hip_height` and `no_slip`. `numpydoc_show_class_members = False`.
* Docs: the Downloads page offers `biosym_examples.zip` with all example scripts, the models and the measured data they load. `find_repo_root` also finds the unpacked package from the working directory, so the examples run next to a pip-installed biosym.
* `biosym.results.summary` (`summarize_solution`, `save_summary`, `load_summary`, `plot_summary`): one-call solution summary figure.
* Docs: new landing page (title video, annotated YAML, minimal Python snippet), the Examples page with the headings Basic examples, 3D simulations, Advanced examples and External projects, a complete API reference, and a Downloads page with all model bundles including the SIPP model with meshes (instantaneous contact, muscle data generated on the first build).
* Implicit contact with the instantaneous contact velocity (`contact_velocity` unset): the law rows `contact state - law` are no longer a separate constraint with a kinematics pass of its own. RNEA returns them next to the torques (`get_rnea_biosym(model, law=True)`, `ImplicitContact.law_rows`), built from the positions, velocities and rotations of its own first pass, and the dynamics constraint appends them to every node's residual (rows in body weights, not scaled by `h`). The contact velocity is RNEA's, the extra pass and its compile time go away, and the Jacobian rows come with the dynamics Jacobian. Used for periodic problems and single-node problems on the RNEA backend; the backward-difference variant and other problems keep the separate constraint. Values and derivatives agree with the separate pass to 1e-8 (`tests/test_implicit_contact_fused.py`).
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
* `effort_term` on models with several actuator groups (e.g. muscles plus arm torque actuators): `select: muscles | torques | all`, per-group columns and weights (torque actuators are penalised through their control, the actuator state, as in the BioMAC toolbox).
* `biosym.results.viewer3d`, `ocp.view()` and the `biosym-view` command: interactive 3D viewer (viser, a regular dependency). Loads the model's `.vtp` geometry (found next to the `.osim`, or via `BIOSYM_GEOMETRY_DIR`; stick-figure fallback), poses it with the model's forward kinematics and plays a solution in the browser with speed, frame, camera-preset and follow-pelvis controls; `biosym-view --still out.png --frame N` (and `viewer3d.save_still`) writes a multi-view image without a browser.
* `additional_parameters.joints` accepts both the global `jointK2`/`jointD`/`exclude` defaults and per-joint passive overrides (`damping`, `spring_stiffness`, ...). The speed constraint accepts `speed_coordinate` as an alias of `coordinate`.

### Changed

* Contact: ground contact is evaluated by the array-based pipeline (batched `_pair_force`, numeric `BodyKinematics`); the fused RNEA contact path (`kinematics_spec` / `forward_from_kinematics`) now reuses it through `_contributions_from_geometry`. The Hertz coefficient of `HuntCrossley` stays per pair (scales with sqrt(radius)). `BodyKinematics` now applies rotated joint frames (`body_orientation`) and driven joints (CustomJoint secondary axes), so it agrees with the model's forward kinematics on 3D OpenSim models.
* Actuators: a coordinate or torque actuator's state is its control `u`, bounded by the file's `min_control`/`max_control` (the arms of the SIPP runmad model: +-5), and its generalized force is `u * optimal_force` (10 for the arms, so up to 50 Nm), as in OpenSim and the BioMAC-Sim-Toolbox. The actuator parser no longer folds `optimal_force` into the bounds (MuJoCo `gear` is the gain of `ctrlrange` in the same way). `effort_term` penalises that control directly: its `gear` and `gear_normalized` arguments are removed. Stored solutions of the earlier formulation have torques in Nm in these states: `scripts/convert_arm_controls.py` of `3d_simulations` divides them by the gain.

### Fixed
- Removed two console messages that fired on every build: "ABA not registered" (expected for models with driven joints, which use the RNEA backend) and the collocation "Bounds are not correctly handled" notice.
- Actuator parser: no longer prints a "skipping force" message for the contact forces of an `.osim` (`SmoothSphereHalfSpaceForce`, `HuntCrossleyForce`); the contact parser builds them. Other unknown force types are still reported.
- Tests: the full test run aborted on Linux ("LLVM ERROR: Unable to allocate section memory", "Fatal Python error: Aborted"). JAX keeps every compiled function for the whole process, and their machine code reached the Linux limit of 65530 memory mappings per process. `tests/conftest.py` now clears JAX's caches after each test module. `test_nll_matches_reference` got an absolute tolerance (`atol=1e-5`), since a row near zero differs by 6e-7 between ARM and x86.

* `CoordinateActuator.forward` and `TorqueActuator.forward` indexed the generalized-force vector with the position of the joint in `model.dicts["joints"]` (every flat joint, with the locked, welded and driven ones) instead of the coordinate index. On the SIPP runmad model the right arm actuators therefore acted on the coordinates four places further on (`arm_flex_r_act` on `pro_sup_r`, `arm_add_r_act` on `arm_flex_l`, ...), the left arm actuators wrote outside the vector and acted on nothing, and five arm coordinates had no actuator. The force now lands on the coordinate the actuator names (`tests/test_coordinate_actuator_index.py`); a joint without coordinate is an error for a `CoordinateActuator` and carries no torque for a `TorqueActuator`.

* `biosym.ocp.utils.settings` used f-strings with nested quotes of the same kind, which are a syntax error before Python 3.12, so `biosym.ocp` could not be imported on Python 3.11 (the minimum version). The docs build (`READTHEDOCS=True`, `autodoc_mock_imports` extended by `opensim`, `scipy`, `viser`, `bpy`, `plotly`, mock objects supporting `|` in annotations) now documents every module.
* Models with zero gravity (`<gravity>0 0 0</gravity>`) gave NaN dynamics residuals: the residual normaliser (`bodymass * |g|`) in `dynamics` and `Model.reference_body_weight()` was zero. Both fall back to standard gravity as a scale when the model has none.

* Joint torques were applied to the wrong coordinates on models with driven or locked joints (``model.tau.combined_idx`` was built over every flat joint, including the coupled knee axes and the wrists, but used to index the vector of degrees of freedom). On the SIPP model this left ``ankle_angle_r``, ``subtalar_angle_r``, ``mtp_angle_l``, ``lumbar_extension`` and ``pro_sup_l`` without any muscle or passive torque, and silently dropped the last tau entries. The indices now count over the DOF joints only; the model cache filename carries a schema version so models cached before the fix are rebuilt.
* Documented the contact XML options ``application_point`` (``contact``/``center``) and ``contact_velocity`` (``instantaneous``/``backward_difference``) and the yaml option ``additional_parameters.actuators.state_bounds``.

* Integrated develop dynamics and solver updates with shared tracking data. GRF tracking now derives contact forces from optimization states while preserving selected channel order.
* Materialized derived state fields for marker position calculations and removed the marker objective's circular dependency on collocation utilities.
* Restored develop's pelvis bounds in the shared gait2d model while retaining experimental tracking markers.
* Preserved variance weighting and prefixed coordinate exclusions for angle tracking, and slope-aware contact visualization with body links.

### Fixed

* Tests: the stubs of `test_cot_term_inputs.py` and `test_prior_guess.py` follow the `rigid_tendon` entry of `cot_term` and the `coordinate_map` argument of `optimise_pose_on_prior`.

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
