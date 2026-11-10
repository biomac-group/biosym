# Roadmap

Plans for coming versions. Finished work goes into `CHANGELOG.md`, not here.

## 0.2.1

### Core features

* Marker tracking: JAX reimplementation
* IMU tracking: JAX reimplementation - standardize IMU models (`.xml` definitions) and data formats (tbd).
* IPOPT settings - should be revisited, also the way they are represented in the `.yaml` definitions.
* IPOPT warmstart settings.
* Pip installability. The `cyipopt` dependency is the problem here, because it needs a system IPOPT. `pixi` / `conda` may be solutions, but at least `conda` would not make it installable via `pip`. Imo `conda` is a thing of the past, and `uv` / `poetry` should be the main focus of installability. Maybe we can build wheels for the most common platforms? We would then ship compiled `ipopt` binaries, which should be fine licensing-wise. If someone would want to use commarcial HSL solvers (`ma57`, `ma77`, `ma86`, `ma97`), they would have to build IPOPT themselves. 
* User Guide. Where to start.

### Self-contact: explicit pairs with implicit forces

Goal: stop body segments from passing through each other (for example hand and thigh, or the two thighs), with the
same contact pipeline that the feet use.

What exists already (checked by reading the code, not tested for this use):

* A contact model is a list of pairs `(feature, other)`. A pair applies +F to the feature's body and -F to the other
  body, and there is a sphere-sphere penetration rule.
* `ImplicitContact` wraps any contact model and only needs its per-body forces and moments. Several force-law groups
  are merged by `MultiContact`, so the feet (ground) and the self-contact pairs can be two groups of one model.

What has to change:

1. **XML parser.** `_make_pairs` in `biosym/model/contact/contact_parser.py` pairs every feature with the surface
   geometries (or the default ground). It needs a way to pair two features, for example
   `<pair a="..." b="..."/>`, or a list of body pairs.
2. **Contact states.** Use the `wrench` mode for self-contact. The `cop` mode assumes a ground plane
   (`Ry + y_origin = 0`). Decide whether a per-group option is needed.
3. **Fused law rows.** `MultiContact` has no `_kin`, so a model with a self-contact group falls back to the separate
   law rows. Decide whether to give `MultiContact` the shared kinematics.
4. **Geometry (optional).** Spheres along the segments need nothing new. A capsule geometry needs one new type and its
   penetration rules (closest points between two segments).
5. **Hard version (optional).** A penalty force gives small but non-zero intersection. For a strict bound, add an
   inequality constraint on the signed distance, like the margin of `com_height`.

Open points:

* No test of implicit contact with sphere-sphere pairs exists yet.
* Check the state bounds (`+-1e3` body weights) and the initial contact states for self-contact.
* More contact bodies mean more contact states and constraints per node. Estimate the cost.

First experiment: build the pairs by hand in Python, wrap them in `ImplicitContact`, and test the force and
implicit side before touching the parser.

## 0.2.2 

### Core features
* More motion priors? 
   - For example, 2D state priors, quadruped state priors (data situation?).
   - We might want to have automatic generation of motion priors from data, keep an eye on M-Colley's BiomechPriorVAE adaptions: https://github.com/gambimar/BiomechPriorVAE/pull/5. Training code might live in a separate repo, and trained models contained in biosym. 
   - We need checks, e.g. "does the prior match the model?", and a way to handle prior selection. 