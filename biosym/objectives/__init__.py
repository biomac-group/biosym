__all__ = ["acceleration_term",
           "effort_term", 
           "jerk_term", 
           "torque_term", 
           "track_angles", 
           "track_grf", 
           "track_markers", 
           "manipulability_term", 
           "joint_limit_term",
           "positive_work_term",
           "state_prior_term",
           "cot_term",
           "metabolic_cost_term",
           "heelstrike_variance_term",
           "biomechpriorvae",
           "biomechprior",]

# Alternative objective names, resolved like the module names above (e.g. `- name: effort` in a yaml):
# every `<name>_term` module is also available as `<name>`, and the learned BiomechPriorVAE state prior as
# `biomechpriorvae` and `biomechprior`.
import importlib as _importlib  # noqa: E402

for _module in [m for m in __all__ if m.endswith("_term")]:
    globals()[_module[: -len("_term")]] = _importlib.import_module(f"{__name__}.{_module}")
    __all__.append(_module[: -len("_term")])
for _alias in ("biomechpriorvae", "biomechprior"):
    globals()[_alias] = globals()["state_prior"]
del _importlib, _module, _alias
