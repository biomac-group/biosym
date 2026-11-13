"""
Objective function handling for optimal control problems in the biosym framework.

This module provides the ObjectiveFunction class for managing multiple objective
terms in optimization problems, including their evaluation and gradient computation.
"""

import hashlib
import importlib
import importlib.util
import os
import sys
from functools import partial

import jax
import jax.numpy as jnp

from biosym.objectives import *
from biosym.utils import states
from biosym.utils.tracking_data import TrackingData


def load_external_objective(name):
    """
    Load an objective module that is not part of ``biosym.objectives``.

    Parameters
    ----------
    name : str
        A path to a ``.py`` file (relative to the working directory, ``~`` expanded), or a dotted module name
        (``package.module``). The module must define an ``Objective`` class with the interface of
        ``biosym.objectives.base_objective.BaseObjective``.

    Returns
    -------
        The loaded module, or None when ``name`` is neither an existing ``.py`` file nor an importable dotted module.
    """
    if name.endswith(".py"):
        path = os.path.abspath(os.path.expanduser(name))
        if not os.path.isfile(path):
            raise ValueError(f"Objective file '{name}' not found (looked for {path}).")
        # one module per file, so two files with the same name do not replace each other
        key = f"biosym_external_objective_{os.path.splitext(os.path.basename(path))[0]}_" \
              f"{hashlib.sha1(path.encode()).hexdigest()[:8]}"
        if key not in sys.modules:
            spec = importlib.util.spec_from_file_location(key, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[key] = module
            spec.loader.exec_module(module)
        return sys.modules[key]
    if "." in name:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            return None
    return None


class ObjectiveFunction:
    """
    Manager for objective functions in optimal control problems.

    This class handles multiple objective terms, their weights, and provides
    efficient evaluation methods for optimization algorithms. It supports
    adding various types of objectives and compiles them into JIT-optimized
    functions for performance during optimization.

    Attributes
    ----------
    model : BiosymModel
        The biomechanical model being optimized.
    settings : dict
        Configuration settings for objective function setup.
    objective_functions : list
        List of objective function callables.
    objective_gradients : list
        List of gradient function callables.
    required_variables : dict
        Dictionary tracking required state variables for all objectives.
    weights : list
        Weighting factors for each objective term.
    objfun : callable
        JIT-compiled function for objective evaluation.
    gradfun : callable
        JIT-compiled function for gradient evaluation.
    """

    def __init__(self, model, settings):
        """
        Initialize the objective function manager.

        Parameters
        ----------
        model : BiosymModel
            The biomechanical model object representing the system to be optimized.
        settings : dict
            Configuration dictionary containing objective function settings.
            Expected to contain 'objectives' list and optional 'weights' list.

        Notes
        -----
        - Automatically processes objectives from settings during initialization
        - Creates JIT-compiled functions for efficient evaluation during optimization
        - Tracks required variables across all objective terms
        """
        self.model = model
        self.settings = settings
        self.objective_functions = []
        self.objective_gradients = []
        self._objectives = []
        self.required_variables = {"states": [], "constants": [], "calculated": []}
        self.weights = settings.get("weights", [])
        self.tracking_data = self._load_tracking_data()
        for objective in settings.get("objectives", []):
            self.add_objective(
                objective.get("name"),
                objective.get("weight"),
                objective.get("args", None),
            )
        # Expose objective manager on the model for downstream utilities (e.g., visualization)
        # so they can auto-discover objectives without explicit kwargs.
        try:
            setattr(self.model, "_biosym_objective", self)
        except Exception:
            pass

    def _load_tracking_data(self):
        """Load and preprocess the optional shared tracking-data configuration."""
        config = self.settings.get("tracking_data")
        if not config:
            return None

        return TrackingData.from_config(**dict(config)).preprocess(self.settings["nnodes"])

    def _compile_callables(self):
        """
        Build the total objective and its gradient from the objective terms' own jitted functions.

        Every term stays a separate XLA executable and only the weighted sum is jitted on top of them. Jitting the
        whole sum instead inlines all terms into one module, and XLA's CPU compile time grows faster than linearly
        with the module size: for the MyoFullBody walking problem the gradient of state prior + heel-strike variance
        compiled in 460 s as one module, against 50 s + 46 s for the two terms alone. The term executables are the
        same ones the iteration logger and the result summaries call (`objective_functions`), so they are compiled
        once.
        """
        self.objective_functions = [_jitted(f) for f in self.objective_functions]
        self.objective_gradients = [_jitted(g) for g in self.objective_gradients]
        self.objfun = partial(evaluate_objectives, self.objective_functions, self.weights)
        self.objfun.__name__ = "evaluate_objectives"
        self.gradfun = partial(evaluate_gradients, self.objective_gradients, self.weights)
        self.gradfun.__name__ = "evaluate_gradients"

    def add_objective(self, name, weight, kwargs=None):
        """
        Add an objective function to the optimization problem.

        Parameters
        ----------
        name : str or class
            Name of the objective function class (string) or objective class instance.
            If string, the class will be looked up in the global namespace (the modules of
            ``biosym.objectives``); otherwise a path to a ``.py`` file or a dotted module name whose ``Objective``
            class is used (see `load_external_objective`), for model-specific objectives kept outside biosym.
        weight : float or int
            Weighting factor for this objective in the total cost function.
            Higher weights emphasize this objective more in optimization.
        kwargs : dict, optional
            Additional keyword arguments to pass to the objective constructor.

        Raises
        ------
        ValueError
            If the objective class name is not found in the global namespace.

        Notes
        -----
        - Objectives are instantiated with model and settings
        - Objective functions and gradients are stored for later compilation
        - Required variables are tracked and accumulated across objectives
        """
        weight = float(weight)
        objective_kwargs = dict(kwargs or {})
        if self.tracking_data is not None and name in (
            "track_markers",
            "track_grf",
            "track_angles",
        ):
            objective_kwargs["tracking_data"] = self.tracking_data
        if isinstance(name, str):
            objective_class = globals().get(name) or load_external_objective(name)
            if objective_class:
                objective = objective_class.Objective(
                    self.model, self.settings, **objective_kwargs
                )
            else:
                raise ValueError(f"Objective class '{name}' not found.")
        elif hasattr(name, "__init__"):
            objective = name(self.model, self.settings, **objective_kwargs)
        else:
            raise ValueError("Invalid objective object provided.")

        info = objective._get_info()
        print(f"Adding objective: {info.get('name')} with weight {weight}")

        self.objective_functions.append(objective.get_objfun())
        self.objective_gradients.append(objective.get_gradient())
        self._objectives.append(objective)
        self.weights.append(weight)

        # Update required variables
        if info["required_variables"]:
            for var_type, vars in info["required_variables"].items():
                if var_type not in self.required_variables:
                    self.required_variables[var_type] = []
                self.required_variables[var_type].extend(vars)
        self._compile_callables()


def _jitted(fun):
    """
    Return ``fun`` itself when it is already a ``jax.jit`` function, else ``jax.jit(fun)``.

    Parameters
    ----------
    fun : callable
        An objective term's function or gradient, ``fun(states, globals_)``.

    Returns
    -------
        A jitted callable, so that every objective term runs as its own XLA executable.
    """
    return fun if hasattr(fun, "lower") else jax.jit(fun)


# Weighted sum over the objective terms of a list of pytrees (scalars, States, Globals or None); a small module of its
# own, retraced only when the number of terms or the pytree structure changes.
_weighted_sum = jax.jit(states.sum)


def evaluate_objectives(objective_functions, weights, states_list, globals_dict=None):
    """
    Evaluate all objective functions and compute weighted total cost.

    Every term is evaluated by its own jitted function and the weighted sum is a small jitted function of its own;
    this function is not jitted as a whole (see `ObjectiveFunction._compile_callables`).

    Parameters
    ----------
    objective_functions : list
        List of objective function callables to evaluate.
    weights : list
        Weighting factors for each objective function.
    states_list : dict
        Dictionary containing current state variables (positions, velocities, etc.).
    globals_dict : dict, optional
        Dictionary containing global variables or parameters.

    Returns
    -------
    float
        Weighted sum of all objective function values - the total cost to minimize.

    """
    if not objective_functions:
        return 0.0
    values = [fun(states_list, globals_dict) for fun in objective_functions]
    return _weighted_sum(values, jnp.asarray(weights, dtype=float))


def evaluate_gradients(objective_gradients, weights, states_list, globals_dict=None):
    """
    Evaluate gradients of all objective functions for gradient-based optimization.

    This function computes the gradients of all objective terms with respect to
    state and global variables, combining them with appropriate weighting to form
    the total cost gradient needed for optimization algorithms.

    Parameters
    ----------
    objective_gradients : list
        List of gradient function callables for each objective.
    weights : list
        Weighting factors for each objective function.
    states_list : dict
        Dictionary containing current state variables.
    globals_dict : dict, optional
        Dictionary containing global variables or parameters.

    Returns
    -------
    tuple
        Tuple containing:
        - gradients: Weighted sum of state variable gradients
        - globals_gradients: Weighted sum of global variable gradients (or None)

    Notes
    -----
    Every term's gradient is its own jitted function and the weighted sum is a small jitted function of its own;
    this function is not jitted as a whole (see `ObjectiveFunction._compile_callables`).
    """
    results = [grad_fun(states_list, globals_dict) for grad_fun in objective_gradients]
    w = jnp.asarray(weights, dtype=float)
    return _weighted_sum([g for g, _ in results], w), _weighted_sum([gg for _, gg in results], w)
