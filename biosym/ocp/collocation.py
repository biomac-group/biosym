"""
Collocation methods for optimal control problems in biosym.

This module provides collocation-based optimal control problem (OCP) solvers
using direct transcription methods. It includes interfaces to IPOPT and other
nonlinear optimization solvers for biomechanical motion optimization.
"""

import os
import time

_cachedir = os.path.expanduser("~/.biosym/jax_cache")
_model_cache = os.path.expanduser("~/.biosym/")
os.environ["JAX_COMPILATION_CACHE_DIR"] = (
    _cachedir  # This needs to happen before importing jax
)
os.makedirs((_cachedir), exist_ok=True)

from biosym.model.model import *

# jax.config.update("jax_enable_x64", True)

import cyipopt
import jax
# Belt-and-suspenders: biosym.model.model (imported above) already imports jax,
# so the JAX_COMPILATION_CACHE_DIR env var above may be set too late to affect
# jax's own env-derived flag defaults, depending on import order elsewhere in
# the process. Setting it explicitly via the config API works regardless of
# when jax was first imported.
jax.config.update("jax_compilation_cache_dir", _cachedir)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 1)
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import yaml
from collections import namedtuple

from biosym.constraints import *
from biosym.ocp import confun, objfun
from biosym.ocp import utils
from biosym.ocp.utils import process_collocation_settings, CyIpoptProblem
from biosym.ocp.logging import IterationLogger
from biosym.utils import states
from biosym.utils.useful_functions import rotation_matrix_xyz
from biosym.results import stickfigure


class Collocation:
    """A class to handle collocation methods for optimal control problems.

    This class provides direct transcription methods for solving optimal control
    problems using collocation techniques. It interfaces with nonlinear solvers
    like IPOPT for biomechanical motion optimization.

    Attributes
    ----------
    model : BiosymModel
        The biomechanical model to optimize
    settings : dict
        Processed collocation settings and parameters
    """

    # The running dashboard server, shared by every solve in this process.
    _dashboard = None

    def __init__(self, *args, **kwargs):
        """Initialize the Collocation class.

        Parameters
        ----------
        *args : tuple
            Positional arguments, can be a YAML file path
        **kwargs : dict
            Keyword arguments, can include 'model' and 'settings'

        Raises
        ------
        ValueError
            If invalid file format provided (expected YAML)
        """
        if ("model" in kwargs) and ("settings" in kwargs):
            self.model = kwargs["model"]
            self.settings = process_collocation_settings(self.model, kwargs["settings"])
        elif type(args[0]) == str:
            if args[0].endswith(".yaml"):
                self._process_yaml(args[0], **kwargs)
            else:
                raise ValueError("Invalid file format. Expected a YAML file.")
        else:
            self.model = args[0]
            if type(args[1]) == str:
                if args[1].endswith(".yaml"):
                    self._process_yaml(args[1], **kwargs, skip_model_loading=True)
                else:
                    raise ValueError("Invalid file format. Expected a YAML file.")
            else:
                self.settings = process_collocation_settings(self.model, args[1])

        # Whether the dynamics residual lets RNEA compute ground contact from its
        # own forward kinematics (default) or evaluates the contact model
        # separately and passes the forces in via states. The fused path is
        # 15-43x cheaper to compile and 120-150x cheaper to differentiate on 3D
        # models; `fused_contact: false` exists to A/B the two, which is how a
        # body-ordering bug was caught. Carried on the model because that is
        # where _conf_core can see it, alongside compile_eom.
        self.model.fused_contact = bool(
            self.settings.get("settings", {}).get("fused_contact", True))
        self._configure_slope_aligned_frame()

        # Initialize objectives and constraints
        self.constraints = confun.Constraints(self.model, self.settings)
        self.objective = objfun.ObjectiveFunction(self.model, self.settings)
        self.make_initial_guess(self.settings.get("initial_guess", None))
        self.setup()
        
        # Auto-enable iteration logging if specified in settings after defining self.objective
        if self.settings.get("settings", {}).get("enable_logging", False):
            log_interval = self.settings.get("settings", {}).get("iteration_log_interval", 100)
            launch_dashboard = self.settings.get("settings", {}).get("launch_dashboard", True)
            dashboard_port = self.settings.get("settings", {}).get("dashboard_port", 8050)
            open_browser = self.settings.get("settings", {}).get("open_dashboard", True)
            self.enable_logging(
                log_interval=log_interval,
                launch_dashboard=launch_dashboard,
                dashboard_port=dashboard_port,
                open_browser=open_browser,
            )
        
        self._solved = False
        self.solution = None
        self.results = None

    def _configure_slope_aligned_frame(self):
        """Rotate model gravity into the tracking data's slope-aligned frame."""
        tracking_config = self.settings.get("tracking_data")
        if not tracking_config:
            return

        slope_deg = tracking_config.get("slope_deg")
        if slope_deg is None:
            slope_deg = tracking_config.get("slope")
        slope_deg = 0.0 if slope_deg is None else float(slope_deg)

        # Keep the source gravity so reusing a model cannot apply the rotation twice.
        if not hasattr(self.model, "_biosym_global_gravity"):
            self.model._biosym_global_gravity = np.asarray(
                self.model.gravity, dtype=float
            ).copy()

        rotation = rotation_matrix_xyz(
            [0.0, 0.0, -slope_deg], force_2d=True, degrees=True
        )
        gravity = rotation @ self.model._biosym_global_gravity
        self.model.gravity = gravity
        self.model.default_constants = self.model.default_constants.replace(g=gravity)
        self.model.slope_deg = slope_deg

    def _process_yaml(self, yaml_data, **kwargs):
        """Process a YAML file to extract model and settings.

        Parameters
        ----------
        yaml_data : str
            Path to the YAML file containing collocation configuration
        **kwargs : dict
            Additional keyword arguments, including 'force_rebuild'

        Notes
        -----
        ``settings.compile_eom`` defaults to False (RNEA dynamics, no symbolic Kane equations); set it to true for the
        symbolic equations. ``settings.fit_muscle_paths`` is passed on unset (the path of a muscle that needs one and
        has none is fitted on the first build and cached); ``true`` refits them, ``false`` skips the muscles that need a
        fitted path (``BiosymModel.fit_muscle_paths`` fits them later).
        """
        with open(yaml_data) as file:
            self.settings = yaml.safe_load(file)["collocation"]
            if not kwargs.get("skip_model_loading", False):
                model_file = self.settings.get("settings").get("model")
                self.model = load_model(
                    model_file,
                    force_rebuild=kwargs.get("force_rebuild", False),
                    compile_eom=self.settings.get("settings").get("compile_eom", False),
                    fit_muscle_paths=self.settings.get("settings").get("fit_muscle_paths"),
                )
        self.settings = process_collocation_settings(self.model, self.settings)

    def make_initial_guess(self, initial_guess):
        """Set up the initial guess for the collocation problem.

        This method delegates to the initial_guess utility module.

        Parameters
        ----------
        initial_guess : str, dict, list, or None
            Initial guess for the optimization problem
        """
        self.initial_guess_states, self.initial_guess_globals = utils.initial_guess.make_initial_guess(
            self.model, self.settings, initial_guess
        )

    def setup(self):
        """
        Set up the nonlinear programming problem for IPOPT optimization.

        This method configures the optimization problem by setting up bounds,
        initial conditions, and solver options. It creates the CyIpopt problem
        interface and configures IPOPT-specific parameters for the collocation
        optimization.

        Notes
        -----
        - Creates the optimization variable vector from initial guess
        - Sets up lower and upper bounds for variables and constraints
        - Configures IPOPT solver options (tolerance, iteration limits, etc.)
        - Prepares the problem for optimization with zero constraint bounds
        - Uses limited-memory Hessian approximation for efficiency
        """
        _setup_start = time.perf_counter()
        # Create a cyipopt.problem
        ig_globals = self.initial_guess_globals if self.settings["nnodes"] > 1 else None
        self.x0 = utils.states_dict_to_x(self.initial_guess_states, ig_globals)
        n = len(self.x0)
        m = int(self.constraints.ncon)

        lb = utils.states_dict_to_x(
            self.settings["bounds"]["min"],
            self.settings["bounds"]["global_min"]
            if self.settings["nnodes"] > 1
            else None,
        )

        ub = utils.states_dict_to_x(
            self.settings["bounds"]["max"],
            self.settings["bounds"]["global_max"]
            if self.settings["nnodes"] > 1
            else None,
        )
        self.problem = CyIpoptProblem(
            self.model,
            self.objective,
            self.constraints,
            self.initial_guess_states,
            ub,
            lb,
            globals_=ig_globals,
        )
        # Per-constraint bounds, assembled in Constraints from each
        # constraint's get_bounds(). Defaults to zeros, i.e. the equality
        # form used before bounds were per-constraint.
        cl = np.asarray(getattr(self.constraints, "cl", np.zeros(m)), dtype=float)
        cu = np.asarray(getattr(self.constraints, "cu", np.zeros(m)), dtype=float)
        if cl.shape != (m,) or cu.shape != (m,):
            raise ValueError(
                f"Constraint bounds have shape {cl.shape}/{cu.shape}, expected ({m},). "
                "Check that each constraint's get_bounds() returns "
                "get_n_constraints() entries."
            )

        self.nlp = cyipopt.Problem(
            n=n,
            m=m,
            problem_obj=self.problem,
            lb=lb,
            ub=ub,
            cl=cl,
            cu=cu,
        )

        self.nlp.add_option("mu_strategy", "adaptive")
        self.nlp.add_option("tol", float(self.settings["settings"].get("tol", 1e-5)))

        for option in ["acceptable_tol",
                       "acceptable_constr_viol_tol",
                       "acceptable_dual_inf_tol",
                       "acceptable_compl_inf_tol",
                       "acceptable_obj_change_tol"]:
            if option in self.settings["settings"]:
                self.nlp.add_option(
                    option,
                    float(self.settings["settings"][option]),
                )
        # Integer option, so it cannot go through the float loop above.
        # IPOPT requires the acceptable criteria to hold for this many
        # CONSECUTIVE iterations; the default of 15 is easily reset by a
        # single dual-infeasibility spike, which on contact problems can leave
        # the solver parked at a point that already satisfies every acceptable
        # tolerance.
        if "acceptable_iter" in self.settings["settings"]:
            self.nlp.add_option(
                "acceptable_iter",
                int(self.settings["settings"]["acceptable_iter"]),
            )

        self.nlp.add_option(
            "constr_viol_tol",
            float(self.settings["settings"].get("constr_viol_tol", 1)),
        )
        self.nlp.add_option(
            "dual_inf_tol",
            float(self.settings["settings"].get("dual_inf_tol", 1)),
        )
        self.linear_solver = utils.configure_linear_solver(
            self.nlp, self.settings["settings"]
        )
        self.nlp.add_option("print_level", 5)
        self.nlp.add_option("max_iter", self.settings["settings"].get("max_iter", 1000))
        self.nlp.add_option("hessian_approximation", "limited-memory")
        self.nlp.add_option("print_timing_statistics", "yes")
        if "obj_scaling_factor" in self.settings["settings"]:
            self.nlp.add_option(
                "obj_scaling_factor",
                float(self.settings["settings"]["obj_scaling_factor"]),
            )
        # Any remaining IPOPT option, passed through verbatim. Lets a setup
        # file reach options this method does not name individually without a
        # code change each time. Placed last so it can override the defaults
        # set above. Types matter to IPOPT -- integer, numeric and string
        # options are distinct -- so the value's Python type is preserved
        # rather than coerced to float as the loops above do.
        for key, value in (self.settings["settings"].get("ipopt_options") or {}).items():
            self.nlp.add_option(key, value)
        
        # Initialize iteration logger (will be None unless enabled)
        self.iteration_logger = None
        self.wall_time_setup = time.perf_counter() - _setup_start
    
    def enable_logging(self, log_interval: int = 100, launch_dashboard: bool = True, dashboard_port: int = 8050,
                       open_browser: bool = True):
        """
        Enable logging of objective function values during optimization.
        
        This sets up an IterationLogger that will capture individual objective
        values every `log_interval` iterations. Optionally launches a real-time
        Dash visualization dashboard.
        
        Parameters
        ----------
        log_interval : int, optional
            How frequently to log (e.g., 100 = every 100th iteration), by default 100
        launch_dashboard : bool, optional
            Whether to automatically launch the Dash visualization app, by default True
        dashboard_port : int, optional
            Port for the Dash server, by default 8050
        open_browser : bool, optional
            Open the dashboard in the default web browser, by default True.
            The dashboard is a local web page, not a window: without this,
            open http://localhost:<port> yourself. It stops when the Python
            process ends.
            
        Examples
        --------
        >>> problem.enable_logging(log_interval=100)
        >>> x, info = problem.solve()
        >>> df = problem.iteration_logger.get_dataframe()
        >>> print(df[['iteration', 'total_objective', 'track_markers']])
        """
        from biosym.ocp.logging.iteration_logger import IterationLogger
        
        # Create the iteration logger
        self.iteration_logger = IterationLogger(
            objective_manager=self.objective,
            problem=self.problem,
            initial_guess_states=self.initial_guess_states,
            iteration_interval=log_interval
        )
        
        # Set it as the callback for the CyIpoptProblem
        self.problem._iteration_callback = self.iteration_logger
        
        # Launch dashboard if requested
        if launch_dashboard:
            import socket
            import threading
            import time
            from biosym.ocp.logging import dash_logger

            # One dashboard server per Python process. A later solve (e.g.
            # walking after standing) points the running server at its own
            # logger instead of starting a second server next to the first.
            running = Collocation._dashboard
            if running is not None and running["thread"].is_alive():
                dash_logger.set_logger(self.iteration_logger)
                print(f"\n Dashboard at http://127.0.0.1:{running['port']} now shows this run "
                      "(the open browser tab updates by itself).")
                return

            def is_port_in_use(port: int) -> bool:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    return s.connect_ex(('127.0.0.1', port)) == 0

            # A port still held by another process (e.g. an earlier run that
            # did not exit): use the next free one rather than killing it.
            if is_port_in_use(dashboard_port):
                requested = dashboard_port
                for candidate in range(requested + 1, requested + 51):
                    if not is_port_in_use(candidate):
                        dashboard_port = candidate
                        break
                else:
                    raise RuntimeError(f"Dashboard ports {requested}-{requested + 50} are all in use; "
                                       "set settings.dashboard_port or launch_dashboard: false.")
                print(f"\n Dashboard port {requested} is in use; using {dashboard_port} instead.")

            self._dash_app = dash_logger.create_dashboard_app(self.iteration_logger, port=dashboard_port)

            # Run it in a separate thread so it doesn't block optimization
            def run_dash():
                self._dash_app.run(debug=False, port=dashboard_port, use_reloader=False)

            self._dash_thread = threading.Thread(target=run_dash, daemon=True)
            self._dash_thread.start()
            Collocation._dashboard = {"thread": self._dash_thread, "port": dashboard_port}

            # Wait until the server answers (up to 15 s) before opening the
            # browser, so the first page load does not fail.
            for _ in range(150):
                if is_port_in_use(dashboard_port):
                    break
                time.sleep(0.1)
            url = f"http://127.0.0.1:{dashboard_port}"
            print(f"\n Real-time dashboard at {url} (stops when this Python process ends)")
            if open_browser:
                import webbrowser
                try:
                    webbrowser.open(url)
                except Exception as exc:  # no browser available (e.g. a remote shell)
                    print(f"   Could not open a browser ({exc}); open the URL above manually.")

    def _evaluate_objective_values(self, states_, globals_):
        """Evaluate each objective term individually at the given solution.

        Parameters
        ----------
        states_ : StatesDict
            Solution states to evaluate the objectives at.
        globals_ : dict or None
            Solution global variables to evaluate the objectives at.

        Returns
        -------
        dict
            Mapping from objective name to its weighted scalar value.
        """
        values = {}
        for obj_instance, obj_func, weight in zip(
            self.objective._objectives,
            self.objective.objective_functions,
            self.objective.weights,
        ):
            name = obj_instance._get_info().get("name")
            values[name] = float(weight * obj_func(states_, globals_))
        return values

    def _evaluate_constraint_values(self, states_, globals_):
        """Evaluate each constraint term individually at the given solution.

        Parameters
        ----------
        states_ : StatesDict
            Solution states to evaluate the constraints at.
        globals_ : dict or None
            Solution global variables to evaluate the constraints at.

        Returns
        -------
        dict
            Mapping from constraint name to its weighted constraint value array.
        """
        values = {}
        c_vec = self.constraints.confun(states_, globals_)
        for i, constraint in enumerate(self.constraints._constraints):
            start_idx = self.constraints.c_start[i]
            end_idx = self.constraints.c_start[i + 1]
            name = constraint._get_info().get("name")
            values[name] = np.asarray(c_vec[start_idx:end_idx])
        return values

    def solve(self, visualize=False, **kwargs):
        """
        Solve the optimal control problem using IPOPT.

        This method executes the nonlinear optimization using the IPOPT solver
        to find the optimal trajectory that minimizes the objective function
        while satisfying all constraints.

        Parameters
        ----------
        visualize : bool, optional
            Whether to create a stick figure visualization of the solution.
            Default is False.
        **kwargs : dict
            Additional keyword arguments passed to the visualization function.

        Returns
        -------
        Solution
            namedtuple (states, globals, info, objective_values,
            constraint_values); also stored as self.solution. When
            settings.output.results is set, the dict returned by save_results
            (metrics, files, warnings) is stored as self.results.

        Notes
        -----
        - Prevents re-solving unless explicitly confirmed by user
        - Automatically saves results if output file is specified in settings
        - If settings.output.results is given, also writes the report and the
          other requested result files (see biosym.results.save_results)
        - Solution is converted back to structured state format for analysis
        - Can generate stick figure animations of the optimized motion
        """
        if self._solved:
            if input(
                "Collocation problem has already been solved. Press y to repeat, x to leave"
            ) not in ["y", "Y"]:
                return self.solution
        _solve_start = time.perf_counter()
        x, info = self.nlp.solve(self.x0)
        info["wall_time_solve"] = time.perf_counter() - _solve_start
        info["wall_time_setup"] = self.wall_time_setup
        info["wall_time_total"] = info["wall_time_solve"] + self.wall_time_setup

        self.x = utils.x_to_states_dict(
            x,
            self.initial_guess_states,
            self.initial_guess_globals if self.settings["nnodes"] > 1 else None,
        )
        if visualize:
            stickfigure.plot_stick_figure(self.model, self.x, **kwargs)
        if "output" in self.settings["settings"]:
            output = (self.x, info, self.settings)
            out_file = os.path.expanduser(self.settings["settings"]["output"]["file"])
            print(f"Saving results to {out_file}")
            os.makedirs(os.path.dirname(out_file), exist_ok=True)
            with open(out_file, "wb") as f:
                cloudpickle.dump(output, f)
        # Todo: Cleanup the result a bit nicer
        states_, globals_ = self.x
        objective_values = self._evaluate_objective_values(states_, globals_)
        constraint_values = self._evaluate_constraint_values(states_, globals_)
        Solution = namedtuple(
            "Solution", ["states", "globals", "info", "objective_values", "constraint_values"]
        )
        self.solution = Solution(states_, globals_, info, objective_values, constraint_values)
        self._solved = True

        results_cfg = self.settings["settings"].get("output", {}).get("results")
        if results_cfg:
            # settings.output.results: true, or a dict of save_results options
            try:
                self.results = self.save_results(
                    **(results_cfg if isinstance(results_cfg, dict) else {}))
            except Exception as exc:  # a reporting failure must not lose the solve
                print(f"Result reporting failed ({type(exc).__name__}: {exc}); "
                      "the solution is returned and can be saved with ocp.save_results().")
        return self.solution

    def view(self, solution=None, cycles=3, geometry_dir=None, port=8080, block=True, joint_angles=True):
        """
        Play a solution in the browser (3D viewer).

        Parameters
        ----------
        solution : Solution or tuple, optional
            Defaults to the solution of the last ``solve``.
        cycles : int
            Periodic cycles to play.
        geometry_dir : str or Path, optional
            Folder with the model's ``.vtp`` meshes; found next to the model when
            omitted, with a stick-figure fallback.
        port : int
            Port of the web server (http://localhost:<port>).
        block : bool
            Keep playing until interrupted; with False the viewer is returned.
        joint_angles : bool or str or sequence of str
            True initially plots hip, knee, and ankle coordinates. A coordinate
            name or sequence selects other initial plots, for example
            ``["lumbar_extension", "arm_flex_r"]``. Each plot can select any
            model coordinate and overlays matching measurements. False hides
            the panel. Default True.

        Returns
        -------
        Viewer
            See :class:`biosym.results.viewer3d.Viewer`.
        """
        from biosym.results import viewer3d

        solution = solution if solution is not None else self.solution
        if solution is None:
            raise ValueError("Nothing to view: solve the problem or pass a solution.")
        return viewer3d.view_solution(self.model, solution, cycles=cycles, geometry_dir=geometry_dir,
                                      port=port, block=block, title=self.settings.get("name", "biosym"),
                                      settings=self.settings, tracking_data=self.objective.tracking_data,
                                      joint_angles=joint_angles)

    def save_results(self, path=None, solution=None, **kwargs):
        """
        Write the report and result files for a solution.

        Thin wrapper around biosym.results.save_results; see there for all
        options (outputs, metrics, plots, osim, full_cycle, ...).

        Parameters
        ----------
        path : str, optional
            Output stem. Default: settings.output.results.path, else the stem
            of settings.output.file, else "./results".
        solution : Solution, optional
            Default: the last solution returned by solve().

        Returns
        -------
        dict
            "metrics", "files", "warnings", "summary", "data".
        """
        from biosym.results import save_results

        solution = solution if solution is not None else self.solution
        if solution is None:
            raise RuntimeError("No solution yet: call solve() first or pass solution=.")
        self.results = save_results(self, solution, path, **kwargs)
        return self.results

