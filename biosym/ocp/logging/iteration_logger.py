"""
Iteration callback for logging objective function values during IPOPT optimization.

This module provides a callback function that IPOPT calls at each iteration,
allowing us to track the evolution of individual objective terms during solving.
"""

import numpy as np
import pandas as pd
import threading
from typing import Dict, List, Any
from biosym.ocp import utils


class IterationLogger:
    """
    Logger that captures objective function values at specified iteration intervals.
    
    This callback is invoked by IPOPT during optimization and stores objective
    values every N iterations for later analysis and visualization.
    
    Attributes
    ----------
    objective_manager : ObjectiveFunction
        The objective function manager containing all objective terms
    problem : CyIpoptProblem
        The IPOPT problem interface that has x_to_states method
    initial_guess_states : StatesDict
        Initial guess structure for converting x vectors to StatesDict
    iteration_interval : int
        How often to log (e.g., 100 means log every 100th iteration)
    log_data : List[Dict]
        Accumulated log entries with iteration number and objective values
    """
    
    def __init__(self, objective_manager, problem, initial_guess_states, iteration_interval: int = 100):
        """
        Initialize the iteration logger.
        
        Parameters
        ----------
        objective_manager : ObjectiveFunction
            The objective function manager from Collocation problem
        problem : CyIpoptProblem
            The IPOPT problem interface
        initial_guess_states : StatesDict
            Initial guess structure for converting x vectors
        iteration_interval : int, optional
            Log every N iterations (default: 100)
        """
        self.objective_manager = objective_manager
        self.problem = problem
        self.initial_guess_states = initial_guess_states
        self.iteration_interval = iteration_interval
        self.log_data = []
        self._lock = threading.Lock()
        
        # Column names. A term used twice (e.g. two hip_height constraints)
        # gets "#2", "#3", ... so its values do not overwrite each other.
        self.objective_names = _unique([
            obj._get_info().get("name", f"Objective_{i}")
            for i, obj in enumerate(objective_manager._objectives)])
        cons = getattr(problem, "cons", None)
        self.constraint_names = _unique([
            c._get_info().get("name", f"Constraint_{i}")
            for i, c in enumerate(getattr(cons, "_constraints", []) or [])])
            
        # Store latest state for visualization
        self.latest_state = None
    
    def __call__(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu,
                 d_norm, regularization_size, alpha_du, alpha_pr, ls_trials):
        """
        Callback function invoked by IPOPT at each iteration.
        
        Parameters
        ----------
        alg_mod : int
            Algorithm mode (0=regular, 1=restoration)
        iter_count : int
            Current iteration number
        obj_value : float
            Current objective function value
        inf_pr : float
            Primal infeasibility
        inf_du : float
            Dual infeasibility
        mu : float
            Barrier parameter
        d_norm : float
            Norm of step
        regularization_size : float
            Regularization value
        alpha_du : float
            Dual step size
        alpha_pr : float
            Primal step size
        ls_trials : int
            Number of line search trials
        
        Returns
        -------
        bool
            True to continue optimization, False to abort
        """
        # Only log at specified intervals (iteration 0 included)
        if iter_count % self.iteration_interval == 0:
            # Get current x from problem object (stored during objective evaluation)
            if hasattr(self.problem, '_current_x') and self.problem._current_x is not None:
                self._log_current_iteration(iter_count, self.problem._current_x,
                                            dict(IPOPT_objective=obj_value,
                                                 IPOPT_inf_pr=inf_pr, IPOPT_inf_du=inf_du,
                                                 IPOPT_mu=mu, IPOPT_restoration=int(alg_mod)))
        
        # Return True to continue optimization
        return True
    
    def _log_current_iteration(self, iter_count: int, x: np.ndarray, ipopt=None):
        """
        Log the current objective values.
        
        Parameters
        ----------
        iter_count : int
            Current iteration number
        x : np.ndarray
            Current optimization vector
        """
        # Convert x to StatesDict
        states, globals_dict = utils.x_to_states_dict(
            x,
            self.initial_guess_states,
            self.problem.globals_ if hasattr(self.problem, 'globals_') else None
        )
        
        # Evaluate each objective at current x
        log_entry = {"iteration": iter_count}
        # IPOPT's own convergence measures (primal/dual infeasibility, barrier).
        for key, val in (ipopt or {}).items():
            log_entry[key] = float(val)
        
        # Store latest state
        self.latest_state = states
        
        for i, (obj_func, weight, name) in enumerate(
            zip(
                self.objective_manager.objective_functions,
                self.objective_manager.weights,
                self.objective_names
            )
        ):
            # Evaluate unweighted objective
            try:
                obj_value = obj_func(states, globals_dict)
                # Store weighted value converted to standard Python float for JSON serializability
                log_entry[name] = float(weight * obj_value)
                #print(f"Objective {name} has {log_entry[name]} value at iteration {iter_count}")
            except Exception as e:
                # If evaluation fails, store NaN
                log_entry[name] = np.nan
                #print(f"Warning: Failed to evaluate {name} at iteration {iter_count}: {e}")
        
        # Log constraints if available
        if hasattr(self.problem, 'cons'):
            try:
                cons_manager = self.problem.cons
                # Evaluate all constraints (returns weighted vector)
                c_vec = np.asarray(cons_manager.confun(states, globals_dict), dtype=float).ravel()
                # Violation is the distance outside [cl, cu]. Using |g| alone
                # is only right for equalities: an inequality g >= 0 that is
                # comfortably satisfied has a large |g| and no violation.
                cl = np.asarray(getattr(cons_manager, "cl", []), dtype=float).ravel()
                cu = np.asarray(getattr(cons_manager, "cu", []), dtype=float).ravel()
                if cl.size == c_vec.size and cu.size == c_vec.size:
                    viol_all = np.maximum(0.0, np.maximum(cl - c_vec, c_vec - cu))
                else:
                    viol_all = np.abs(c_vec)

                # Iterate and slice to get individual constraint violations
                for i, name in enumerate(self.constraint_names):
                    start_idx = cons_manager.c_start[i]
                    end_idx = cons_manager.c_start[i+1]
                    # L1 norm of the violation; float for JSON serializability
                    log_entry[f"Constraint_{name}"] = float(np.sum(viol_all[start_idx:end_idx]))
            except Exception as e:
                print(f"Warning: Failed to evaluate constraints at iteration {iter_count}: {e}")

        with self._lock:
            self.log_data.append(log_entry)
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        Get logged data as a DataFrame.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with columns: iteration, objective_1, objective_2, ...
        """
        if not self.log_data:
            return pd.DataFrame()

        with self._lock:
            log_data = list(self.log_data)

        return pd.DataFrame(log_data)
    
    def to_csv(self, path):
        """Write the log to a CSV file; returns the path (None if empty)."""
        df = self.get_dataframe()
        if df.empty:
            return None
        df.to_csv(path, index=False)
        return path

    def reset(self):
        """Clear all logged data."""
        with self._lock:
            self.log_data = []


def _unique(names):
    """Suffix repeated names with #2, #3, ... (first occurrence unchanged)."""
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    return out