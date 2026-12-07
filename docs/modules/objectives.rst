Objectives
==========

Objective terms for optimal control problems.

Every ``<name>_term`` module is also importable (and usable in a setup file) under the
name without the suffix: ``biosym.objectives.effort`` is ``biosym.objectives.effort_term``,
``cot`` is ``cot_term``, ``jerk`` is ``jerk_term`` and so on. The learned state prior
(:mod:`biosym.objectives.state_prior_term`) is additionally available as
``biomechprior`` and ``biomechpriorvae``.

Each section below names a term as it is written in a setup file (``name: effort_term``). The arguments of the term go
under ``args`` of that entry.

Base Class
----------

.. autoclass:: biosym.objectives.base_objective.BaseObjective
   :members:
   :no-index:

Effort Term
-----------

In a setup file: ``name: effort_term``.

.. autoclass:: biosym.objectives.effort_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Torque Term
-----------

In a setup file: ``name: torque_term``.

.. autoclass:: biosym.objectives.torque_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Acceleration Term
-----------------

In a setup file: ``name: acceleration_term``.

.. autoclass:: biosym.objectives.acceleration_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Jerk Term
---------

In a setup file: ``name: jerk_term``.

.. autoclass:: biosym.objectives.jerk_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Joint Limit Term
----------------

In a setup file: ``name: joint_limit_term``.

.. autoclass:: biosym.objectives.joint_limit_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Manipulability Term
-------------------

In a setup file: ``name: manipulability_term``.

.. autoclass:: biosym.objectives.manipulability_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Positive Work Term
------------------

In a setup file: ``name: positive_work_term``.

.. autoclass:: biosym.objectives.positive_work_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

CoT Term
--------

In a setup file: ``name: cot_term``.

.. autoclass:: biosym.objectives.cot_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Metabolic Cost Term
-------------------

In a setup file: ``name: metabolic_cost_term``.

.. autoclass:: biosym.objectives.metabolic_cost_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Heelstrike Variance Term
------------------------

In a setup file: ``name: heelstrike_variance_term``.

Based on `arXiv:2610.08506 <https://arxiv.org/abs/2610.08506>`_.

.. autoclass:: biosym.objectives.heelstrike_variance_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

State Prior Term
----------------

In a setup file: ``name: state_prior_term``.

Based on `arXiv:2610.08506 <https://arxiv.org/abs/2610.08506>`_.

.. autoclass:: biosym.objectives.state_prior_term.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Track Angles
------------

In a setup file: ``name: track_angles``.

.. autoclass:: biosym.objectives.track_angles.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Track Markers
-------------

In a setup file: ``name: track_markers``.

Based on `Nitschke et al. (2023) <https://doi.org/10.7717/peerj.14852>`_, *Change the direction: 3D optimal control
simulation by directly tracking marker and ground reaction force data*, PeerJ.

.. autoclass:: biosym.objectives.track_markers.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

Track GRF
---------

In a setup file: ``name: track_grf``.

.. autoclass:: biosym.objectives.track_grf.Objective
   :class-doc-from: both
   :no-members:
   :no-inherited-members:
   :no-special-members:
   :no-index:

