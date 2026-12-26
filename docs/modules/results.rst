Results and Visualization
=========================

Saving, reporting, plotting and viewing solutions, including the interactive 3D viewer.

Overview
--------

.. automodule:: biosym.results

Result data
-----------

.. automodule:: biosym.results.data
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: biosym.results.writers
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: biosym.results.metrics
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: biosym.results.compare
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: biosym.results.tracking
   :members:
   :undoc-members:
   :show-inheritance:

Plots
-----

.. automodule:: biosym.results.plots
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: biosym.results.stickfigure
   :members:
   :undoc-members:
   :show-inheritance:

Interactive 3D viewer
---------------------

A solved problem can be played in the browser with ``ocp.view()``, or a saved
result with the ``biosym-view`` command (``biosym-view result.pkl --cycles 3``).
The model's ``.vtp`` meshes are found next to the ``.osim`` file (or in
``$BIOSYM_GEOMETRY_DIR``, or passed with ``geometry_dir``) and moved with the
model's own forward kinematics; without geometry the model is drawn as a stick
figure.

The coordinate panel initially plots hip, knee, and ankle angles. Each dropdown selects any model coordinate. Rotations use degrees and translations use metres. Matching experimental measurements are overlaid when available. Choose the initial coordinates with ``ocp.view(joint_angles=["lumbar_extension", "arm_flex_r"])`` or ``biosym-view result.pkl --joint-angles lumbar_extension arm_flex_r``. Use ``joint_angles=False`` or ``--no-joint-angles`` to hide the panel.

.. automodule:: biosym.results.viewer3d
   :members:
   :undoc-members:
   :show-inheritance:

OpenSim viewer
--------------

.. automodule:: biosym.results.opensim_viewer
   :members:
   :undoc-members:
   :show-inheritance:


Blender rendering
-----------------

Video and still renders of the meshes on the dark documentation background need the optional
``bpy`` package (``pip install biosym[render]``); from the command line use ``biosym-render``.
Call ``prepare_motion`` once and ``render_motion`` for each output to avoid recomputing the kinematics.

.. automodule:: biosym.results.render
   :members:
   :undoc-members:
   :show-inheritance:
