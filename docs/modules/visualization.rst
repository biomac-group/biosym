Visualization
=============

Tools for visualizing simulation results and data in biosym.

.. automodule:: biosym.results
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
figure. The page offers play/pause, playback speed, a frame slider, camera presets
(side, front, top, iso) and a follow-pelvis switch, and the camera can be orbited
freely.

.. automodule:: biosym.results.viewer3d
   :members:
   :show-inheritance:
