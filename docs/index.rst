.. biosym documentation master file

biosym
======

.. container:: bs-hero

   Musculoskeletal optimal control simulations in JAX

.. raw:: html

   <video class="bs-video" poster="_static/title.png" autoplay loop muted playsinline controls>
     <source src="_static/title.webm" type="video/webm">
     <source src="_static/title.mp4" type="video/mp4">
     <a href="_static/title.mp4">Download the video (mp4)</a>
   </video>

Quickstart
----------

.. code-block:: bash

   pip install biosym

.. code-block:: python

   from biosym.ocp.collocation import Collocation

   ocp = Collocation("examples/running3d.yaml")
   solution = ocp.solve()
   ocp.view()

This reads the configuration file, solves the problem with IPOPT and opens the result in the 3D viewer in your browser.
On a desktop PC it takes 10 to 20 minutes. The run starts from a standing solution, which the
:doc:`3D examples <auto_examples/simulations_3d/index>` show how to make.

Configuration of an Optimal Control Problem
-------------------------------------------

The whole problem is described in one YAML file. This is ``examples/running3d.yaml``, the half stride of running
at 3.5 m/s from the video above, slightly shortened.

.. raw:: html

   <div class="bs-yaml" role="group" aria-label="Annotated running3d.yaml">
   <pre class="bs-ypanel"><code>
   <span class="bs-l bs-b1"><span class="bs-n bs-n1" aria-hidden="true">1</span>collocation:</span>
   <span class="bs-l bs-b1">  settings:</span>
   <span class="bs-l bs-b1">    model: docs/_models/sipp_runmad/sipp_runmad.yaml</span>
   <span class="bs-l bs-b2"><span class="bs-n bs-n2" aria-hidden="true">2</span>    nnodes: 50</span>
   <span class="bs-l bs-b2">    discretization:</span>
   <span class="bs-l bs-b2">      type: euler</span>
   <span class="bs-l bs-b2">      args: {mode: backward}</span>
   <span class="bs-l bs-b3"><span class="bs-n bs-n3" aria-hidden="true">3</span>    # IPOPT settings</span>
   <span class="bs-l bs-b3">    tol: 1e-3</span>
   <span class="bs-l bs-b3">    constr_viol_tol: 1e-4</span>
   <span class="bs-l bs-b3">    max_iter: 10000</span>
   <span class="bs-l bs-b4"><span class="bs-n bs-n4" aria-hidden="true">4</span>  objectives:</span>
   <span class="bs-l bs-b4">    - name: cot_term</span>
   <span class="bs-l bs-b4">      weight: 1</span>
   <span class="bs-l bs-b4">    - name: state_prior_term</span>
   <span class="bs-l bs-b4">      weight: 1</span>
   <span class="bs-l bs-b4">    - name: effort_term</span>
   <span class="bs-l bs-b4">      weight: 1</span>
   <span class="bs-l bs-b4">      args: {select: torques, speedweighting: true}</span>
   <span class="bs-l bs-b4">    - name: heelstrike_variance_term</span>
   <span class="bs-l bs-b4">      weight: 100</span>
   <span class="bs-l bs-b5"><span class="bs-n bs-n5" aria-hidden="true">5</span>  constraints:</span>
   <span class="bs-l bs-b5">    - name: dynamics</span>
   <span class="bs-l bs-b5">    - name: periodicity</span>
   <span class="bs-l bs-b5">      args:</span>
   <span class="bs-l bs-b5">        symmetry: true</span>
   <span class="bs-l bs-b5">        mirror_negate: [pelvis_rotation, pelvis_obliquity, pelvis_tz, lumbar_bending, lumbar_rotation]</span>
   <span class="bs-l bs-b5">        exclude: [3]</span>
   <span class="bs-l bs-b6"><span class="bs-n bs-n6" aria-hidden="true">6</span>  initial_guess:</span>
   <span class="bs-l bs-b6">    type: from_file</span>
   <span class="bs-l bs-b6">    file: examples/_results/standing_3d_solution.pkl</span>
   <span class="bs-l bs-b7"><span class="bs-n bs-n7" aria-hidden="true">7</span>  bounds:</span>
   <span class="bs-l bs-b7">    start_at_origin: true</span>
   <span class="bs-l bs-b7">    dur: [0.2, 0.4]</span>
   <span class="bs-l bs-b7">    speed: 3.5</span>
   <span class="bs-l bs-b8"><span class="bs-n bs-n8" aria-hidden="true">8</span>    coordinate_ranges_unit: deg</span>
   <span class="bs-l bs-b8">    coordinate_ranges:</span>
   <span class="bs-l bs-b8">      arm_flex_*: [-40, 40]</span>
   <span class="bs-l bs-b8">      # ...</span>
   </code></pre>
   <ol class="bs-legend">
   <li class="bs-b1"><span class="bs-n bs-n1" aria-hidden="true">1</span><div><b>Model</b> Path to the model definition. This can be a biosym <code>.yaml</code> file, a MuJoCo <code>.xml</code> file or an OpenSim <code>.osim</code> file.</div></li>
   <li class="bs-b2"><span class="bs-n bs-n2" aria-hidden="true">2</span><div><b>Discretization</b> <code>nnodes</code> is the number of time points over the simulation duration. The time points are set up in a collocation scheme using backward euler steps.</div></li>
   <li class="bs-b3"><span class="bs-n bs-n3" aria-hidden="true">3</span><div><b>IPOPT settings</b> Passed on to IPOPT, the solver: tolerances and the maximum number of iterations.</div></li>
   <li class="bs-b4"><span class="bs-n bs-n4" aria-hidden="true">4</span><div><b>Objectives</b> The terms that are minimised. Each has a name and a weight, and some take extra arguments. Here: cost of transport, the learned state prior, effort of the arm torques and a penalty for having multiple heel strikes during the stride.</div></li>
   <li class="bs-b5"><span class="bs-n bs-n5" aria-hidden="true">5</span><div><b>Constraints</b> Listed by name. <code>dynamics</code> makes the equations of motion hold at every node. <code>periodicity</code> makes the end of the stride match the start. With <code>symmetry</code> the last node is the mirror image of the first, so half a stride is enough. <code>mirror_negate</code> lists the coordinates that change sign in the mirror. <code>exclude: [3]</code> leaves out state 3, the forward position of the pelvis (<code>pelvis_tx</code>), because it keeps moving forward.</div></li>
   <li class="bs-b6"><span class="bs-n bs-n6" aria-hidden="true">6</span><div><b>Initial guess</b> Where the solver starts. Here it is the standing solution, loaded from a file to initialise the solver at every node.</div></li>
   <li class="bs-b7"><span class="bs-n bs-n7" aria-hidden="true">7</span><div><b>Bounds</b> Limits for the variables. The model limits are always used. <code>dur</code> is the allowed duration of the half stride in seconds, <code>speed</code> is the running speed in m/s and <code>start_at_origin</code> puts the first node at zero forward and sideways position.</div></li>
   <li class="bs-b8"><span class="bs-n bs-n8" aria-hidden="true">8</span><div><b>Coordinate ranges</b> Tighter joint ranges in degrees. Wildcards work: <code>arm_flex_*</code> matches all arm flexion coordinates.</div></li>
   </ol></div>

Musculoskeletal models in biosym
--------------------------------

Models are described by a YAML file as well. It points to the model definition and adds what biosym needs on top.
This is a shortened ``sipp_runmad.yaml``, the model of the video above. It has 33 degrees of freedom, 92 muscles and
10 arm torque actuators. The muscle and joint setup follows the
`BioMAC-Sim-Toolbox <https://github.com/mad-lab-fau/BioMAC-Sim-Toolbox>`_. You can download the model on the :doc:`Downloads <downloads>` page.

.. raw:: html

   <div class="bs-yaml" role="group" aria-label="Annotated sipp_runmad.yaml">
   <pre class="bs-ypanel"><code>
   <span class="bs-l bs-b1"><span class="bs-n bs-n1" aria-hidden="true">1</span>model:</span>
   <span class="bs-l bs-b1">  name: sipp_runmad.osim</span>
   <span class="bs-l bs-b1">  additional_parameters:</span>
   <span class="bs-l bs-b2"><span class="bs-n bs-n2" aria-hidden="true">2</span>    transform_fit: toolbox</span>
   <span class="bs-l bs-b3"><span class="bs-n bs-n3" aria-hidden="true">3</span>    ground_contact:</span>
   <span class="bs-l bs-b3">      replace_existing: true</span>
   <span class="bs-l bs-b3">      file: contact_implicit.xml</span>
   <span class="bs-l bs-b4"><span class="bs-n bs-n4" aria-hidden="true">4</span>    joints:</span>
   <span class="bs-l bs-b4">      knee_angle_r:</span>
   <span class="bs-l bs-b4">        damping: 1.0</span>
   <span class="bs-l bs-b4">        spring_stiffness: 1.0</span>
   <span class="bs-l bs-b4">        limit_quadratic: 5000.0</span>
   <span class="bs-l bs-b4">        passive_lower: -2.059</span>
   <span class="bs-l bs-b4">        passive_upper: 0.140</span>
   <span class="bs-l bs-b4">      # ...</span>
   <span class="bs-l bs-b5"><span class="bs-n bs-n5" aria-hidden="true">5</span>    actuators:</span>
   <span class="bs-l bs-b5">      muscle_model: gait3d</span>
   </code></pre>
   <ol class="bs-legend">
   <li class="bs-b1"><span class="bs-n bs-n1" aria-hidden="true">1</span><div><b>Model</b> The model definition: an OpenSim <code>.osim</code> file with the bodies, joints, muscles and meshes. biosym also reads MuJoCo <code>.xml</code> files. Everything below changes or adds to what the file contains.</div></li>
   <li class="bs-b2"><span class="bs-n bs-n2" aria-hidden="true">2</span><div><b>Joint transforms</b> How the spline-shaped joint motions of the OpenSim file are turned into smooth functions. <code>toolbox</code> uses the degree 4 polynomial fit of the <a href="https://github.com/mad-lab-fau/BioMAC-Sim-Toolbox">BioMAC-Sim-Toolbox</a>.</div></li>
   <li class="bs-b3"><span class="bs-n bs-n3" aria-hidden="true">3</span><div><b>Ground contact</b> Contact models can be supplied as a separate <code>.xml</code> file. Here: 12 contact spheres on the feet with a smoothed Hunt-Crossley force law. <code>replace_existing</code> drops any contact of the model file.</div></li>
   <li class="bs-b4"><span class="bs-n bs-n4" aria-hidden="true">4</span><div><b>Joints</b> Passive properties of every joint: damping, a spring, and a stiff wall (<code>limit_quadratic</code>) outside the passive range. The toe joints use a plain spring and damper without a wall. This is done here because the joint ranges from OpenSim are larger than the range where the muscle paths are valid.</div></li>
   <li class="bs-b5"><span class="bs-n bs-n5" aria-hidden="true">5</span><div><b>Actuators</b> The 92 muscles use the Gait3d muscle model of the <a href="https://github.com/mad-lab-fau/BioMAC-Sim-Toolbox">BioMAC-Sim-Toolbox</a>. Additional 10 arm joints are driven by torque actuators.</div></li>
   </ol></div>

New here? Continue with :doc:`Getting Started <README>`, browse the
:doc:`Examples <auto_examples/index>`, or look up a class in the
:doc:`API reference <modules/index>`.

Trivia
--------------------------------
We write it "biosym" because the model definitions are based on `SymPy <https://www.sympy.org/>`_. Under the hood, the `SymPy <https://www.sympy.org/>`_ kinematic tree is still built, and we use it to verify the correctness of the equations of motion. For new developers, we recommend to define custom objectives and constraints based on the symbolic model, and once correct, convert them to JAX functions for speed. 


.. toctree::
   :hidden:
   :maxdepth: 1

   Getting Started <README.md>
   Examples <auto_examples/index.rst>
   API Reference <modules/index.rst>
   Downloads <downloads.rst>
   Changelog <CHANGELOG.md>
