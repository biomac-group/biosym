:orphan:

.. _examples:

========
Examples
========


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>

Basic examples
==============

Load a model, solve a predictive simulation in 2D and batch model functions.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example demonstrates how to load a BiosymModel and perform basic operations including forward kinematics, dynamics computations, and performance analysis.">

.. only:: html

  .. image:: /auto_examples/basic/images/thumb/sphx_glr_01_model_loading_and_usage_thumb.png
    :alt:

  :doc:`/auto_examples/basic/01_model_loading_and_usage`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Basic Model Loading and Usage</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This is a recreation of &quot;gait2d&quot;, or 2D gait simulations in general">

.. only:: html

  .. image:: /auto_examples/basic/images/thumb/sphx_glr_02_predictive_simulation_2d_thumb.png
    :alt:

  :doc:`/auto_examples/basic/02_predictive_simulation_2d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Gait 2D</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Aka how can I use biosym for deep learning applications?">

.. only:: html

  .. image:: /auto_examples/basic/images/thumb/sphx_glr_03_batching_and_model_functions_thumb.png
    :alt:

  :doc:`/auto_examples/basic/03_batching_and_model_functions`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Batching</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

3D simulations
==============

Build an initial guess, solve standing and predict running at 3.5 m/s with a 3D musculoskeletal model.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A 3D muscle model has many coordinates and many muscles. A random start rarely leads to a good solution. This example builds a start that looks human.">

.. only:: html

  .. image:: /auto_examples/simulations_3d/images/thumb/sphx_glr_01_initial_guess_3d_thumb.png
    :alt:

  :doc:`/auto_examples/simulations_3d/01_initial_guess_3d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Initial Guess for 3D Standing Simulations</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example solves a static standing pose of the 3D muscle model. The start of the solver comes from Initial Guess for 3D Standing Simulations &lt;sphx_glr_auto_examples_simulations_3d_01_initial_guess_3d.py&gt;. The solution is the start of the running problem in the next example.">

.. only:: html

  .. image:: /auto_examples/simulations_3d/images/thumb/sphx_glr_02_standing_3d_thumb.png
    :alt:

  :doc:`/auto_examples/simulations_3d/02_standing_3d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Standing in 3D</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example predicts half a stride of running at 3.5 m/s with the 3D muscle model. The start is the standing solution of the standing example &lt;sphx_glr_auto_examples_simulations_3d_02_standing_3d.py&gt;, as set in running3d.yaml. The second half of the stride is the mirror image of the first.">

.. only:: html

  .. image:: /auto_examples/simulations_3d/images/thumb/sphx_glr_03_running_3d_thumb.png
    :alt:

  :doc:`/auto_examples/simulations_3d/03_running_3d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Running in 3D</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Advanced examples
=================

A custom contact geometry, marker tracking simulations in 2D and 3D, and a sprint start with hand contact in 3D (fastest transition from the set position to a running stride).


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This tutorial shows how to build a custom ground-contact (GC) model from scratch and plug it into biosym, instead of using the built-in huntcrossley/``springdamper`` force laws and contact geometry.">

.. only:: html

  .. image:: /auto_examples/advanced/images/thumb/sphx_glr_01_sliding_contact_gait2d_thumb.png
    :alt:

  :doc:`/auto_examples/advanced/01_sliding_contact_gait2d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A Custom Ground-Contact Model: Sliding Contact Point</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Tracking objectives compare a simulated movement with experimental measurements, here marker positions plus ground reaction forces (GRF). Before making that comparison, marker positions, ground reaction forces, and joint angles need a common time grid, consistent units, and a coordinate frame that matches the model.">

.. only:: html

  .. image:: /auto_examples/advanced/images/thumb/sphx_glr_02_tracking_simulation_thumb.png
    :alt:

  :doc:`/auto_examples/advanced/02_tracking_simulation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Marker Tracking Simulations in 2D</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="I wanted to do something funky, so here&#x27;s a scratch example of a sprint start with hand contact.  I use the 3D model of the running example, add a contact sphere to each wrist, and try to predict a sprint start in three steps.  I didn&#x27;t use any data for this, so the result is not realistic, it should rather give inspiration for what you can do with biosym. ">

.. only:: html

  .. image:: /auto_examples/advanced/images/thumb/sphx_glr_03_sprint_start_thumb.png
    :alt:

  :doc:`/auto_examples/advanced/03_sprint_start`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A Sprint Start with Hand Contact</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Track the walking trial from sphx_glr_auto_examples_advanced_02_tracking_simulation.py with the 3D SIPP muscle model. The same marker, GRF, and IK files supply the measurements. The 2D tutorial explains loading, preprocessing, and the shared TrackingData container.">

.. only:: html

  .. image:: /auto_examples/advanced/images/thumb/sphx_glr_04_tracking_simulation_3d_thumb.png
    :alt:

  :doc:`/auto_examples/advanced/04_tracking_simulation_3d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Marker Tracking Simulations in 3D</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Track lower-body markers, joint angles, and ground reaction forces while satisfying the equations of motion. Direct collocation splits the motion into time points called nodes and optimizes them together. This example uses participant 2, trial 3, from MRI gait: treadmill walking at 1.3 m/s on a +4.57 degree slope (8% grade).">

.. only:: html

  .. image:: /auto_examples/advanced/images/thumb/sphx_glr_05_tracking_with_slope_thumb.gif
    :alt:

  :doc:`/auto_examples/advanced/05_tracking_with_slope`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Tracking Uphill Walking in 2D</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

External projects
=================

Research projects built on biosym. 


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This project repeats the gait analysis of Dorschky et al. (2019), Estimation of gait kinematics and kinetics from inertial sensor data using optimal control of musculoskeletal models, Journal of Biomechanics. It estimates 2D gait from IMU data with a muscle-driven model. First it solves standing, walking and running. Then it uses those solutions as the starting point to track the walking and running trials of each participant.">

.. only:: html

  .. image:: /auto_examples/projects/images/thumb/sphx_glr_01_dorschky2019_thumb.png
    :alt:

  :doc:`/auto_examples/projects/01_dorschky2019`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Dorschky et al. 2019: IMU Tracking in 2D</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This project predicts 3D walking with a muscle-driven model that has 92 muscles. It follows the pipeline of the preprint of Gambietz et al. (2026), Closing the realism gap in physics-based gait simulations with a learned state prior, arXiv:2610.08506. First it creates a random standing pose. Then it simulates half a gait cycle at several speeds. A learned state prior guides the search, and each speed is solved from many seeds.">

.. only:: html

  .. image:: /auto_examples/projects/images/thumb/sphx_glr_02_3d_simulations_thumb.png
    :alt:

  :doc:`/auto_examples/projects/02_3d_simulations`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3D Gait with the State Prior</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This project has the code for the realistic treadmill controller of Fleischmann et al. (2026). It predicts the instantaneous treadmill speed from the ground reaction forces and is fitted and validated on experimental data. A second part adds the controller to optimal control gait simulations with biosym and compares ideal (fixed speed) and realistic treadmill walking.">

.. only:: html

  .. image:: /auto_examples/projects/images/thumb/sphx_glr_03_realistic_treadmill_sim_thumb.png
    :alt:

  :doc:`/auto_examples/projects/03_realistic_treadmill_sim`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Realistic Treadmill Controller</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:
   :includehidden:


   /./auto_examples/basic/index.rst
   /./auto_examples/simulations_3d/index.rst
   /./auto_examples/advanced/index.rst
   /./auto_examples/projects/index.rst


.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: auto_examples_python.zip </auto_examples/auto_examples_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: auto_examples_jupyter.zip </auto_examples/auto_examples_jupyter.zip>`


.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
