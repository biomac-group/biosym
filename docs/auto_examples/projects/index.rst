

.. _sphx_glr_auto_examples_projects:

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

   /auto_examples/projects/01_dorschky2019
   /auto_examples/projects/02_3d_simulations
   /auto_examples/projects/03_realistic_treadmill_sim

