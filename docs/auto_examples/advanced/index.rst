

.. _sphx_glr_auto_examples_advanced:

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


.. toctree::
   :hidden:

   /auto_examples/advanced/01_sliding_contact_gait2d
   /auto_examples/advanced/02_tracking_simulation
   /auto_examples/advanced/03_sprint_start
   /auto_examples/advanced/04_tracking_simulation_3d
   /auto_examples/advanced/05_tracking_with_slope

