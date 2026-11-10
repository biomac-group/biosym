.. _model-downloads:

=========
Downloads
=========

Ready-to-use model bundles. Each zip unpacks to a self-contained folder: load
the ``.yaml`` (or the ``.xml``/``.osim`` where no ``.yaml`` is given) with
:func:`biosym.model.model.load_model`; all files it references are included.

.. code-block:: python

   from biosym.model.model import load_model

   model = load_model("gait2d/gait2d.yaml")

Examples package
================

All example scripts with the models and data they load. Unzip it, go into the
folder and run a script from there. The paths inside the scripts and setup files
then work as they are.

.. code-block:: bash

   cd biosym_examples
   python examples/basic/02_predictive_simulation_2d.py

The package holds the ``examples`` folder, the 2D models of the basic examples,
the shipped 3D model ``sipp_runmad`` and the measured data of the tracking and
running examples. The stored results of the solves are not in it. The examples
make them when you run them. The package is about 20 MB, most of it the marker
data of the tracking example.

:download:`Download biosym_examples.zip <_generated_downloads/biosym_examples.zip>`

2D models
=========

gait2d
------

A basic sagittal-plane gait model (9 DOF: pelvis x/y/tilt, hip, knee and ankle
of both legs) with 17 Hill-type muscles (``hill_2d``). Definitions are based on
the `BioMAC-Sim-Toolbox <https://github.com/mad-lab-fau/BioMAC-Sim-Toolbox>`_;
the ground contact is the contact-point model of
`Nitschke et al. (2020) <https://doi.org/10.1038/s41598-020-73856-w>`_.
Contains the config (``.yaml``), the MuJoCo body (``.xml``), the actuator
definition and the ground contact definition.

:download:`Download gait2d.zip <_generated_downloads/gait2d.zip>`

gait2d (Hunt-Crossley contact)
------------------------------

The gait2d model and muscles with Hunt-Crossley smooth contact points for the
ground contact.

:download:`Download gait2d_huntcrossley.zip <_generated_downloads/gait2d_huntcrossley.zip>`

gait2d (torque-driven)
----------------------

The gait2d body with six joint torque actuators (hip, knee, ankle of both
legs; ``general`` actuators) instead of muscles, and the contact-point ground
contact of gait2d.

:download:`Download gait2d_torque.zip <_generated_downloads/gait2d_torque.zip>`

Pendulum
--------

Two minimal MuJoCo test models: a cart-pole (``pendulum.xml``, 2 DOF) and a
3D variant (``pendulum_3d.xml``, 6 DOF). No ground contact or actuators.

:download:`Download pendulum.zip <_generated_downloads/pendulum.zip>`

3D models
=========

SIPP runmad (generic 3D gait model)
-----------------------------------

The standard 3D model of biosym: BioMAC's SIPP *runmad* model (33 DOF) with the
BioMAC-Sim-Toolbox muscle (``Gait3dMuscle``, 92 muscles) and 10 arm torque
actuators. Ground contact is 12 spheres (6 per foot) with the Hunt-Crossley
contact law and implicit contact forces. The toe joints use the spring-damper
of Falisse et al. (2022); all other passive joint properties follow the
toolbox. The muscle data is generated from the ``.osim`` on the first build
(and cached in ``~/.biosym``), so the first load takes longer. The underlying
OpenSim model derives from the 3D gait model of Delp, Hamner, Seth, Anderson
and Thelen (see the credits in the ``.osim``).

Contents:

* ``sipp_runmad.yaml``: the model, for standing and trajectory problems alike
  (instantaneous contact velocity, ``contact_implicit.xml``).
* ``sipp_runmad.osim``: the OpenSim model.
* ``Geometry/``: the ``.vtp`` meshes used by the 3D viewer (``biosym-view``);
  keep the folder next to the ``.osim``.

:download:`Download sipp_runmad.zip <_generated_downloads/sipp_runmad.zip>`

gait3d (OpenSim model only)
---------------------------

The BioMAC-Sim-Toolbox 3D gait model (``gait3d_pelvis213.osim``, Thelen2003
muscles, simple arms, pelvis rotation-obliquity-tilt sequence) as a plain
OpenSim file, without a biosym ``.yaml`` or ground contact. It is the reference
model for the comparisons against OpenSim in the test suite.

:download:`Download gait3d_pelvis213.zip <_generated_downloads/gait3d_pelvis213.zip>`
