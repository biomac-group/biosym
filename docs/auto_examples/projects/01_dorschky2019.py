"""
Dorschky et al. 2019: IMU Tracking in 2D
========================================

This project repeats the gait analysis of `Dorschky et al. (2019) <https://doi.org/10.1016/j.jbiomech.2019.07.022>`_, *Estimation of gait kinematics and kinetics from inertial sensor data using optimal control of musculoskeletal models*, Journal of Biomechanics. It estimates 2D gait from IMU data with a muscle-driven model. First it solves standing, walking and running. Then it uses those solutions as the starting point to track the walking and running trials of each participant.

The project lives in the biosym-projects repository: `biosym-projects/dorschky2019 <https://github.com/biomac-group/biosym-projects/tree/main/dorschky2019>`_.

To get it, clone the repository and open the folder:

.. code-block:: bash

   git clone https://github.com/biomac-group/biosym-projects.git
   cd biosym-projects/dorschky2019

The README in the folder explains how to run it.
"""
# sphinx_gallery_thumbnail_path = '_static/projects/dorschky2019.png'
