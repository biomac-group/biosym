"""
3D Gait with the State Prior
============================

This project predicts 3D walking with a muscle-driven model that has 92 muscles. It follows the pipeline of the preprint of `Gambietz et al. (2026) <https://arxiv.org/abs/2610.08506>`_, *Closing the realism gap in physics-based gait simulations with a learned state prior*, arXiv:2610.08506. First it creates a random standing pose. Then it simulates half a gait cycle at several speeds. A learned state prior guides the search, and each speed is solved from many seeds.

The project lives in the biosym-projects repository: `biosym-projects/3d_simulations <https://github.com/biomac-group/biosym-projects/tree/main/3d_simulations>`_.

To get it, clone the repository and open the folder:

.. code-block:: bash

   git clone https://github.com/biomac-group/biosym-projects.git
   cd biosym-projects/3d_simulations

The README in the folder explains how to run it.

The video shows a simulated walk at 1.33 m/s from the preprint, played in slow motion.

.. raw:: html

   <video class="bs-video" style="aspect-ratio: 1 / 1; max-width: 540px" poster="../../_static/projects/3d_simulations.png" autoplay loop muted playsinline controls>
     <source src="../../_static/projects/3d_simulations.webm" type="video/webm">
     <source src="../../_static/projects/3d_simulations.mp4" type="video/mp4">
     <a href="../../_static/projects/3d_simulations.mp4">Download the video (mp4)</a>
   </video>
"""
# sphinx_gallery_thumbnail_path = '_static/projects/3d_simulations.png'
