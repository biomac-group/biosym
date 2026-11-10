"""
Make the small running reference used in the 3D running example.

The data are the treadmill trials at 3.5 m/s of Fukuchi et al. (2017), PeerJ 5:e3298, DOI 10.7717/peerj.3298 (CC BY 4.0,
data at DOI 10.6084/m9.figshare.4543435). The input folder holds one MATLAB file per subject (``RBDS001runT35.mat`` and so
on). Each file has the mean gait cycle of that subject on 100 samples, starting at foot strike of the right leg, for
``hip``, ``knee``, ``ankle`` (rad) and ``Fx``, ``Fy`` (body weights). The script averages over the subjects and writes
the mean and the standard deviation between subjects on 101 points (0 to 100 percent of the stride) to
``example_data/fukuchi_running_3_5ms.npz``. The raw data are not part of the repository.

Usage: ``uv run python docs/_scripts/make_fukuchi_reference.py <folder with the per-subject .mat files>``
"""
import glob
import os
import sys

import numpy as np
from scipy.io import loadmat

from biosym.utils.paths import find_repo_root

folder = sys.argv[1]
files = sorted(glob.glob(os.path.join(folder, "RBDS*runT35.mat")))
percent = np.linspace(0, 100, 101)
out = {"percent": percent, "n_subjects": len(files)}
for name, key, scale in [("hip", "hip", 180 / np.pi), ("knee", "knee", 180 / np.pi), ("ankle", "ankle", 180 / np.pi),
                         ("vgrf", "Fy", 1.0)]:
    curves = np.array([loadmat(f, squeeze_me=True, simplify_cells=True)[key]["mean"] for f in files]) * scale
    curves = np.array([np.interp(percent, np.linspace(0, 100, curves.shape[1]), c) for c in curves])
    out[name + "_mean"] = curves.mean(axis=0)
    out[name + "_sd"] = curves.std(axis=0)
np.savez_compressed(os.path.join(find_repo_root(), "example_data", "fukuchi_running_3_5ms.npz"), **out)
print(f"{len(files)} subjects")
