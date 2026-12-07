"""The left/right mirror of a 3D gait model, checked against the model's own forward kinematics."""

import pytest

from biosym.constraints.periodicity import mirror_pose_error
from biosym.model.model import BiosymModel

pytestmark = pytest.mark.slow

NEGATE = ["pelvis_rotation", "pelvis_obliquity", "pelvis_tz", "lumbar_bending", "lumbar_rotation"]


@pytest.fixture(scope="module")
def gait3d():
    return BiosymModel("tests/models/gait3d_pelvis213.osim", compile_eom=False, fit_muscle_paths=False)


def test_true_mirror_is_exact(gait3d):
    # permutation plus the five unpaired frontal/transverse coordinates negated
    assert mirror_pose_error(gait3d, NEGATE) < 1e-5      # float32 in the test environment


def test_permutation_alone_is_not_a_mirror(gait3d):
    assert mirror_pose_error(gait3d) > 0.1
    # forgetting one of the five is also caught
    assert mirror_pose_error(gait3d, NEGATE[:-1]) > 0.01
