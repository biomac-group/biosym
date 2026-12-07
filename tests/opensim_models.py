"""Small OpenSim models used to validate biosym against OpenSim itself.

Not a test module -- shared builders for `test_fk_against_opensim.py` and
`test_inverse_dynamics_against_opensim.py`, so both check the same configurations.

The configurations exist to cover the joint-frame conventions biosym has to
reproduce. OpenSim defines every joint with two `PhysicalOffsetFrame`s (one on the
parent, one on the child), each carrying a translation *and an orientation*, and
biosym compresses that into one frame per body. The rotated variants are the ones
that matter: the planar/identity-frame models used elsewhere in the suite cannot
detect a dropped or transposed frame rotation, because at identity every convention
agrees.
"""

import numpy as np

try:
    import opensim
except ImportError:  # pragma: no cover - guarded by importorskip in the tests
    opensim = None


# Deliberately awkward: no axis-aligned symmetry and all three Euler angles large,
# so a transposed or mis-ordered rotation cannot coincidentally pass. Comparable to
# Rajagopal's walker knee, whose child_orientation is ~[-94, 83, 90] degrees.
ROTATED_FRAME_XYZ = (-1.1, 0.9, 1.5)  # radians

ZERO = (0.0, 0.0, 0.0)


def _vec3(v):
    return opensim.Vec3(*v)


def _add_body(model, name, mass, com, inertia_diag):
    body = opensim.Body(
        name, mass, _vec3(com),
        opensim.Inertia(*inertia_diag, 0.0, 0.0, 0.0),
    )
    model.addBody(body)
    return body


COORD_RANGES = {  # applied after finalizeConnections, see build_model
    "shoulder_angle": (-2.0, 2.0),
    "elbow_angle": (-2.0, 2.0),
    "elbow_slide": (-0.25, 0.25),
    "tip_angle": (-2.0, 2.0),
    "patella_angle": (-2.0, 2.0),
}


def _pin(name, parent, p_loc, p_rot, child, c_loc, c_rot, coord):
    joint = opensim.PinJoint(
        name, parent, _vec3(p_loc), _vec3(p_rot), child, _vec3(c_loc), _vec3(c_rot))
    joint.updCoordinate().setName(coord)
    return joint


# --------------------------------------------------------------------------
# CustomJoint models are written as XML, not built through the API.
#
# `opensim.CustomJoint(..., SpatialTransform)` raises "Cannot clear Channels of
# single-value Output" from inside SWIG on this build, so a CustomJoint simply
# cannot be constructed from Python. Since every OpenSim model is an XML file
# anyway, and the parser under test reads the file rather than the Python object,
# emitting the XML directly costs nothing and sidesteps the bindings entirely.
# --------------------------------------------------------------------------

# Offset frames must be named "<body>_offset": OsimParser recovers the body a frame
# belongs to by stripping that suffix (osim_utils.normalize_body_name). A frame named
# after the joint instead (e.g. "lower_tip_offset") invents a body called "lower_tip"
# and quietly detaches the subtree. Repeating a name across joints is fine and is what
# Rajagopal2016 does -- frames are owned by their joint, so the paths still differ.
def _xml_frame(name, parent_path, translation, orientation):
    return f"""
                        <PhysicalOffsetFrame name="{name}">
                            <socket_parent>{parent_path}</socket_parent>
                            <translation>{' '.join(f'{v!r}' for v in translation)}</translation>
                            <orientation>{' '.join(f'{v!r}' for v in orientation)}</orientation>
                        </PhysicalOffsetFrame>"""


def _xml_transform_axis(index, coord, axis, function_xml):
    """One TransformAxis. `coord` may be None for an unused axis."""
    role = "rotation" if index < 3 else "translation"
    number = index + 1 if index < 3 else index - 2
    coords = f"<coordinates>{coord}</coordinates>" if coord else "<coordinates/>"
    return f"""
                        <TransformAxis name="{role}{number}">
                            {coords}
                            <axis>{' '.join(f'{v!r}' for v in axis)}</axis>
                            {function_xml}
                        </TransformAxis>"""


# An unused axis. Real .osim files use a zero Constant here; a LinearFunction with
# no coordinate is not inert -- OpenSim evaluates it to 1, translating the joint.
XML_UNUSED = "<Constant name='function'><value>0</value></Constant>"


def _xml_linear(slope, intercept):
    return (f"<LinearFunction name='function'>"
            f"<coefficients>{slope!r} {intercept!r}</coefficients></LinearFunction>")


def _xml_spline(x_values, y_values):
    return (f"<SimmSpline name='function'>"
            f"<x>{' '.join(f'{v!r}' for v in x_values)}</x>"
            f"<y>{' '.join(f'{v!r}' for v in y_values)}</y></SimmSpline>")


def _xml_body(name, mass, com, inertia_diag):
    return f"""
                <Body name="{name}">
                    <mass>{mass!r}</mass>
                    <mass_center>{' '.join(f'{v!r}' for v in com)}</mass_center>
                    <inertia>{' '.join(f'{v!r}' for v in inertia_diag)} 0 0 0</inertia>
                </Body>"""


def _xml_coordinate(name, lo, hi, default=0.0):
    return f"""
                        <Coordinate name="{name}">
                            <default_value>{default!r}</default_value>
                            <range>{lo!r} {hi!r}</range>
                            <clamped>false</clamped>
                        </Coordinate>"""


def build_model(path, config):
    """Write a small .osim for `config` and return its path.

    Configurations:
      pin_flat      two pin joints, identity joint frames (the 2D/MuJoCo-like case)
      pin_rotated   the same chain with a strongly rotated middle joint frame
      weld_rotated  pin chain plus a welded tip hanging off a rotated frame
      coupled_rotated  pin chain plus a "patella" body whose coordinate is driven
                    by another coordinate via a CoordinateCouplerConstraint
      custom_multiaxis  CustomJoints: one coordinate driving three axes at once,
                    and a negative LinearFunction axis
                    (see `build_custom_multiaxis_model`)
    """
    if config == "custom_multiaxis":
        return build_custom_multiaxis_model(path)

    rotate = config != "pin_flat"
    rot = ROTATED_FRAME_XYZ if rotate else ZERO

    model = opensim.Model()
    model.setName(f"validation_{config}")
    model.setGravity(opensim.Vec3(0, -9.81, 0))
    ground = model.getGround()

    upper = _add_body(model, "upper", 4.0, (0.0, -0.15, 0.0), (0.05, 0.012, 0.05))
    lower = _add_body(model, "lower", 2.5, (0.0, -0.20, 0.0), (0.03, 0.008, 0.03))

    model.addJoint(_pin("shoulder", ground, ZERO, ZERO,
                        upper, (0.0, 0.15, 0.0), ZERO, "shoulder_angle"))

    # The joint under test, offset well away from the origin so a dropped rotation
    # shows up as a large position error rather than a rounding-sized one.
    p_loc, c_loc = (0.02, -0.35, 0.01), (0.0, 0.18, 0.0)
    model.addJoint(_pin("elbow", upper, p_loc, rot, lower, c_loc, rot, "elbow_angle"))

    # A third body BELOW the rotated joint is essential. A dropped frame rotation
    # does not move the rotated joint's own child -- that child's origin is placed by
    # an offset expressed in the *parent's* frame -- it moves everything further
    # down the chain. This mirrors Rajagopal2016, where the knee is fine and the
    # talus/calcn/toes below it are 0.8 m out.
    tip = _add_body(model, "tip", 0.5, (0.0, -0.05, 0.0), (0.002, 0.002, 0.002))
    tip_loc = (0.01, -0.30, -0.02)
    if config == "weld_rotated":
        model.addJoint(opensim.WeldJoint(
            "tip_joint", lower, _vec3(tip_loc), _vec3(rot), tip, _vec3(ZERO), _vec3(ZERO)))
    else:
        model.addJoint(_pin("tip_joint", lower, tip_loc, ZERO,
                            tip, ZERO, ZERO, "tip_angle"))

    if config == "coupled_rotated":
        # A "patella": its own body on its own joint, but its coordinate is driven
        # by the elbow through an identity LinearFunction -- the structure of
        # Rajagopal2016's patellofemoral joint. It must keep moving with its driver
        # while contributing no degree of freedom.
        patella = _add_body(model, "patella", 0.4, (0.0, 0.02, 0.0), (0.002, 0.002, 0.002))
        model.addJoint(_pin("patellofemoral", upper, (0.03, -0.32, 0.0), rot,
                            patella, ZERO, rot, "patella_angle"))

        independent = opensim.ArrayStr()
        independent.append("elbow_angle")
        constraint = opensim.CoordinateCouplerConstraint()
        constraint.setName("patellofemoral_con")
        constraint.setIndependentCoordinateNames(independent)
        constraint.setDependentCoordinateName("patella_angle")
        constraint.setFunction(opensim.LinearFunction(1.0, 0.0))
        model.addConstraint(constraint)

    model.finalizeConnections()

    cs = model.updCoordinateSet()
    for i in range(cs.getSize()):
        coord = cs.get(i)
        lo, hi = COORD_RANGES.get(coord.getName(), (-2.0, 2.0))
        coord.setRangeMin(lo)
        coord.setRangeMax(hi)

    model.printToXML(str(path))
    return str(path)


CONFIGS = ("pin_flat", "pin_rotated", "weld_rotated", "coupled_rotated",
           "custom_multiaxis")


# A SimmSpline through collinear points reproduces the straight line exactly, so
# these coefficients are what biosym's affine reduction of the axis must recover --
# to full precision, at every pose, not just at the linearisation point. Both have
# a non-zero value at q = 0, which is precisely what dropping the axis loses.
SPLINE_TX = (0.05, -0.02)   # (intercept [m], slope [m/rad]) along the joint x
SPLINE_TY = (-0.03, 0.04)   # ... along the joint y
SPLINE_KNOTS = (-2.0, -1.0, 0.0, 1.0, 2.0)


def _collinear_spline(intercept, slope):
    return _xml_spline(SPLINE_KNOTS, [intercept + slope * x for x in SPLINE_KNOTS])


def build_custom_multiaxis_model(path):
    """A CustomJoint whose elbow drives three axes from one coordinate.

    Reproduces, in miniature, the two things Rajagopal2016 needs and that a
    single-axis reduction gets wrong:

    * **Secondary axes.** `elbow_angle` drives a rotation *and* two translations,
      the shape of `patellofemoral_r` (one rotation + two translations from
      `knee_angle_r_beta`) and of `walker_knee_r`. Keeping only the first axis
      leaves the child 5.4 cm out on Rajagopal even at the zero pose, because the
      dropped translations have non-zero constant terms there.

    * **A negative LinearFunction.** `shoulder_angle` drives its axis through
      `LinearFunction(-1, 0)`, exactly as `hip_l`'s adduction and rotation axes do
      -- the mirroring that makes a positive left-side coordinate move the left
      leg. Assuming +1 silently reverses the joint. It is invisible at the zero
      pose, so only the random-pose tests can catch it.

    Written as XML; see the note above on why the API cannot build a CustomJoint.
    """
    rot = " ".join(f"{v!r}" for v in ROTATED_FRAME_XYZ)
    xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
    <Model name="validation_custom_multiaxis">
        <gravity>0 -9.81 0</gravity>
        <BodySet>
            <objects>{_xml_body("upper", 4.0, (0.0, -0.15, 0.0), (0.05, 0.012, 0.05))}
                {_xml_body("lower", 2.5, (0.0, -0.20, 0.0), (0.03, 0.008, 0.03))}
                {_xml_body("tip", 0.5, (0.0, -0.05, 0.0), (0.002, 0.002, 0.002))}
            </objects>
        </BodySet>
        <JointSet>
            <objects>
                <CustomJoint name="shoulder">
                    <socket_parent_frame>ground_offset</socket_parent_frame>
                    <socket_child_frame>upper_offset</socket_child_frame>
                    <coordinates>{_xml_coordinate("shoulder_angle", -2.0, 2.0)}
                    </coordinates>
                    <frames>{_xml_frame("ground_offset", "/ground", ZERO, ZERO)}
                        {_xml_frame("upper_offset", "/bodyset/upper", (0.0, 0.15, 0.0), ZERO)}
                    </frames>
                    <SpatialTransform>{
        _xml_transform_axis(0, "shoulder_angle", (0, 0, 1), _xml_linear(-1.0, 0.0))}{
        _xml_transform_axis(1, None, (0, 1, 0), XML_UNUSED)}{
        _xml_transform_axis(2, None, (1, 0, 0), XML_UNUSED)}{
        _xml_transform_axis(3, None, (1, 0, 0), XML_UNUSED)}{
        _xml_transform_axis(4, None, (0, 1, 0), XML_UNUSED)}{
        _xml_transform_axis(5, None, (0, 0, 1), XML_UNUSED)}
                    </SpatialTransform>
                </CustomJoint>
                <CustomJoint name="elbow">
                    <socket_parent_frame>upper_offset</socket_parent_frame>
                    <socket_child_frame>lower_offset</socket_child_frame>
                    <coordinates>{_xml_coordinate("elbow_angle", -2.0, 2.0)}
                    </coordinates>
                    <frames>
                        <PhysicalOffsetFrame name="upper_offset">
                            <socket_parent>/bodyset/upper</socket_parent>
                            <translation>0.02 -0.35 0.01</translation>
                            <orientation>{rot}</orientation>
                        </PhysicalOffsetFrame>
                        <PhysicalOffsetFrame name="lower_offset">
                            <socket_parent>/bodyset/lower</socket_parent>
                            <translation>0.0 0.18 0.0</translation>
                            <orientation>{rot}</orientation>
                        </PhysicalOffsetFrame>
                    </frames>
                    <SpatialTransform>{
        _xml_transform_axis(0, "elbow_angle", (0, 0, 1), _xml_linear(1.0, 0.0))}{
        _xml_transform_axis(1, None, (0, 1, 0), XML_UNUSED)}{
        _xml_transform_axis(2, None, (1, 0, 0), XML_UNUSED)}{
        _xml_transform_axis(3, "elbow_angle", (1, 0, 0), _collinear_spline(*SPLINE_TX))}{
        _xml_transform_axis(4, "elbow_angle", (0, 1, 0), _collinear_spline(*SPLINE_TY))}{
        _xml_transform_axis(5, None, (0, 0, 1), XML_UNUSED)}
                    </SpatialTransform>
                </CustomJoint>
                <PinJoint name="tip_joint">
                    <socket_parent_frame>lower_offset</socket_parent_frame>
                    <socket_child_frame>tip_offset</socket_child_frame>
                    <coordinates>{_xml_coordinate("tip_angle", -2.0, 2.0)}
                    </coordinates>
                    <frames>{_xml_frame("lower_offset", "/bodyset/lower", (0.01, -0.30, -0.02), ZERO)}
                        {_xml_frame("tip_offset", "/bodyset/tip", ZERO, ZERO)}
                    </frames>
                </PinJoint>
            </objects>
        </JointSet>
    </Model>
</OpenSimDocument>
"""
    with open(path, "w") as handle:
        handle.write(xml)
    return str(path)


def opensim_state(osim_path, coord_values, speeds=None):
    """Load `osim_path`, set coordinates (and optionally speeds), realize, return
    (model, state)."""
    om = opensim.Model(osim_path)
    state = om.initSystem()
    cs = om.getCoordinateSet()
    for name, value in coord_values.items():
        cs.get(name).setValue(state, float(value), False)
    if speeds:
        for name, value in speeds.items():
            cs.get(name).setSpeedValue(state, float(value))
    om.assemble(state)
    om.realizeVelocity(state)
    return om, state


def opensim_body_positions(om, state):
    """Ground position of each body's *joint child frame*.

    Not `Body.getPositionInGround`, which returns the body origin: biosym relocates
    every body's origin onto its parent joint's child frame
    (`OsimParser.convert_body_frame`), so the joint child frame is the point its FK
    actually reports. Comparing against the body origin instead is off by exactly
    `child_offset` and tests nothing useful.
    """
    joints = om.getJointSet()
    out = {}
    for i in range(joints.getSize()):
        joint = joints.get(i)
        child = joint.getChildFrame()
        # The child frame is a PhysicalOffsetFrame on the body; its base frame is
        # the body itself.
        body_name = child.findBaseFrame().getName()
        p = child.getTransformInGround(state).p()
        out[body_name] = np.array([p.get(0), p.get(1), p.get(2)])
    return out


def coord_map(model, q):
    """biosym coordinate values -> {opensim coordinate name: value}."""
    return {
        name[2:] if name.startswith("q_") else name: float(value)
        for name, value in zip(model.coordinates.names, np.asarray(q))
    }
