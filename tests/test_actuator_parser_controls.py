"""OpenSim coordinate actuators keep their control bounds and optimal force apart: u in +/-5 and torque = 10 u."""
import pytest

from biosym.model.actuators import actuator_parser as ap


def test_osim_coordinate_actuator_keeps_control_bounds_and_gain():
    force = {"name": "arm_flex_r_act", "parameters": {"coordinate": "arm_flex_r", "optimal_force": "10",
                                                      "min_control": "-5", "max_control": "5"}}
    out = ap._read_osim_coordinate(force)
    assert (out["min"], out["max"], out["optimal_force"]) == (-5.0, 5.0, 10.0)


def test_osim_infinite_control_bounds_fall_back_to_unit_range():
    force = {"name": "a", "parameters": {"coordinate": "q", "optimal_force": "100",
                                         "min_control": "-inf", "max_control": "inf"}}
    out = ap._read_osim_coordinate(force)
    assert (out["min"], out["max"], out["optimal_force"]) == (-1.0, 1.0, 100.0)


def test_mujoco_motor_gear_is_the_gain_of_the_control_range():
    import xml.etree.ElementTree as ET
    el = ET.fromstring('<motor name="m" joint="j" gear="50" ctrlrange="-1 2"/>')
    out = ap._read_xml_coordinate(el)
    assert (out["min"], out["max"], out["optimal_force"]) == (-1.0, 2.0, 50.0)
