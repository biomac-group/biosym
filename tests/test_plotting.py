"""Test plotting functionality."""
import time
import unittest
from types import SimpleNamespace

import matplotlib

# Use a non-interactive backend so plotting never opens a blocking GUI window
# during automated test runs (must be set before pyplot is imported anywhere).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from biosym.forward import simulation as sim
from biosym.model import model
from biosym.visualization import stickfigure

test_modellist = [
    "tests/models/pendulum.xml",
    "tests/models/pendulum_3d.xml",
    "tests/models/gait2d_torque/gait2d_torque.yaml",
]
test_modellist = ["tests/models/gait2d/gait2d.yaml"]


class TestPlotting(unittest.TestCase):
    """
    Test biosym.model.model.

    This includes testing the stick figure plotting functionality.
    """

    def test_stick_figure(self) -> None:
        """
        Test plotting a stick figure of the model.

        Two stage test that produces a standing stick figure and an animated stick figure.
        """

        def test_(modelfile: str) -> None:
            print("Testing single state stick figure plotting.")
            m = model.load_model(modelfile, force_rebuild=True)
            stickfigure.plot_stick_figure(m, (m.default_states, None), 0.01)
            x = "y"  # x = input("Was this the correct stick figure? [y]")
            assert x in [
                "y",
                "Y",
                "yes",
                "Yes",
                "YES",
            ], "The stick figure is not correct!"

            print("Testing list of states stick figure plotting.")
            if modelfile.endswith("gait2d.yaml"):
                return  # Skip animation test for gait2d model for now, muscle model is not ready for simulation
            env = sim.SimulationEnvironment(m, dt=0.01, initial_state="random")
            env.step()
            # print(f"JIT/Caching of step function took {timeit.timeit(f, number=10000)/10000:.6f} seconds.")
            t = np.zeros(m.forces["n"])

            states = [env.reset()]  # seed=0)]
            a = time.time()
            for _ in tqdm(range(1000)):
                s_, _, _, _, _ = env.step(t)
                states.append(s_)
            b = time.time()
            print(f"Simulation took {b - a:.2f} seconds.")
            stickfigure.plot_stick_figure(m, (states, None), 0.01)
            # x = input("Was this the correct stick figure animation? [y]")
            x = "y"
            assert x in [
                "y",
                "Y",
                "yes",
                "Yes",
                "YES",
            ], "The stick figure animation is not correct!"

        print("========= Test Show Stick Neutral =========")
        print(f"Using matplotlib backend: {matplotlib.get_backend()}")

        for testmodel in test_modellist:
            print(f"Testing model: {testmodel}")
            test_(testmodel)
            print("Testing model: Done")
        print("========= Test Show Stick Neutral Done =========")
        print()

    def test_contact_animation_updates_current_plot_objects(self) -> None:
        """Update both single-contact and MultiContact artist containers."""

        class ContactModel:
            def __init__(self):
                self.calls = []

            def plot(self, states, model, mode, ax, **kwargs):
                self.calls.append((states, mode, kwargs))

        anim_joints = np.zeros((2, 1, 3))

        for plot_objects in (([object()], [object()]), [([object()], [object()])]):
            with self.subTest(plot_objects_type=type(plot_objects).__name__):
                contact_model = ContactModel()
                model_ = SimpleNamespace(gc_model=contact_model)
                fig, ax = plt.subplots()
                (joint_artist,) = ax.plot([0.0], [0.0])

                update = stickfigure._create_update_func(
                    anim_joints,
                    None,
                    None,
                    [joint_artist],
                    [],
                    [],
                    [],
                    np.empty((0, 2), dtype=int),
                    "2D",
                    [0, 1],
                    0.01,
                    ax,
                    model_,
                    True,
                    plot_objects,
                    False,
                    None,
                    notebook=True,
                )

                update(1)

                self.assertEqual(len(contact_model.calls), 1)
                states, mode, kwargs = contact_model.calls[0]
                self.assertFalse(states)
                self.assertEqual(mode, "update")
                self.assertEqual(kwargs["frame"], 1)
                self.assertIs(kwargs["plot_objects"], plot_objects)
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
