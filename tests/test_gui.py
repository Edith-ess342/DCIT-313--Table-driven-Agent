"""
Tests for gui.py (the live VIEW). They drive the real window, hidden, without user input.

Skipped when tkinter is not installed or there is no screen to open a window on.

Run from the project root:  python -m unittest discover tests
"""

import unittest

try:
    import tkinter as tk

    import gui
except ImportError:  # Python without tkinter
    tk = None

from agent import TableDrivenAgent
from experiments import load_tables
from home_env import HomeEnergyEnvironment
from simulation import run_episode


@unittest.skipIf(tk is None, "tkinter is not installed")
class TestDashboard(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"no display: {error}")
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.dashboard = gui.Dashboard(self.root)

    def play(self) -> dict:
        """Press Step until the episode ends and return the totals."""
        while not self.dashboard.env.done:
            self.dashboard.step()
        return self.dashboard.env.performance()

    def test_gives_the_same_result_as_the_simulation(self):
        for name, table in load_tables().items():
            with self.subTest(table=name):
                self.dashboard.table_name.set(name)
                self.dashboard.reset()
                expected = run_episode(HomeEnergyEnvironment(), TableDrivenAgent(table))
                self.assertEqual(self.play()["score"], expected["score"])

    def test_every_break_it_switch_hurts_the_agent(self):
        normal = self.play()
        for switch in ("delete_rows", "stuck_sensor", "randomness"):
            with self.subTest(switch=switch):
                getattr(self.dashboard, switch).set(True)
                self.dashboard.reset()
                broken = self.play()
                self.assertGreater(broken["blackout_hours"], normal["blackout_hours"])
                self.assertLess(broken["score"], normal["score"])
                getattr(self.dashboard, switch).set(False)

    def test_panel_shows_the_faulty_sensor_not_the_truth(self):
        self.dashboard.stuck_sensor.set(True)
        self.dashboard.start_hour.set("19")
        self.dashboard.reset()
        self.dashboard.step()
        self.assertEqual(self.dashboard.values["Grid"].cget("text"), "ON")
        self.assertEqual(self.dashboard.last_step.record.grid.name, "OUTAGE")

    def test_start_pause_and_reset(self):
        self.dashboard.start()
        self.assertEqual(self.dashboard.env.step_count, 1)  # the first hour plays immediately
        self.assertTrue(self.dashboard.running)
        self.dashboard.pause()
        self.assertFalse(self.dashboard.running)
        self.assertIsNone(self.dashboard._next_step_id)
        self.dashboard.reset()
        self.assertEqual(self.dashboard.env.step_count, 0)

    def test_step_after_the_end_does_nothing(self):
        self.play()
        self.dashboard.step()
        self.assertEqual(self.dashboard.env.step_count, 48)


if __name__ == "__main__":
    unittest.main()
