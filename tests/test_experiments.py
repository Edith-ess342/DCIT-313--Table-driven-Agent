"""
Tests for experiments.py (the EVALUATION) and the forecast-aware planner it uses.

A small Settings object keeps the smoke test fast; `python main.py experiments` runs the full size.

Run from the project root:  python -m unittest discover tests
"""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import experiments as ex
from agent import ForecastPlanningAgent, TableDrivenAgent
from home_env import HomeEnergyEnvironment
from simulation import run_episode

SMALL = ex.Settings(
    start_hours=(0, 19),
    start_levels=("HALF",),
    removal_percents=(0, 90),
    removal_seeds=(0,),
    noise_levels=(0.0, 0.5),
    noise_seeds=(0, 1),
    measured_houses=1,
)


class TestExperimentData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = ex.load_tables()

    def test_every_state_is_covered(self):
        for name, table in self.tables.items():
            self.assertEqual(ex.coverage(table), 180, name)

    def test_remove_rows(self):
        table = self.tables["rule_based"]
        half, most = ex.remove_rows(table, 50, seed=1), ex.remove_rows(table, 90, seed=1)
        self.assertEqual((len(ex.remove_rows(table, 0, 1)), len(half), len(most)), (180, 90, 18))
        self.assertTrue(set(most) <= set(half))  # removing more only removes additional rows
        self.assertEqual(half, ex.remove_rows(table, 50, seed=1))
        self.assertEqual(len(table), 180)  # the original is untouched

    def test_unseen_tariff_causes_misses(self):
        rows = [r for r in ex.e4_unseen_value(self.tables) if r["agent"] == "rule_based"]
        self.assertEqual([r["table_misses"] for r in rows], [0, 0, 10])  # 5 peak hours x 2 days

    def test_state_space_sizes(self):
        rows = ex.e7_houses(SMALL)
        self.assertEqual([r["table_rows"] for r in rows], [180**h for h in range(1, 6)])
        self.assertEqual([r["joint_actions"] for r in rows], [6**h for h in range(1, 6)])

    def test_data_is_reproducible(self):
        self.assertEqual(ex.e6_randomness(self.tables, SMALL), ex.e6_randomness(self.tables, SMALL))


class TestPlanner(unittest.TestCase):
    def test_never_worse_than_the_rule_table(self):
        table = ex.load_tables()["rule_based"]
        for hour in (0, 12, 19):
            planner = run_episode(HomeEnergyEnvironment(start_hour=hour), ForecastPlanningAgent())
            rules = run_episode(HomeEnergyEnvironment(start_hour=hour), TableDrivenAgent(table))
            self.assertGreaterEqual(planner["score"], rules["score"])

    def test_planning_does_not_change_the_environment(self):
        env = HomeEnergyEnvironment()
        before = (env.percept(), env.battery_units, env.step_count)
        ForecastPlanningAgent().connect(env)
        self.assertEqual((env.percept(), env.battery_units, env.step_count), before)
        self.assertEqual(env.history, [])


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
class TestSmoke(unittest.TestCase):
    def test_run_all_writes_every_file(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            ex.run_all(SMALL, Path(tmp) / "results", Path(tmp) / "figures")
            self.assertEqual(len(list((Path(tmp) / "results").glob("*.csv"))), 12)
            self.assertTrue((Path(tmp) / "results" / "summary.json").exists())
            self.assertEqual(len(list((Path(tmp) / "figures").glob("*.png"))), 6)


if __name__ == "__main__":
    unittest.main()
