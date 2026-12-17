"""
Tests for simulation.py (the MAIN LOOP) and the `demo` command that uses it.

Run from the project root:  python -m unittest discover tests
"""

import contextlib
import io
import unittest

import main
from agent import GridOnlyAgent, IdleAgent, RandomAgent, TableDrivenAgent
from home_env import HomeEnergyEnvironment
from simulation import RESULT_METRICS, run_episode
from table_generator import rule_based_table


class TestRunEpisode(unittest.TestCase):
    def test_full_episode_result(self):
        result = run_episode(HomeEnergyEnvironment(), TableDrivenAgent(rule_based_table()))
        expected = set(RESULT_METRICS) | {"table_misses", "action_counts", "trace"}
        self.assertEqual(set(result), expected)
        self.assertEqual(len(result["trace"]), 48)
        self.assertEqual(sum(result["action_counts"].values()), 48)
        self.assertEqual(result["table_misses"], 0)

    def test_agent_does_what_its_table_says(self):
        table = rule_based_table()
        for step in run_episode(HomeEnergyEnvironment(), TableDrivenAgent(table))["trace"]:
            self.assertEqual(step.record.action, table[step.percept])

    def test_max_steps(self):
        self.assertEqual(len(run_episode(HomeEnergyEnvironment(), IdleAgent(), 5)["trace"]), 5)
        self.assertEqual(len(run_episode(HomeEnergyEnvironment(), IdleAgent(), 999)["trace"]), 48)

    def test_same_run_twice_is_identical(self):
        env = HomeEnergyEnvironment(cloud_prob=0.3, random_outage_prob=0.2, seed=3)
        agent = TableDrivenAgent(rule_based_table())
        self.assertEqual(run_episode(env, agent), run_episode(env, agent))

    def test_misses_are_counted_per_episode(self):
        agent = TableDrivenAgent({})  # an empty table misses every hour
        env = HomeEnergyEnvironment()
        self.assertEqual(run_episode(env, agent)["table_misses"], 48)
        self.assertEqual(run_episode(env, agent)["table_misses"], 48)

    def test_empty_table_behaves_like_grid_only(self):
        empty = run_episode(HomeEnergyEnvironment(), TableDrivenAgent({}))
        grid_only = run_episode(HomeEnergyEnvironment(), GridOnlyAgent())
        self.assertEqual(empty["score"], grid_only["score"])

    def test_verbose_prints_one_line_per_hour(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run_episode(HomeEnergyEnvironment(start_hour=19), IdleAgent(), 2, verbose=True)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("Day 1 19:00", lines[0])
        self.assertIn("-> IDLE", lines[0])
        self.assertIn("BLACKOUT", lines[0])


class TestRuleBasedAgentGoal(unittest.TestCase):
    """The design goal from BUILD_PHASES.md: no blackouts and money saved in the default world."""

    def test_no_blackouts_and_saves_money(self):
        result = run_episode(HomeEnergyEnvironment(), TableDrivenAgent(rule_based_table()))
        self.assertEqual(result["blackout_hours"], 0)
        self.assertGreater(result["money_saved"], 0)

    def test_beats_the_baselines(self):
        score = run_episode(HomeEnergyEnvironment(), TableDrivenAgent(rule_based_table()))["score"]
        for agent in (GridOnlyAgent(), IdleAgent(), RandomAgent(seed=0)):
            with self.subTest(agent=type(agent).__name__):
                self.assertGreater(score, run_episode(HomeEnergyEnvironment(), agent)["score"])


class TestDemoCommand(unittest.TestCase):
    def test_demo_prints_trace_and_summary(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main.main(["demo", "--table", "rule_based", "--start-hour", "0"])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().count("Day "), 48)
        self.assertIn("blackout hours", out.getvalue())


if __name__ == "__main__":
    unittest.main()
