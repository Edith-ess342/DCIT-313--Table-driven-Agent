"""
Tests for agent.py - the AGENT PROGRAM.

Checks the interface fixed by the project spec, the table lookup, the safe default for missing
states, and the three baseline agents.

Run from the project root:  python -m unittest discover tests
"""

import inspect
import unittest

from agent import DEFAULT_ACTION, GridOnlyAgent, IdleAgent, RandomAgent, TableDrivenAgent
from home_env import ACTIONS, HomeEnergyEnvironment

STATE = ("HALF", "NONE", "LOW", "OFF_PEAK", "ON")
OTHER_STATE = ("FULL", "NONE", "LOW", "SUPER_PEAK", "ON")  # SUPER_PEAK does not exist in any table


class TestSpecInterface(unittest.TestCase):
    def test_exact_method_names_and_parameters(self):
        expected = {
            "__init__": ["self", "lookup_table"],
            "perceive": ["self", "percept"],
            "decide_action": ["self"],
            "execute_action": ["self", "action"],
        }
        for name, parameters in expected.items():
            with self.subTest(method=name):
                method = getattr(TableDrivenAgent, name)
                self.assertEqual(list(inspect.signature(method).parameters), parameters)


class TestTableDrivenAgent(unittest.TestCase):
    def test_returns_the_action_stored_in_the_table(self):
        agent = TableDrivenAgent({STATE: "CHARGE_FROM_GRID"})
        agent.perceive(STATE)
        self.assertEqual(agent.decide_action(), "CHARGE_FROM_GRID")
        self.assertEqual((agent.lookups, agent.table_misses), (1, 0))

    def test_missing_state_uses_default_and_counts_a_miss(self):
        agent = TableDrivenAgent({STATE: "IDLE"})
        agent.perceive(OTHER_STATE)
        self.assertEqual(agent.decide_action(), DEFAULT_ACTION)
        self.assertEqual(DEFAULT_ACTION, "BUY_FROM_GRID")
        self.assertEqual((agent.lookups, agent.table_misses), (1, 1))

    def test_remembers_percepts(self):
        agent = TableDrivenAgent({})
        agent.perceive(list(STATE))  # a list is accepted and stored as a tuple
        agent.perceive(OTHER_STATE)
        self.assertEqual(agent.percept_history, [STATE, OTHER_STATE])
        self.assertEqual(agent.current_state, OTHER_STATE)

    def test_agent_has_its_own_copy_of_the_table(self):
        table = {STATE: "IDLE"}
        agent = TableDrivenAgent(table)
        agent.lookup_table.clear()
        self.assertEqual(table, {STATE: "IDLE"})

    def test_execute_action_changes_the_environment(self):
        env = HomeEnergyEnvironment()
        agent = TableDrivenAgent({})
        agent.connect(env)
        record = agent.execute_action("IDLE")
        self.assertEqual(record.action, "IDLE")
        self.assertEqual(env.step_count, 1)

    def test_wrong_call_order_gives_a_clear_error(self):
        agent = TableDrivenAgent({})
        with self.assertRaises(RuntimeError):
            agent.decide_action()
        with self.assertRaises(RuntimeError):
            agent.execute_action("IDLE")


class TestBaselines(unittest.TestCase):
    def test_constant_agents(self):
        for agent, action in ((GridOnlyAgent(), "BUY_FROM_GRID"), (IdleAgent(), "IDLE")):
            with self.subTest(agent=type(agent).__name__):
                agent.perceive(STATE)
                self.assertEqual(agent.decide_action(), action)
                self.assertEqual(agent.table_misses, 0)

    def test_random_agent_is_valid_and_reproducible(self):
        first, second, other = RandomAgent(seed=5), RandomAgent(seed=5), RandomAgent(seed=6)
        a = [first.decide_action() for _ in range(50)]
        b = [second.decide_action() for _ in range(50)]
        c = [other.decide_action() for _ in range(50)]
        self.assertTrue(set(a) <= set(ACTIONS))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
