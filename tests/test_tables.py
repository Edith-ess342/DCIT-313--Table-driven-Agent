"""
Tests for table_generator.py - the three ways of building the agent's LOOKUP TABLE.

Checks: the state space has 180 unique states, both generated tables cover every state with a
valid action, outage states never pick SELL_TO_GRID or CHARGE_FROM_GRID, the hand-written
mini table is complete, individual rules fire as documented, the offline search behaves sensibly
and deterministically, and JSON save/load is a perfect round trip.

Run from the project root:  python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path

import table_generator as tg
from home_env import ACTIONS, Battery, Demand, Grid, HomeConfig, Solar

FORBIDDEN_IN_OUTAGE = {"SELL_TO_GRID", "CHARGE_FROM_GRID"}


def sunny_config() -> HomeConfig:
    """A config where STRONG sun (3 units) exceeds MEDIUM demand, so solar surplus exists."""
    return HomeConfig(solar_units={Solar.NONE: 0, Solar.WEAK: 1, Solar.STRONG: 3})


class TestStateSpace(unittest.TestCase):
    def test_180_unique_states(self):
        states = tg.all_states()
        self.assertEqual(len(states), 180)
        self.assertEqual(len(set(states)), 180)

    def test_states_use_sensor_names_in_percept_order(self):
        for state in tg.all_states():
            self.assertEqual(len(state), 5)
            for name, sensor in zip(state, tg.SENSORS):
                self.assertIn(name, sensor.__members__)


class TestGeneratedTables(unittest.TestCase):
    """Properties every full table must have. The search table is built once (it takes seconds)."""

    @classmethod
    def setUpClass(cls):
        cls.tables = {
            "rule_based": tg.rule_based_table(),
            "offline_search": tg.offline_search_table(depth=3),
        }

    def test_exactly_180_keys_matching_all_states(self):
        for name, table in self.tables.items():
            with self.subTest(table=name):
                self.assertEqual(len(table), 180)
                self.assertEqual(set(table), set(tg.all_states()))

    def test_values_are_valid_actions(self):
        for name, table in self.tables.items():
            with self.subTest(table=name):
                self.assertTrue(set(table.values()) <= set(ACTIONS))

    def test_outage_states_never_sell_or_charge_from_grid(self):
        for name, table in self.tables.items():
            for state, action in table.items():
                if state[4] == "OUTAGE":
                    with self.subTest(table=name, state=state):
                        self.assertNotIn(action, FORBIDDEN_IN_OUTAGE)

    def test_search_uses_battery_in_outage_when_it_can(self):
        # Only states with a shortfall: if the sun already covers demand, the battery has
        # nothing to do and any no-op action is equally good.
        cfg = HomeConfig()
        table = self.tables["offline_search"]
        for state, action in table.items():
            battery, solar, demand, _, grid = state
            shortfall = cfg.demand_units[Demand[demand]] > cfg.solar_units[Solar[solar]]
            if grid == "OUTAGE" and battery != "EMPTY" and shortfall:
                with self.subTest(state=state):
                    self.assertEqual(action, "POWER_HOME_FROM_BATTERY")

    def test_saved_json_files_are_up_to_date(self):
        # Catches changing HomeConfig or the rules without re-running generate-tables.
        for name, table in self.tables.items():
            with self.subTest(table=name):
                saved = tg.load_table(Path(__file__).parent.parent / "tables" / f"{name}.json")
                self.assertEqual(saved, table, "run: python main.py generate-tables")

    def test_search_is_deterministic(self):
        self.assertEqual(self.tables["offline_search"], tg.offline_search_table(depth=3))


class TestManualTable(unittest.TestCase):
    def test_ten_rows_covering_mini_world(self):
        table = tg.manual_table()
        self.assertEqual(len(table), 10)
        expected = {(b.name, g.name) for b in Battery for g in Grid}
        self.assertEqual(set(table), expected)
        self.assertTrue(set(table.values()) <= set(ACTIONS))

    def test_outage_rows_never_sell_or_charge_from_grid(self):
        for (battery, grid), action in tg.manual_table().items():
            if grid == "OUTAGE":
                self.assertNotIn(action, FORBIDDEN_IN_OUTAGE)


class TestRules(unittest.TestCase):
    """Each priority rule fires for a state designed to trigger it."""

    def test_outage_rule_has_top_priority(self):
        self.assertEqual(
            tg.choose_action_by_rules(("FULL", "STRONG", "LOW", "PEAK", "OUTAGE"), sunny_config()),
            "POWER_HOME_FROM_BATTERY",
        )

    def test_store_solar_surplus(self):
        self.assertEqual(
            tg.choose_action_by_rules(("HALF", "STRONG", "MEDIUM", "OFF_PEAK", "ON"), sunny_config()),
            "CHARGE_FROM_SOLAR",
        )

    def test_sell_when_full_sunny_and_peak(self):
        self.assertEqual(
            tg.choose_action_by_rules(("FULL", "STRONG", "MEDIUM", "PEAK", "ON"), sunny_config()),
            "SELL_TO_GRID",
        )

    def test_use_battery_at_peak_only_when_full(self):
        self.assertEqual(
            tg.choose_action_by_rules(("FULL", "NONE", "HIGH", "PEAK", "ON")),
            "POWER_HOME_FROM_BATTERY",
        )
        # Below FULL the charge is kept as a reserve for an outage.
        self.assertEqual(
            tg.choose_action_by_rules(("HIGH", "NONE", "HIGH", "PEAK", "ON")), "BUY_FROM_GRID"
        )

    def test_peak_threshold_comes_from_config(self):
        self.assertEqual(
            tg.choose_action_by_rules(
                ("HALF", "NONE", "HIGH", "PEAK", "ON"), HomeConfig(peak_use_min_level=Battery.HALF)
            ),
            "POWER_HOME_FROM_BATTERY",
        )

    def test_charge_from_grid_when_cheap_and_low(self):
        for battery in ("EMPTY", "LOW"):
            self.assertEqual(
                tg.choose_action_by_rules((battery, "NONE", "LOW", "OFF_PEAK", "ON")),
                "CHARGE_FROM_GRID",
            )

    def test_default_buy_from_grid(self):
        self.assertEqual(
            tg.choose_action_by_rules(("HALF", "NONE", "LOW", "OFF_PEAK", "ON")), "BUY_FROM_GRID"
        )
        # PEAK with a LOW battery: too little stored to use, too expensive to charge.
        self.assertEqual(
            tg.choose_action_by_rules(("LOW", "NONE", "HIGH", "PEAK", "ON")), "BUY_FROM_GRID"
        )

    def test_surplus_depends_on_config(self):
        state = ("HALF", "STRONG", "MEDIUM", "OFF_PEAK", "ON")
        weak_sun = HomeConfig(solar_units={Solar.NONE: 0, Solar.WEAK: 1, Solar.STRONG: 2})
        self.assertFalse(tg.has_solar_surplus(state, weak_sun))  # 2 units vs 2 units
        self.assertTrue(tg.has_solar_surplus(state, sunny_config()))  # 3 units vs 2 units


class TestOfflineSearch(unittest.TestCase):
    def test_depth_must_be_positive(self):
        with self.assertRaises(ValueError):
            tg.best_first_action(("HALF", "NONE", "LOW", "OFF_PEAK", "ON"), depth=0)

    def test_uses_battery_at_peak(self):
        # Peak price 3 vs wear 0.2: discharging is clearly worth it.
        self.assertEqual(
            tg.best_first_action(("FULL", "NONE", "HIGH", "PEAK", "ON")), "POWER_HOME_FROM_BATTERY"
        )

    def test_stores_solar_surplus_when_it_pays_off_within_horizon(self):
        # With 3-unit sun and a full horizon of selling opportunities, never waste the sun.
        action = tg.best_first_action(("HALF", "STRONG", "LOW", "PEAK", "ON"), config=sunny_config())
        self.assertIn(action, {"CHARGE_FROM_SOLAR", "SELL_TO_GRID"})

    def test_hopeless_state_falls_back_to_default(self):
        # Outage, empty battery, no sun: every action gives the same blackout -> tie -> default.
        self.assertEqual(
            tg.best_first_action(("EMPTY", "NONE", "HIGH", "PEAK", "OUTAGE")), "BUY_FROM_GRID"
        )


class TestPersistence(unittest.TestCase):
    def test_round_trip_is_identical(self):
        tables = {
            "manual": tg.manual_table(),
            "rule_based": tg.rule_based_table(),
            "search_depth1": tg.offline_search_table(depth=1),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, table in tables.items():
                with self.subTest(table=name):
                    path = Path(tmp) / f"{name}.json"
                    tg.save_table(table, path)
                    self.assertEqual(tg.load_table(path), table)

    def test_json_keys_use_separator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.json"
            tg.save_table({("HALF", "NONE", "LOW", "OFF_PEAK", "ON"): "IDLE"}, path)
            self.assertIn('"HALF|NONE|LOW|OFF_PEAK|ON": "IDLE"', path.read_text(encoding="utf-8"))

    def test_timed_returns_result_and_duration(self):
        result, seconds = tg.timed(lambda: 42)
        self.assertEqual(result, 42)
        self.assertGreaterEqual(seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
