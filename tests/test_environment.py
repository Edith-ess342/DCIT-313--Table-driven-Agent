"""
Tests for home_env.py - the ENVIRONMENT of the agent architecture.

They check that the simulated world behaves exactly as PROJECT_PLAN.md section 1 describes:
each action's energy flows (normal hours and outages), battery limits, the hourly energy-balance
invariant, the clock-driven profiles and outage schedule, the performance measure, partial
observability, and seeded reproducibility.

Most action tests use a "flat" config (the same solar/demand/tariff all day) so that each test
controls the situation exactly and does not depend on the default daily profiles.

Run from the project root:  python -m unittest discover tests
"""

import random
import unittest

from home_env import (
    ACTIONS,
    Battery,
    Demand,
    Grid,
    HomeConfig,
    HomeEnergyEnvironment,
    HourRecord,
    Solar,
    Tariff,
    build_profile,
    scheduled_grid,
)

ALL_DAY_OUTAGE = ((0, 0, 24), (1, 0, 24))  # grid down for the whole 2-day episode
NO_OUTAGES: tuple = ()


def flat_config(solar: Solar, demand: Demand, tariff: Tariff = Tariff.OFF_PEAK) -> HomeConfig:
    """Build a HomeConfig whose solar, demand and tariff are constant all day.

    The energy units are pinned to small round numbers here, so these tests check the simulator's
    logic and keep working when the default HomeConfig is tuned.
    """
    return HomeConfig(
        solar_units={Solar.NONE: 0, Solar.WEAK: 1, Solar.STRONG: 2},
        demand_units={Demand.LOW: 1, Demand.MEDIUM: 2, Demand.HIGH: 3},
        units_per_battery_level=1,
        max_solar_charge_per_hour=1,
        grid_charge_per_hour=1,
        max_discharge_per_hour=2,
        battery_sell_per_hour=1,
        solar_profile=build_profile([(0, 24, solar)]),
        demand_profile=build_profile([(0, 24, demand)]),
        tariff_profile=build_profile([(0, 24, tariff)]),
    )


def one_hour(
    action: str,
    solar: Solar,
    demand: Demand,
    battery: str = "HALF",
    outage: bool = False,
    tariff: Tariff = Tariff.OFF_PEAK,
) -> HourRecord:
    """Run a single hour in a flat world and return its record."""
    env = HomeEnergyEnvironment(
        flat_config(solar, demand, tariff),
        start_battery=battery,
        outage_schedule=ALL_DAY_OUTAGE if outage else NO_OUTAGES,
    )
    return env.execute(action)


def assert_balanced(test: unittest.TestCase, r: HourRecord, capacity: int) -> None:
    """Check the three energy-balance equations and the battery limits for one hour."""
    test.assertEqual(
        r.demand_units, r.solar_to_home + r.battery_to_home + r.grid_to_home + r.unserved
    )
    test.assertEqual(r.solar_units, r.solar_to_home + r.solar_to_battery + r.solar_sold + r.solar_wasted)
    test.assertEqual(
        r.battery_after,
        r.battery_before + r.solar_to_battery + r.grid_to_battery - r.battery_to_home - r.battery_sold,
    )
    test.assertGreaterEqual(r.battery_after, 0)
    test.assertLessEqual(r.battery_after, capacity)
    # No flow may ever be negative.
    for name in (
        "solar_to_home", "solar_to_battery", "solar_sold", "solar_wasted", "battery_to_home",
        "battery_sold", "grid_to_home", "grid_to_battery", "unserved",
    ):
        test.assertGreaterEqual(getattr(r, name), 0, name)


class TestActionsNormalHours(unittest.TestCase):
    """Each action with the grid ON. Pinned units: STRONG=2 units, LOW=1, HIGH=3, HALF=2 units."""

    def test_charge_from_solar_stores_surplus(self):
        r = one_hour("CHARGE_FROM_SOLAR", Solar.STRONG, Demand.LOW)  # surplus 1
        self.assertEqual((r.solar_to_home, r.solar_to_battery, r.solar_wasted), (1, 1, 0))
        self.assertEqual((r.battery_before, r.battery_after), (2, 3))
        self.assertEqual(r.grid_bought, 0)

    def test_charge_from_solar_buys_deficit(self):
        r = one_hour("CHARGE_FROM_SOLAR", Solar.WEAK, Demand.HIGH)  # no surplus, deficit 2
        self.assertEqual(r.solar_to_battery, 0)
        self.assertEqual(r.grid_to_home, 2)
        self.assertEqual(r.battery_after, 2)

    def test_charge_from_grid(self):
        r = one_hour("CHARGE_FROM_GRID", Solar.NONE, Demand.MEDIUM)
        self.assertEqual(r.grid_to_battery, 1)
        self.assertEqual(r.grid_to_home, 2)
        self.assertEqual(r.battery_after, 3)
        self.assertEqual(r.cost, 3 * 1.0)  # 3 units at off-peak price

    def test_charge_from_grid_wastes_solar_surplus(self):
        r = one_hour("CHARGE_FROM_GRID", Solar.STRONG, Demand.LOW)
        self.assertEqual(r.solar_wasted, 1)

    def test_power_home_from_battery_capped_at_two_units(self):
        r = one_hour("POWER_HOME_FROM_BATTERY", Solar.NONE, Demand.HIGH)  # deficit 3
        self.assertEqual(r.battery_to_home, 2)
        self.assertEqual(r.grid_to_home, 1)  # remainder bought
        self.assertEqual(r.battery_after, 0)

    def test_power_home_from_battery_only_covers_deficit(self):
        r = one_hour("POWER_HOME_FROM_BATTERY", Solar.WEAK, Demand.MEDIUM)  # deficit 1
        self.assertEqual(r.battery_to_home, 1)
        self.assertEqual(r.battery_after, 1)
        self.assertEqual(r.grid_bought, 0)

    def test_buy_from_grid_leaves_battery_alone(self):
        r = one_hour("BUY_FROM_GRID", Solar.NONE, Demand.HIGH)
        self.assertEqual(r.grid_to_home, 3)
        self.assertEqual(r.battery_after, r.battery_before)

    def test_buy_from_grid_wastes_surplus(self):
        r = one_hour("BUY_FROM_GRID", Solar.STRONG, Demand.LOW)
        self.assertEqual(r.solar_wasted, 1)
        self.assertEqual(r.grid_bought, 0)

    def test_sell_to_grid(self):
        r = one_hour("SELL_TO_GRID", Solar.STRONG, Demand.LOW)
        self.assertEqual((r.battery_sold, r.solar_sold), (1, 1))
        self.assertEqual(r.battery_after, 1)
        self.assertEqual(r.revenue, 2 * 1.0)  # 2 units at feed-in price

    def test_idle(self):
        r = one_hour("IDLE", Solar.STRONG, Demand.LOW)
        self.assertEqual(r.solar_wasted, 1)
        self.assertEqual(r.battery_after, r.battery_before)
        r = one_hour("IDLE", Solar.NONE, Demand.MEDIUM)
        self.assertEqual(r.grid_to_home, 2)

    def test_peak_price_used(self):
        r = one_hour("BUY_FROM_GRID", Solar.NONE, Demand.MEDIUM, tariff=Tariff.PEAK)
        self.assertEqual(r.cost, 2 * 3.0)


class TestActionsDuringOutage(unittest.TestCase):
    """With the grid down, grid actions do nothing and uncovered demand is unserved."""

    def test_grid_actions_do_nothing(self):
        for action in ("CHARGE_FROM_GRID", "BUY_FROM_GRID", "SELL_TO_GRID"):
            with self.subTest(action=action):
                r = one_hour(action, Solar.NONE, Demand.MEDIUM, outage=True)
                self.assertEqual(r.grid_bought, 0)
                self.assertEqual(r.battery_after, r.battery_before)
                self.assertEqual(r.revenue, 0)
                self.assertEqual(r.unserved, 2)
                self.assertTrue(r.blackout)

    def test_sell_during_outage_wastes_surplus(self):
        r = one_hour("SELL_TO_GRID", Solar.STRONG, Demand.LOW, outage=True)
        self.assertEqual((r.solar_sold, r.battery_sold, r.solar_wasted), (0, 0, 1))

    def test_idle_and_charge_from_solar_leave_deficit_unserved(self):
        for action in ("IDLE", "CHARGE_FROM_SOLAR"):
            with self.subTest(action=action):
                r = one_hour(action, Solar.WEAK, Demand.HIGH, outage=True)
                self.assertEqual(r.unserved, 2)

    def test_charge_from_solar_still_works(self):
        r = one_hour("CHARGE_FROM_SOLAR", Solar.STRONG, Demand.LOW, outage=True)
        self.assertEqual(r.solar_to_battery, 1)
        self.assertEqual(r.unserved, 0)

    def test_battery_prevents_blackout(self):
        r = one_hour("POWER_HOME_FROM_BATTERY", Solar.NONE, Demand.MEDIUM, outage=True)
        self.assertEqual(r.battery_to_home, 2)
        self.assertEqual(r.unserved, 0)
        self.assertFalse(r.blackout)

    def test_battery_too_weak_for_high_demand(self):
        r = one_hour("POWER_HOME_FROM_BATTERY", Solar.NONE, Demand.HIGH, outage=True)
        self.assertEqual(r.unserved, 1)  # 3 needed, battery gives at most 2

    def test_empty_battery_during_outage(self):
        r = one_hour("POWER_HOME_FROM_BATTERY", Solar.NONE, Demand.LOW, battery="EMPTY", outage=True)
        self.assertEqual(r.unserved, 1)


class TestBatteryLimits(unittest.TestCase):
    """The battery can never go below EMPTY or above FULL."""

    def test_empty_battery_cannot_discharge_or_sell(self):
        r = one_hour("POWER_HOME_FROM_BATTERY", Solar.NONE, Demand.HIGH, battery="EMPTY")
        self.assertEqual((r.battery_to_home, r.battery_after, r.grid_to_home), (0, 0, 3))
        r = one_hour("SELL_TO_GRID", Solar.NONE, Demand.LOW, battery="EMPTY")
        self.assertEqual((r.battery_sold, r.battery_after), (0, 0))

    def test_full_battery_cannot_charge(self):
        r = one_hour("CHARGE_FROM_GRID", Solar.NONE, Demand.LOW, battery="FULL")
        self.assertEqual((r.grid_to_battery, r.battery_after), (0, 4))
        r = one_hour("CHARGE_FROM_SOLAR", Solar.STRONG, Demand.LOW, battery="FULL")
        self.assertEqual((r.solar_to_battery, r.solar_wasted, r.battery_after), (0, 1, 4))

    def test_repeated_actions_stay_within_limits(self):
        for action in ("CHARGE_FROM_GRID", "POWER_HOME_FROM_BATTERY", "SELL_TO_GRID"):
            with self.subTest(action=action):
                env = HomeEnergyEnvironment(outage_schedule=NO_OUTAGES)
                while not env.done:
                    env.execute(action)
                    self.assertIn(env.battery_level, list(Battery))
                expected_end = Battery.FULL if action == "CHARGE_FROM_GRID" else None
                if expected_end is not None:
                    self.assertEqual(env.battery_level, expected_end)


class TestEnergyBalance(unittest.TestCase):
    """demand = solar used + battery used + grid bought + unserved, every single hour."""

    def test_balance_holds_for_random_play_in_many_worlds(self):
        picker = random.Random(1234)  # seeded: the test itself must be reproducible
        capacity = HomeConfig().battery_capacity_units
        for start_hour in range(24):
            for battery in Battery:
                for cloud, outage in ((0.0, 0.0), (0.3, 0.3)):
                    env = HomeEnergyEnvironment(
                        start_hour=start_hour,
                        start_battery=battery,
                        cloud_prob=cloud,
                        random_outage_prob=outage,
                        seed=start_hour,
                    )
                    while not env.done:
                        record = env.execute(picker.choice(ACTIONS))
                        assert_balanced(self, record, capacity)

    def test_balance_holds_for_every_action_in_every_flat_world(self):
        capacity = flat_config(Solar.NONE, Demand.LOW).battery_capacity_units
        for action in ACTIONS:
            for solar in Solar:
                for demand in Demand:
                    for battery in Battery:
                        for outage in (False, True):
                            r = one_hour(action, solar, demand, battery.name, outage)
                            assert_balanced(self, r, capacity)


class TestClockAndSchedule(unittest.TestCase):
    """Exogenous sensors follow the hidden clock and the load-shedding schedule."""

    def test_default_profiles_match_plan(self):
        cfg = HomeConfig()
        expected_solar = ["NONE"] * 6 + ["WEAK"] * 3 + ["STRONG"] * 6 + ["WEAK"] * 3 + ["NONE"] * 6
        expected_demand = ["LOW"] * 6 + ["MEDIUM"] * 11 + ["HIGH"] * 5 + ["LOW"] * 2
        expected_tariff = ["OFF_PEAK"] * 17 + ["PEAK"] * 5 + ["OFF_PEAK"] * 2
        self.assertEqual([s.name for s in cfg.solar_profile], expected_solar)
        self.assertEqual([d.name for d in cfg.demand_profile], expected_demand)
        self.assertEqual([t.name for t in cfg.tariff_profile], expected_tariff)

    def test_percepts_follow_profiles_hour_by_hour(self):
        cfg = HomeConfig()
        env = HomeEnergyEnvironment(cfg, start_hour=0, outage_schedule=NO_OUTAGES)
        for step in range(cfg.episode_hours):
            hour = step % 24
            _, solar, demand, tariff, grid = env.percept()
            self.assertEqual(solar, cfg.solar_profile[hour].name)
            self.assertEqual(demand, cfg.demand_profile[hour].name)
            self.assertEqual(tariff, cfg.tariff_profile[hour].name)
            self.assertEqual(grid, "ON")
            env.execute("IDLE")

    def test_default_outage_schedule(self):
        env = HomeEnergyEnvironment(start_hour=0)
        outage_steps = []
        while not env.done:
            if env.percept()[4] == "OUTAGE":
                outage_steps.append(env.step_count)
            env.execute("IDLE")
        # Day 1 19:00 and 20:00, day 2 05:00 and 06:00 (= absolute hours 29, 30).
        self.assertEqual(outage_steps, [19, 20, 29, 30])

    def test_scheduled_grid_helper(self):
        schedule = ((0, 19, 21),)
        self.assertEqual(scheduled_grid(schedule, 0, 19), Grid.OUTAGE)
        self.assertEqual(scheduled_grid(schedule, 0, 21), Grid.ON)  # end hour is exclusive
        self.assertEqual(scheduled_grid(schedule, 1, 19), Grid.ON)  # other day

    def test_start_hour_shifts_clock(self):
        env = HomeEnergyEnvironment(start_hour=22)
        self.assertEqual((env.day, env.hour_of_day), (0, 22))
        env.execute("IDLE")
        env.execute("IDLE")
        self.assertEqual((env.day, env.hour_of_day), (1, 0))

    def test_episode_length_and_end(self):
        env = HomeEnergyEnvironment()
        for _ in range(48):
            env.execute("IDLE")
        self.assertTrue(env.done)
        with self.assertRaises(RuntimeError):
            env.execute("IDLE")


class TestPerformance(unittest.TestCase):
    """performance() reports the measure defined in the plan."""

    EXPECTED_KEYS = {
        "hours", "total_demand", "grid_bought_units", "grid_sold_units", "grid_cost",
        "baseline_cost", "money_saved", "unserved_units", "blackout_hours", "wear",
        "self_sufficiency_percent", "score",
    }

    def test_fields_present(self):
        env = HomeEnergyEnvironment()
        self.assertEqual(set(env.performance()), self.EXPECTED_KEYS)
        self.assertEqual(env.performance()["hours"], 0)

    def test_grid_only_house_saves_nothing(self):
        env = HomeEnergyEnvironment(flat_config(Solar.NONE, Demand.MEDIUM), outage_schedule=NO_OUTAGES)
        while not env.done:
            env.execute("BUY_FROM_GRID")
        perf = env.performance()
        self.assertEqual(perf["grid_cost"], 96.0)  # 48 h * 2 units * price 1
        self.assertEqual(perf["money_saved"], 0.0)
        self.assertEqual(perf["score"], 0.0)
        self.assertEqual(perf["self_sufficiency_percent"], 0.0)

    def test_score_combines_savings_penalty_and_wear(self):
        cfg = flat_config(Solar.NONE, Demand.HIGH)
        env = HomeEnergyEnvironment(cfg, start_battery="FULL", outage_schedule=ALL_DAY_OUTAGE)
        env.execute("POWER_HOME_FROM_BATTERY")  # battery gives 2, 1 unserved
        perf = env.performance()
        self.assertEqual(perf["unserved_units"], 1)
        self.assertEqual(perf["blackout_hours"], 1)
        self.assertAlmostEqual(perf["wear"], 2 * cfg.wear_cost_per_unit)
        self.assertEqual(perf["baseline_cost"], 0.0)  # baseline house can't buy in an outage either
        expected = perf["money_saved"] - cfg.blackout_penalty * 1 - perf["wear"]
        self.assertAlmostEqual(perf["score"], expected)
        self.assertAlmostEqual(perf["self_sufficiency_percent"], 100 * 2 / 3, places=2)

    def test_selling_reduces_grid_cost(self):
        env = HomeEnergyEnvironment(
            flat_config(Solar.STRONG, Demand.LOW), start_battery="FULL", outage_schedule=NO_OUTAGES
        )
        env.execute("SELL_TO_GRID")  # sells 1 solar + 1 battery unit, buys nothing
        perf = env.performance()
        self.assertEqual(perf["grid_cost"], -2.0)
        self.assertEqual(perf["money_saved"], 1.0 + 2.0)  # baseline 1 unit at price 1, minus -2


class TestObservabilityAndRandomness(unittest.TestCase):
    """Partial observability and seeded non-determinism."""

    def test_stuck_grid_sensor_hides_outage(self):
        env = HomeEnergyEnvironment(
            flat_config(Solar.NONE, Demand.LOW),
            outage_schedule=ALL_DAY_OUTAGE,
            observability="stuck_grid_sensor",
        )
        self.assertEqual(env.percept()[4], "ON")  # sensor lies...
        self.assertEqual(env.grid, Grid.OUTAGE)  # ...the world is really down
        record = env.execute("BUY_FROM_GRID")
        self.assertEqual(record.unserved, 1)  # so trusting the sensor causes a blackout

    def _trace(self, **kwargs) -> list:
        env = HomeEnergyEnvironment(**kwargs)
        trace = []
        while not env.done:
            trace.append(env.percept())
            env.execute("IDLE")
        return trace

    def test_same_seed_same_episode(self):
        a = self._trace(cloud_prob=0.3, random_outage_prob=0.2, seed=42)
        b = self._trace(cloud_prob=0.3, random_outage_prob=0.2, seed=42)
        self.assertEqual(a, b)

    def test_different_seeds_differ(self):
        a = self._trace(cloud_prob=0.5, random_outage_prob=0.5, seed=1)
        b = self._trace(cloud_prob=0.5, random_outage_prob=0.5, seed=2)
        self.assertNotEqual(a, b)

    def test_default_run_is_deterministic_whatever_the_seed(self):
        self.assertEqual(self._trace(seed=1), self._trace(seed=999))

    def test_reset_reproduces_episode(self):
        env = HomeEnergyEnvironment(cloud_prob=0.4, random_outage_prob=0.3, seed=7)
        first = [env.execute("IDLE") for _ in range(48)]
        env.reset()
        second = [env.execute("IDLE") for _ in range(48)]
        self.assertEqual(first, second)

    def test_randomness_actually_changes_the_world(self):
        env = HomeEnergyEnvironment(cloud_prob=1.0, outage_schedule=NO_OUTAGES, start_hour=10)
        self.assertEqual(env.percept()[1], "WEAK")  # STRONG dimmed by a certain cloud
        env = HomeEnergyEnvironment(random_outage_prob=1.0, outage_schedule=NO_OUTAGES)
        self.assertEqual(env.percept()[4], "OUTAGE")


class TestValidationAndPercept(unittest.TestCase):
    """Bad input fails loudly; the percept has the agreed shape."""

    def test_invalid_action_raises(self):
        env = HomeEnergyEnvironment()
        with self.assertRaises(ValueError):
            env.execute("FLY_TO_THE_MOON")

    def test_invalid_constructor_arguments(self):
        with self.assertRaises(ValueError):
            HomeEnergyEnvironment(start_battery="OVERFLOWING")
        with self.assertRaises(ValueError):
            HomeEnergyEnvironment(start_hour=24)
        with self.assertRaises(ValueError):
            HomeEnergyEnvironment(observability="x-ray")
        with self.assertRaises(ValueError):
            HomeEnergyEnvironment(cloud_prob=1.5)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            HomeConfig(solar_profile=(Solar.NONE,) * 23)
        with self.assertRaises(ValueError):
            build_profile([(0, 12, Solar.NONE)])  # hours 12-23 missing

    def test_initial_percept(self):
        env = HomeEnergyEnvironment(start_hour=0, start_battery="HALF")
        self.assertEqual(env.percept(), ("HALF", "NONE", "LOW", "OFF_PEAK", "ON"))
        env = HomeEnergyEnvironment(start_hour=19, start_battery="LOW")
        self.assertEqual(env.percept(), ("LOW", "NONE", "HIGH", "PEAK", "OUTAGE"))

    def test_render_text(self):
        env = HomeEnergyEnvironment()
        env.execute("IDLE")
        text = env.render_text()
        self.assertIn("Day 1 01:00", text)
        self.assertIn("battery HALF", text)


class TestTunedDefaults(unittest.TestCase):
    """The default world must be solvable (the plan's original numbers were not)."""

    def test_solar_surplus_occurs_during_the_day(self):
        cfg = HomeConfig()
        surplus_hours = [
            hour
            for hour in range(24)
            if cfg.solar_units[cfg.solar_profile[hour]] > cfg.demand_units[cfg.demand_profile[hour]]
        ]
        self.assertTrue(surplus_hours)

    def test_full_battery_can_survive_every_scheduled_outage(self):
        cfg = HomeConfig()
        for day, start, end in cfg.outage_schedule:
            with self.subTest(day=day, start=start):
                env = HomeEnergyEnvironment(
                    cfg, start_hour=start, start_battery="FULL", outage_schedule=((0, start, end),)
                )
                for _ in range(end - start):
                    self.assertFalse(env.execute("POWER_HOME_FROM_BATTERY").blackout)


if __name__ == "__main__":
    unittest.main()
