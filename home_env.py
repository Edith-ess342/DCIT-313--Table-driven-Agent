"""
home_env.py - the ENVIRONMENT of the agent architecture.

This module simulates a house with solar panels and a home battery. It plays the role of the
"world" in Russell & Norvig's agent model:

    sensors   -> percept() returns what the agent can observe this hour
    actuators -> execute(action) applies the agent's choice and updates the world
    measure   -> performance() reports how well the agent has done so far

The world is small, fully observable (by default) and deterministic (by default):

* Only the battery level is changed by the agent's actions.
* Solar output, home demand, grid tariff and grid status are *exogenous*: a hidden clock
  drives them from fixed 24-hour profiles and a fixed load-shedding schedule.
* Randomness (clouds, random outages) exists only when switched on, and then always through
  a seeded ``random.Random`` instance so experiments are reproducible.

Every tunable number lives in the ``HomeConfig`` dataclass - nothing is hard-coded elsewhere.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional, Sequence, Union

# ---------------------------------------------------------------------------------------------
# Sensor levels (discrete readings). IntEnum gives us an ordering (LOW < HIGH) and names.
# The integer values are ORDINALS ONLY; how many energy units a level means is set in HomeConfig.
# ---------------------------------------------------------------------------------------------


class Battery(IntEnum):
    """State of charge of the home battery (5 levels)."""

    EMPTY = 0
    LOW = 1
    HALF = 2
    HIGH = 3
    FULL = 4


class Solar(IntEnum):
    """Solar panel output this hour (3 levels)."""

    NONE = 0
    WEAK = 1
    STRONG = 2


class Demand(IntEnum):
    """How much electricity the house needs this hour (3 levels)."""

    LOW = 0
    MEDIUM = 1
    HIGH = 2


class Tariff(IntEnum):
    """Current grid electricity price band."""

    OFF_PEAK = 0
    PEAK = 1


class Grid(IntEnum):
    """Whether the utility grid is available (load-shedding causes OUTAGE)."""

    ON = 0
    OUTAGE = 1


# The six actuator commands the agent can issue. A tuple (not a list) so nobody mutates it.
ACTIONS: tuple[str, ...] = (
    "CHARGE_FROM_SOLAR",
    "CHARGE_FROM_GRID",
    "POWER_HOME_FROM_BATTERY",
    "BUY_FROM_GRID",
    "SELL_TO_GRID",
    "IDLE",
)

# A day has 24 hours. This is a fact about clocks, not a tunable parameter, so it is not in HomeConfig.
HOURS_PER_DAY = 24

# One outage window: (day index, first hour, end hour exclusive). Example: (0, 19, 21) = day 1, 19:00-20:59.
OutageWindow = tuple[int, int, int]


def build_profile(segments: Sequence[tuple[int, int, IntEnum]]) -> tuple[IntEnum, ...]:
    """Turn readable (start_hour, end_hour, value) segments into a 24-entry hourly profile.

    Writing profiles as segments ("STRONG from 09 to 15") is far easier to check against the
    project plan than a raw list of 24 values.

    Args:
        segments: (start_hour, end_hour_exclusive, value) triples that together cover 0-24.

    Returns:
        A tuple of 24 values, index = hour of day.

    Raises:
        ValueError: if some hour is not covered by any segment.
    """
    profile: list[Optional[IntEnum]] = [None] * HOURS_PER_DAY
    for start, end, value in segments:
        for hour in range(start, end):
            profile[hour] = value
    if any(value is None for value in profile):
        raise ValueError("profile segments must cover every hour 0-23")
    return tuple(profile)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# Configuration: ALL tunable numbers of the world live here.
# ---------------------------------------------------------------------------------------------


@dataclass
class HomeConfig:
    """Every tunable number of the simulated home, in one place.

    Changing the world (prices, profiles, battery size, outage schedule...) means changing a
    HomeConfig, never editing the simulator code. Defaults follow PROJECT_PLAN.md section 1,
    except for the values tuned in Phase 3 because the plan's own numbers made the task impossible:

    * STRONG sun gives 3 units (plan: 2). Daytime demand is 2 units, so with 2 units of sun there
      was never a surplus and CHARGE_FROM_SOLAR could never charge anything.
    * A battery level is worth 2 units (plan: 1) and the battery can deliver 3 units/hour
      (plan: 2). The 19:00-21:00 outage needs 3 + 3 = 6 units; the plan's battery held 4 and gave
      2 per hour, so a blackout was certain whatever the agent did. Charging and selling still
      move one battery LEVEL per hour as planned, which is now 2 units.
    * At peak price the rules use the battery only when it is FULL (plan: HALF or more).
      Otherwise they empty it at 17:00-18:00, just before the evening outage.

    Energy is measured in abstract integer "units" (think kWh). Integers keep the arithmetic
    exact, which matters because a test checks the energy balance with ``==``.
    """

    # --- 24-hour exogenous profiles (index = hour of day) -----------------------------------
    solar_profile: tuple[Solar, ...] = field(
        default_factory=lambda: build_profile(
            [
                (0, 6, Solar.NONE),
                (6, 9, Solar.WEAK),
                (9, 15, Solar.STRONG),
                (15, 18, Solar.WEAK),
                (18, 24, Solar.NONE),
            ]
        )
    )
    demand_profile: tuple[Demand, ...] = field(
        default_factory=lambda: build_profile(
            [
                (0, 6, Demand.LOW),
                (6, 17, Demand.MEDIUM),
                (17, 22, Demand.HIGH),
                (22, 24, Demand.LOW),
            ]
        )
    )
    tariff_profile: tuple[Tariff, ...] = field(
        default_factory=lambda: build_profile(
            [(0, 17, Tariff.OFF_PEAK), (17, 22, Tariff.PEAK), (22, 24, Tariff.OFF_PEAK)]
        )
    )

    # --- What each sensor level means in energy units per hour ------------------------------
    solar_units: dict[Solar, int] = field(
        default_factory=lambda: {Solar.NONE: 0, Solar.WEAK: 1, Solar.STRONG: 3}
    )
    demand_units: dict[Demand, int] = field(
        default_factory=lambda: {Demand.LOW: 1, Demand.MEDIUM: 2, Demand.HIGH: 3}
    )

    # --- Battery ----------------------------------------------------------------------------
    units_per_battery_level: int = 2  # FULL (level 4) = 8 units
    max_solar_charge_per_hour: int = 2  # CHARGE_FROM_SOLAR adds at most this many units
    grid_charge_per_hour: int = 2  # CHARGE_FROM_GRID adds at most this many units
    max_discharge_per_hour: int = 3  # POWER_HOME_FROM_BATTERY gives at most this many units
    battery_sell_per_hour: int = 2  # SELL_TO_GRID exports at most this many battery units

    # --- Thresholds used by the rule-based table generator ----------------------------------
    peak_use_min_level: Battery = Battery.FULL  # at PEAK, use the battery from this level up
    cheap_charge_max_level: Battery = Battery.LOW  # at OFF_PEAK, refill at this level or below

    # --- Money ------------------------------------------------------------------------------
    prices: dict[Tariff, float] = field(
        default_factory=lambda: {Tariff.OFF_PEAK: 1.0, Tariff.PEAK: 3.0}
    )
    feed_in_price: float = 1.0  # paid per unit sold to the grid
    super_peak_price: float = 6.0  # only used by experiment E4 (a tariff the table never saw)
    blackout_penalty: float = 50.0  # per unit of demand left unserved
    wear_cost_per_unit: float = 0.2  # per unit moved into OR out of the battery

    # --- Episode and load-shedding ----------------------------------------------------------
    episode_hours: int = 48  # 2 days
    # Day 1: 19:00-21:00, day 2: 05:00-07:00 (end hour exclusive). Days count from the episode's day 0.
    outage_schedule: tuple[OutageWindow, ...] = ((0, 19, 21), (1, 5, 7))

    # Seed used when the caller gives none, so even "random" runs are reproducible by default.
    default_seed: int = 0

    def __post_init__(self) -> None:
        """Validate the configuration early, so a typo fails loudly instead of silently."""
        for name in ("solar_profile", "demand_profile", "tariff_profile"):
            if len(getattr(self, name)) != HOURS_PER_DAY:
                raise ValueError(f"{name} must have exactly {HOURS_PER_DAY} entries")
        if self.units_per_battery_level < 1:
            raise ValueError("units_per_battery_level must be at least 1")
        if self.episode_hours < 1:
            raise ValueError("episode_hours must be at least 1")

    @property
    def battery_capacity_units(self) -> int:
        """Energy stored when the battery reads FULL."""
        return int(Battery.FULL) * self.units_per_battery_level


# ---------------------------------------------------------------------------------------------
# Record of one simulated hour. The GUI, trace printer and tests all read these.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HourRecord:
    """Everything that happened in one hour: the true world state, the action and the energy flows.

    Energy flow fields are in units. They satisfy three balance equations (checked by tests):
        demand  = solar_to_home + battery_to_home + grid_to_home + unserved
        solar   = solar_to_home + solar_to_battery + solar_sold + solar_wasted
        battery_after = battery_before + solar_to_battery + grid_to_battery
                        - battery_to_home - battery_sold
    """

    step: int  # 0-based index of this hour within the episode
    day: int  # 0-based day
    hour_of_day: int
    action: str
    solar: Solar  # TRUE values (the percept may differ under partial observability)
    demand: Demand
    tariff: Tariff
    grid: Grid
    solar_units: int
    demand_units: int
    battery_before: int
    battery_after: int
    solar_to_home: int
    solar_to_battery: int
    solar_sold: int
    solar_wasted: int
    battery_to_home: int
    battery_sold: int
    grid_to_home: int
    grid_to_battery: int
    unserved: int
    cost: float  # paid for grid energy this hour
    revenue: float  # earned from feed-in this hour
    baseline_cost: float  # what a solar-less, battery-less house would pay this hour
    wear: float

    @property
    def grid_bought(self) -> int:
        """Total units bought from the grid this hour (for the home and for the battery)."""
        return self.grid_to_home + self.grid_to_battery

    @property
    def blackout(self) -> bool:
        """True when some demand could not be met this hour."""
        return self.unserved > 0


# ---------------------------------------------------------------------------------------------
# Pure helper functions for the hidden clock (no side effects, easy to test).
# ---------------------------------------------------------------------------------------------


def scheduled_grid(schedule: Sequence[OutageWindow], day: int, hour_of_day: int) -> Grid:
    """Return the grid status the load-shedding schedule dictates for a given day and hour.

    Args:
        schedule: outage windows as (day, first_hour, end_hour_exclusive).
        day: 0-based day index.
        hour_of_day: 0-23.

    Returns:
        Grid.OUTAGE if the hour falls inside any window, otherwise Grid.ON.
    """
    for window_day, start, end in schedule:
        if day == window_day and start <= hour_of_day < end:
            return Grid.OUTAGE
    return Grid.ON


def _parse_battery(start_battery: Union[str, Battery, int]) -> Battery:
    """Accept a battery level as a name ("HALF"), a Battery member or an int, and validate it."""
    if isinstance(start_battery, str):
        try:
            return Battery[start_battery]
        except KeyError:
            raise ValueError(f"unknown battery level {start_battery!r}") from None
    try:
        return Battery(start_battery)
    except ValueError:
        raise ValueError(f"unknown battery level {start_battery!r}") from None


# ---------------------------------------------------------------------------------------------
# The environment itself.
# ---------------------------------------------------------------------------------------------

OBSERVABILITY_MODES = ("full", "stuck_grid_sensor")


class HomeEnergyEnvironment:
    """Simulated solar + battery house that a table-driven agent controls, one hour per step.

    Responsibilities required by the project spec:
        * initialise the world        -> __init__ / reset()
        * provide percepts            -> percept()
        * update the world from actions -> execute(action)
        * report performance          -> performance()

    Args:
        config: world parameters; a default HomeConfig is used when None.
        start_hour: hour of day (0-23) at which the episode starts.
        start_battery: initial battery level, e.g. "HALF".
        outage_schedule: load-shedding windows; None means use config.outage_schedule,
            an empty sequence means no scheduled outages.
        observability: "full" (true percepts) or "stuck_grid_sensor" (the grid sensor always
            reads ON, used to demonstrate partial observability).
        cloud_prob: per-hour probability that clouds drop solar output by one level.
        random_outage_prob: per-hour probability of an unscheduled outage.
        seed: seed for the private random generator; None means config.default_seed.
    """

    def __init__(
        self,
        config: Optional[HomeConfig] = None,
        start_hour: int = 0,
        start_battery: Union[str, Battery, int] = "HALF",
        outage_schedule: Optional[Sequence[OutageWindow]] = None,
        observability: str = "full",
        cloud_prob: float = 0.0,
        random_outage_prob: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        self.config = config if config is not None else HomeConfig()

        if not 0 <= start_hour < HOURS_PER_DAY:
            raise ValueError("start_hour must be in 0..23")
        if observability not in OBSERVABILITY_MODES:
            raise ValueError(f"observability must be one of {OBSERVABILITY_MODES}")
        for name, prob in (("cloud_prob", cloud_prob), ("random_outage_prob", random_outage_prob)):
            if not 0.0 <= prob <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

        self.start_hour = start_hour
        self.start_battery = _parse_battery(start_battery)
        self.outage_schedule: tuple[OutageWindow, ...] = tuple(
            self.config.outage_schedule if outage_schedule is None else outage_schedule
        )
        self.observability = observability
        self.cloud_prob = cloud_prob
        self.random_outage_prob = random_outage_prob
        self.seed = self.config.default_seed if seed is None else seed

        self.reset()

    # ----- initialisation --------------------------------------------------------------------

    def reset(self) -> tuple[str, ...]:
        """Put the world back to its starting state and return the first percept.

        The random generator is re-seeded too, so reset() followed by the same actions always
        reproduces exactly the same episode.
        """
        # A private, seeded generator: we never touch the global `random` module, so nothing
        # else in the program can disturb (or be disturbed by) the simulation's randomness.
        self._rng = random.Random(self.seed)
        self.step_count = 0
        self.battery_units = int(self.start_battery) * self.config.units_per_battery_level
        self.history: list[HourRecord] = []
        self._update_exogenous()
        return self.percept()

    # ----- the hidden clock ------------------------------------------------------------------

    @property
    def absolute_hour(self) -> int:
        """Hours since midnight of day 0 (the episode may start mid-day)."""
        return self.start_hour + self.step_count

    @property
    def day(self) -> int:
        """0-based day index of the current hour."""
        return self.absolute_hour // HOURS_PER_DAY

    @property
    def hour_of_day(self) -> int:
        """Current hour of day, 0-23."""
        return self.absolute_hour % HOURS_PER_DAY

    @property
    def done(self) -> bool:
        """True once the episode's hours have all been simulated."""
        return self.step_count >= self.config.episode_hours

    @property
    def battery_level(self) -> Battery:
        """Battery sensor reading: stored units rounded down to a level."""
        return Battery(self.battery_units // self.config.units_per_battery_level)

    def _update_exogenous(self) -> None:
        """Compute this hour's solar, demand, tariff and grid values from the clock.

        Called once per hour and cached, so percept() and execute() always agree on what the
        world looks like this hour, even when randomness is switched on.
        """
        cfg = self.config
        hour = self.hour_of_day

        solar = cfg.solar_profile[hour]
        demand = cfg.demand_profile[hour]
        tariff = cfg.tariff_profile[hour]
        grid = scheduled_grid(self.outage_schedule, self.day, hour)

        # Draw BOTH random numbers every hour, even when a probability is 0. That way the cloud
        # sequence does not shift when the outage probability changes (and vice versa), which
        # keeps experiments comparable across settings. With probability 0 the draw has no effect.
        cloud_draw = self._rng.random()
        outage_draw = self._rng.random()
        if cloud_draw < self.cloud_prob and solar > Solar.NONE:
            solar = Solar(solar - 1)  # a cloud dims the sun by one level
        if outage_draw < self.random_outage_prob:
            grid = Grid.OUTAGE  # an unscheduled outage

        self.solar: Solar = solar
        self.demand: Demand = demand
        self.tariff: Tariff = tariff
        self.grid: Grid = grid

    # ----- sensors ---------------------------------------------------------------------------

    def percept(self) -> tuple[str, ...]:
        """Return what the agent's sensors read this hour.

        Returns:
            The state key: a 5-tuple of names (battery, solar, demand, tariff, grid),
            e.g. ("LOW", "STRONG", "LOW", "PEAK", "ON").
            With observability "stuck_grid_sensor" the grid reading is always "ON", even
            during an outage - the agent can no longer see the real state.
        """
        grid_reading = Grid.ON if self.observability == "stuck_grid_sensor" else self.grid
        return (
            self.battery_level.name,
            self.solar.name,
            self.demand.name,
            self.tariff.name,
            grid_reading.name,
        )

    # ----- actuators -------------------------------------------------------------------------

    def execute(self, action: str) -> HourRecord:
        """Apply one action for the current hour, update the world and advance the clock.

        Order of events each hour:
            1. read this hour's exogenous values (already cached by the clock)
            2. solar serves the home first; the rest is surplus or deficit
            3. apply the action's battery / grid flows
            4. any deficit still left is bought from the grid, or is unserved during an outage
            5. record money, wear and energy flows, then advance the clock by one hour

        Args:
            action: one of ACTIONS.

        Returns:
            The HourRecord describing what happened.

        Raises:
            ValueError: if the action is not one of ACTIONS.
            RuntimeError: if the episode is already over.
        """
        if action not in ACTIONS:
            raise ValueError(f"invalid action {action!r}; expected one of {ACTIONS}")
        if self.done:
            raise RuntimeError("episode is over; call reset() to start again")

        cfg = self.config
        solar_units = cfg.solar_units[self.solar]
        demand_units = cfg.demand_units[self.demand]
        grid_on = self.grid == Grid.ON
        battery_before = self.battery_units
        room = cfg.battery_capacity_units - battery_before  # free space in the battery

        # Step 2: solar always serves the home first - it is free energy.
        solar_to_home = min(solar_units, demand_units)
        surplus = solar_units - solar_to_home
        deficit = demand_units - solar_to_home

        solar_to_battery = solar_sold = battery_to_home = battery_sold = grid_to_battery = 0

        # Step 3: the action's own flows. The min(...) calls enforce the physical limits, so the
        # battery can never go below EMPTY or above FULL whatever the agent asks for.
        if action == "CHARGE_FROM_SOLAR":
            solar_to_battery = min(surplus, cfg.max_solar_charge_per_hour, room)
        elif action == "CHARGE_FROM_GRID":
            # During an outage there is no grid to charge from, so the action does nothing.
            if grid_on:
                grid_to_battery = min(cfg.grid_charge_per_hour, room)
        elif action == "POWER_HOME_FROM_BATTERY":
            battery_to_home = min(deficit, cfg.max_discharge_per_hour, battery_before)
        elif action == "SELL_TO_GRID":
            # Nobody to sell to during an outage, so the action does nothing.
            if grid_on:
                battery_sold = min(cfg.battery_sell_per_hour, battery_before)
                solar_sold = surplus
        # BUY_FROM_GRID and IDLE have no battery or export flows: the home just takes what solar
        # gives and buys the rest (identical energy flows; IDLE exists as a "do nothing" baseline).

        # Step 4: whatever demand is still uncovered comes from the grid - if the grid is up.
        remaining = deficit - battery_to_home
        grid_to_home = remaining if grid_on else 0
        unserved = remaining - grid_to_home  # > 0 only during an outage -> blackout hour
        solar_wasted = surplus - solar_to_battery - solar_sold

        battery_after = (
            battery_before + solar_to_battery + grid_to_battery - battery_to_home - battery_sold
        )
        # Defensive check: the min() limits above should make this impossible.
        assert 0 <= battery_after <= cfg.battery_capacity_units

        # Step 5: money and wear.
        price = cfg.prices[self.tariff]
        cost = (grid_to_home + grid_to_battery) * price
        revenue = (solar_sold + battery_sold) * cfg.feed_in_price
        # Baseline house: no solar, no battery, buys all demand - but it cannot buy during an
        # outage, so outage hours cost it nothing. This keeps blackouts from looking like "savings".
        baseline_cost = demand_units * price if grid_on else 0.0
        units_through_battery = solar_to_battery + grid_to_battery + battery_to_home + battery_sold
        wear = units_through_battery * cfg.wear_cost_per_unit

        record = HourRecord(
            step=self.step_count,
            day=self.day,
            hour_of_day=self.hour_of_day,
            action=action,
            solar=self.solar,
            demand=self.demand,
            tariff=self.tariff,
            grid=self.grid,
            solar_units=solar_units,
            demand_units=demand_units,
            battery_before=battery_before,
            battery_after=battery_after,
            solar_to_home=solar_to_home,
            solar_to_battery=solar_to_battery,
            solar_sold=solar_sold,
            solar_wasted=solar_wasted,
            battery_to_home=battery_to_home,
            battery_sold=battery_sold,
            grid_to_home=grid_to_home,
            grid_to_battery=grid_to_battery,
            unserved=unserved,
            cost=cost,
            revenue=revenue,
            baseline_cost=baseline_cost,
            wear=wear,
        )
        self.history.append(record)

        # Commit the new battery level and advance the hidden clock.
        self.battery_units = battery_after
        self.step_count += 1
        self._update_exogenous()
        return record

    # ----- performance measure ---------------------------------------------------------------

    def performance(self) -> dict[str, float]:
        """Report the performance measure accumulated so far in this episode.

        score = money_saved - blackout_penalty * unserved_units - wear

        Returns:
            A dict with hours, total_demand, grid_bought_units, grid_sold_units, grid_cost,
            baseline_cost, money_saved, unserved_units, blackout_hours, wear,
            self_sufficiency_percent and score.
        """
        cfg = self.config
        total_demand = sum(r.demand_units for r in self.history)
        bought = sum(r.grid_bought for r in self.history)
        sold = sum(r.solar_sold + r.battery_sold for r in self.history)
        grid_cost = sum(r.cost - r.revenue for r in self.history)  # net bill, can be negative
        baseline_cost = sum(r.baseline_cost for r in self.history)
        unserved = sum(r.unserved for r in self.history)
        wear = sum(r.wear for r in self.history)
        self_supplied = sum(r.solar_to_home + r.battery_to_home for r in self.history)

        money_saved = baseline_cost - grid_cost
        score = money_saved - cfg.blackout_penalty * unserved - wear
        self_sufficiency = 100.0 * self_supplied / total_demand if total_demand else 0.0

        return {
            "hours": len(self.history),
            "total_demand": total_demand,
            "grid_bought_units": bought,
            "grid_sold_units": sold,
            "grid_cost": round(grid_cost, 6),
            "baseline_cost": round(baseline_cost, 6),
            "money_saved": round(money_saved, 6),
            "unserved_units": unserved,
            "blackout_hours": sum(1 for r in self.history if r.blackout),
            "wear": round(wear, 6),
            "self_sufficiency_percent": round(self_sufficiency, 2),
            "score": round(score, 6),
        }

    # ----- display ---------------------------------------------------------------------------

    def render_text(self) -> str:
        """One-line human-readable summary of the current hour, for traces and demos.

        Shows the TRUE world (not the possibly faulty percept) and the totals so far.
        """
        perf = self.performance()
        return (
            f"Day {self.day + 1} {self.hour_of_day:02d}:00 | "
            f"battery {self.battery_level.name:<5} ({self.battery_units}u) | "
            f"solar {self.solar.name:<6} | demand {self.demand.name:<6} | "
            f"tariff {self.tariff.name:<8} | grid {self.grid.name:<6} | "
            f"saved {perf['money_saved']:5.1f} | score {perf['score']:6.1f}"
        )
