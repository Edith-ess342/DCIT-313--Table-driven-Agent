"""
table_generator.py - builds the LOOKUP TABLE, the "program" of the table-driven agent.

A table-driven agent does no reasoning at run time: all the thinking happens here, BEFORE the
agent is deployed. The result is a plain Python dict

    state (5-tuple of sensor names)  ->  action name

which the agent consults every hour. This module shows the three ways of filling such a table
that the project spec asks for:

1. Pre-computation by hand  (manual_table)        - a person types every row.
2. Rule-based generation    (rule_based_table)    - a script applies expert rules to every state.
3. Offline exploration      (offline_search_table) - a script tries every action sequence in a
                                                     simulator and keeps the best first action.

It also provides all_states(), JSON save/load and a small timing helper.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, TypeVar

from home_env import (
    ACTIONS,
    Battery,
    Demand,
    Grid,
    HomeConfig,
    HomeEnergyEnvironment,
    Solar,
    Tariff,
    build_profile,
)

# Type aliases that make signatures readable.
State = tuple[str, ...]  # e.g. ("LOW", "STRONG", "LOW", "PEAK", "ON")
LookupTable = dict[State, str]  # state -> action name

# Order of the sensors inside a state key. It must match HomeEnergyEnvironment.percept().
SENSORS = (Battery, Solar, Demand, Tariff, Grid)

# Separator used when a tuple key is written to JSON (JSON object keys must be strings).
KEY_SEPARATOR = "|"

# How the offline search breaks ties between equally good first actions. The order is chosen
# on purpose: when nothing is better, fall back to BUY_FROM_GRID, the agent's own default action.
# SELL_TO_GRID and CHARGE_FROM_GRID come late, so they are only picked when STRICTLY better -
# e.g. during an outage they do nothing, tie with BUY_FROM_GRID, and therefore never win.
# IDLE has exactly the same energy flows as BUY_FROM_GRID, so it is listed last and never wins.
TIE_BREAK_ORDER = (
    "BUY_FROM_GRID",
    "POWER_HOME_FROM_BATTERY",
    "CHARGE_FROM_SOLAR",
    "SELL_TO_GRID",
    "CHARGE_FROM_GRID",
    "IDLE",
)
assert sorted(TIE_BREAK_ORDER) == sorted(ACTIONS), "tie-break order must list every action once"


def all_states() -> list[State]:
    """Return every possible state of the full world, in a fixed order.

    itertools.product walks the Cartesian product battery x solar x demand x tariff x grid,
    which gives 5 x 3 x 3 x 2 x 2 = 180 states.

    Returns:
        A list of 180 state tuples made of sensor names.
    """
    return [tuple(level.name for level in combo) for combo in itertools.product(*SENSORS)]


# =============================================================================================
# Strategy 1: pre-computation by hand
# =============================================================================================


def manual_table() -> dict[tuple[str, str], str]:
    """Hand-written table for a MINI world that only looks at (battery, grid status).

    5 battery levels x 2 grid states = 10 rows, each typed and justified by a person.
    It shows how manual entry works - and why it cannot scale: the full world has 180 states,
    and adding one more sensor or house multiplies that number (see experiment E7).

    Returns:
        A dict mapping (battery_name, grid_name) to an action name.
    """
    return {
        # --- Grid ON: the grid is a safe backup, so think about cost and readiness. ----------
        ("EMPTY", "ON"): "CHARGE_FROM_GRID",  # an empty battery can't help in the next outage
        ("LOW", "ON"): "CHARGE_FROM_GRID",  # still too little stored for an outage, top it up
        ("HALF", "ON"): "BUY_FROM_GRID",  # enough reserve; buy what the home needs, keep the rest
        ("HIGH", "ON"): "BUY_FROM_GRID",  # keep the reserve for outages and peak hours
        ("FULL", "ON"): "POWER_HOME_FROM_BATTERY",  # nowhere to store more; use some to save money
        # --- Grid OUTAGE: only the battery (and the sun) can keep the lights on. --------------
        ("EMPTY", "OUTAGE"): "CHARGE_FROM_SOLAR",  # nothing stored; catch any sunshine there is
        ("LOW", "OUTAGE"): "POWER_HOME_FROM_BATTERY",  # use what we have to avoid a blackout
        ("HALF", "OUTAGE"): "POWER_HOME_FROM_BATTERY",  # same: unserved demand costs the most
        ("HIGH", "OUTAGE"): "POWER_HOME_FROM_BATTERY",  # same
        ("FULL", "OUTAGE"): "POWER_HOME_FROM_BATTERY",  # same
    }


# =============================================================================================
# Strategy 2: rule-based generation
# =============================================================================================


def has_solar_surplus(state: State, config: HomeConfig) -> bool:
    """True when the sun produces more energy than the home needs in this state.

    Uses the config's units, so the rules follow any change to how strong "STRONG" is.
    """
    _, solar, demand, _, _ = state
    return config.solar_units[Solar[solar]] > config.demand_units[Demand[demand]]


def choose_action_by_rules(state: State, config: Optional[HomeConfig] = None) -> str:
    """Pick an action for one state with a short list of priority rules (first match wins).

    The rules are a human expert's common sense, written once and applied to all 180 states:

        1. OUTAGE                          -> POWER_HOME_FROM_BATTERY  (avoid blackouts first)
        2. solar surplus, battery not FULL -> CHARGE_FROM_SOLAR        (store free energy)
        3. FULL, solar surplus, PEAK       -> SELL_TO_GRID             (earn while price is high)
        4. PEAK, battery FULL              -> POWER_HOME_FROM_BATTERY  (avoid expensive grid power)
        5. OFF_PEAK, battery <= LOW        -> CHARGE_FROM_GRID         (refill while it's cheap)
        6. otherwise                       -> BUY_FROM_GRID

    Note: PROJECT_PLAN.md lists the SELL rule after the PEAK rule. In that order it can never
    fire (the PEAK rule also matches a FULL battery), so it is checked first here.

    The battery levels in rules 4 and 5 are HomeConfig settings. Rule 4 waits for FULL, not HALF
    as in the plan, to keep a reserve: the table cannot see an outage coming, so the only
    protection it can offer is to avoid draining the battery early in the evening.

    Args:
        state: (battery, solar, demand, tariff, grid) names.
        config: world parameters used to decide what counts as a surplus; default HomeConfig().

    Returns:
        The chosen action name.
    """
    config = config if config is not None else HomeConfig()
    battery_name, _, _, tariff, grid = state
    battery = Battery[battery_name]
    surplus = has_solar_surplus(state, config)

    if grid == "OUTAGE":
        return "POWER_HOME_FROM_BATTERY"
    if surplus and battery < Battery.FULL:
        return "CHARGE_FROM_SOLAR"
    if battery == Battery.FULL and surplus and tariff == "PEAK":
        return "SELL_TO_GRID"
    if tariff == "PEAK" and battery >= config.peak_use_min_level:
        return "POWER_HOME_FROM_BATTERY"
    if tariff == "OFF_PEAK" and battery <= config.cheap_charge_max_level:
        return "CHARGE_FROM_GRID"
    return "BUY_FROM_GRID"


def rule_based_table(config: Optional[HomeConfig] = None) -> LookupTable:
    """Build the full 180-row table by applying choose_action_by_rules to every state.

    Args:
        config: world parameters passed on to the rules.

    Returns:
        A dict with one entry per state.
    """
    return {state: choose_action_by_rules(state, config) for state in all_states()}


# =============================================================================================
# Strategy 3: offline exploration (search in a simulator)
# =============================================================================================


def _frozen_world(state: State, base: HomeConfig) -> HomeEnergyEnvironment:
    """Build a simulator in which the state's exogenous sensors never change.

    Why freeze them? The table key is only (battery, solar, demand, tariff, grid). It contains
    no clock and no forecast, so when the table is built we cannot know what the next hours will
    bring. The best we can do is assume "the next hours look like this one". This is exactly the
    weakness the report discusses: the search cannot plan for an outage it cannot see coming.

    The simulator is the real HomeEnergyEnvironment (no duplicated physics); only its daily
    profiles and outage schedule are replaced with constant ones.
    """
    battery, solar, demand, tariff, grid = state
    # dataclasses.replace copies every other setting (prices, battery limits...) unchanged.
    frozen = replace(
        base,
        solar_profile=build_profile([(0, 24, Solar[solar])]),
        demand_profile=build_profile([(0, 24, Demand[demand])]),
        tariff_profile=build_profile([(0, 24, Tariff[tariff])]),
    )
    # An outage that lasts the whole (simulated) episode, or no outage at all.
    episode_days = range(base.episode_hours // 24 + 1)
    schedule = tuple((day, 0, 24) for day in episode_days) if grid == "OUTAGE" else ()
    return HomeEnergyEnvironment(frozen, start_battery=battery, outage_schedule=schedule)


def best_first_action(state: State, depth: int = 3, config: Optional[HomeConfig] = None) -> str:
    """Try every action sequence of length `depth` from `state` and return the best first action.

    Each sequence is played in the frozen simulator and scored with the environment's own
    performance measure (money saved - blackout penalty - wear). For each possible FIRST action
    we keep the score of its best continuation, then pick the first action with the highest
    score.

    Ties are common in a frozen world: "use the battery now, then wait" scores exactly the same
    as "wait, then use the battery", because every hour looks identical. Ties are broken in two
    steps:
        1. prefer the first action whose OWN first hour scores better - a saving now beats the
           same saving later, because the table has no forecast and the future may differ;
        2. if still tied, prefer the action that comes earliest in TIE_BREAK_ORDER
           (we only replace the current best when its key is strictly greater).

    Args:
        state: the state to plan for.
        depth: how many hours ahead to look (number of actions per sequence).
        config: world parameters; default HomeConfig().

    Returns:
        The action name to store in the table for this state.
    """
    if depth < 1:
        raise ValueError("depth must be at least 1")
    config = config if config is not None else HomeConfig()
    env = _frozen_world(state, config)

    best_action = TIE_BREAK_ORDER[0]
    best_key = (float("-inf"), float("-inf"))  # (best sequence score, first-hour score)
    for first in TIE_BREAK_ORDER:
        # Score of the first hour on its own (tie-break step 1).
        env.reset()
        env.execute(first)
        first_hour_score = env.performance()["score"]

        # Score of the best full sequence that starts with `first`.
        best_for_first = float("-inf")
        for rest in itertools.product(ACTIONS, repeat=depth - 1):
            env.reset()  # same starting state for every sequence
            for action in (first, *rest):
                env.execute(action)
            best_for_first = max(best_for_first, env.performance()["score"])

        # Tuples compare element by element: total score first, then the first-hour score.
        key = (best_for_first, first_hour_score)
        if key > best_key:
            best_action, best_key = first, key
    return best_action


def offline_search_table(depth: int = 3, config: Optional[HomeConfig] = None) -> LookupTable:
    """Fill the table by exhaustive offline exploration in a simulator.

    For each of the 180 states every sequence of `depth` actions is simulated
    (180 x 6^3 = 38,880 simulations for depth 3) and the first action of the best one is stored.

    Why this counts as "exploration / offline training": the agent's designer lets a simulated
    copy of the agent try out every option in a model of the world, observes the outcome
    (the performance score) and compiles the experience into the table. All of this happens
    before deployment; at run time the agent only looks the answer up.

    Args:
        depth: look-ahead in hours.
        config: world parameters.

    Returns:
        A dict with one entry per state.
    """
    return {state: best_first_action(state, depth, config) for state in all_states()}


# =============================================================================================
# Utilities: comparison, timing, JSON persistence
# =============================================================================================


def compare_tables(a: LookupTable, b: LookupTable) -> int:
    """Count the states on which two tables choose the same action."""
    return sum(1 for state, action in a.items() if b.get(state) == action)


T = TypeVar("T")


def timed(build: Callable[[], T]) -> tuple[T, float]:
    """Run a table builder and measure its wall-clock time.

    Returns:
        (whatever the builder returned, elapsed seconds).
    """
    start = time.perf_counter()
    result = build()
    return result, time.perf_counter() - start


def save_table(table: dict[tuple[str, ...], str], path: str | Path) -> None:
    """Write a table to JSON, turning each tuple key into an "A|B|C|D|E" string.

    Keys are sorted so the file is identical every time it is regenerated (clean git diffs).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {KEY_SEPARATOR.join(state): action for state, action in table.items()}
    path.write_text(json.dumps(serialisable, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_table(path: str | Path) -> dict[tuple[str, ...], str]:
    """Read a table written by save_table, turning "A|B|C|D|E" keys back into tuples."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {tuple(key.split(KEY_SEPARATOR)): action for key, action in raw.items()}
