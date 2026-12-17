"""
agent.py - the AGENT PROGRAM of the agent architecture.

TableDrivenAgent is the classic table-driven agent from Russell & Norvig (AIMA): it receives a
percept from the sensors, looks it up in a table and sends the stored action to the actuators.
It does NO reasoning at run time; all the thinking was done when table_generator.py built the table.

    environment --percept--> perceive() -> decide_action() -> execute_action() --action--> environment

The module also contains three simple baselines with the same interface, so the experiments can
answer the question "is the table any better than doing something trivial?",
and a forecast-aware planner that shows what a table cannot do.
"""

from __future__ import annotations

import copy
import random
from typing import Mapping, Optional, Sequence

from home_env import ACTIONS, HomeEnergyEnvironment, HourRecord

State = tuple[str, ...]  # e.g. ("LOW", "STRONG", "LOW", "PEAK", "ON")

# Used when a state is missing from the table. Buying is the safest guess: it keeps the lights on
# whenever the grid is up and never drains the battery. During an outage it cannot help, which is
# one of the limitations the experiments demonstrate.
DEFAULT_ACTION = "BUY_FROM_GRID"


class TableDrivenAgent:
    """Agent that chooses every action by looking the current state up in a table.

    Attributes:
        lookup_table: dict mapping a state tuple to an action name.
        percept_history: every percept received, oldest first. The agent does not need it to
            decide (the world is fully observable), but it is kept for inspection and because
            the textbook agent indexes its table by the whole percept sequence.
        current_state: the latest percept, used as the table key.
        lookups: how many times the table was consulted.
        table_misses: how many of those lookups found no entry.
    """

    def __init__(self, lookup_table: Mapping[State, str]) -> None:
        """Create an agent from a ready-made lookup table.

        Args:
            lookup_table: state tuple -> action name, e.g. from table_generator.rule_based_table().
        """
        # Copy the table, so deleting rows in an experiment can never change the caller's table.
        self.lookup_table: dict[State, str] = dict(lookup_table)
        self.percept_history: list[State] = []
        self.current_state: Optional[State] = None
        self.lookups = 0
        self.table_misses = 0
        self._environment: Optional[HomeEnergyEnvironment] = None

    def connect(self, environment: HomeEnergyEnvironment) -> None:
        """Attach the agent's actuators to an environment.

        This is a separate step because the project spec fixes the signatures of __init__ and
        execute_action, and neither of them receives the environment.
        """
        self._environment = environment

    def perceive(self, percept: Sequence[str]) -> None:
        """Receive one percept from the sensors and make it the current state.

        Args:
            percept: the five sensor readings (battery, solar, demand, tariff, grid).
        """
        # Table keys are tuples, and only a tuple can be used as a dict key.
        self.current_state = tuple(percept)
        self.percept_history.append(self.current_state)

    def decide_action(self) -> str:
        """Look the current state up in the table - this one lookup is the whole "decision".

        Returns:
            The stored action, or DEFAULT_ACTION if the table has no row for this state.

        Raises:
            RuntimeError: if the agent has not perceived anything yet.
        """
        if self.current_state is None:
            raise RuntimeError("call perceive() before decide_action()")
        self.lookups += 1
        if self.current_state not in self.lookup_table:
            # An unknown state must not crash the controller of a real house: count it, carry on.
            self.table_misses += 1
            return DEFAULT_ACTION
        return self.lookup_table[self.current_state]

    def execute_action(self, action: str) -> HourRecord:
        """Send an action to the connected environment.

        Args:
            action: one of home_env.ACTIONS.

        Returns:
            The environment's record of what happened during the hour.

        Raises:
            RuntimeError: if connect() has not been called.
        """
        if self._environment is None:
            raise RuntimeError("call connect(environment) before execute_action()")
        return self._environment.execute(action)


# ---------------------------------------------------------------------------------------------
# Baselines. They inherit perceive / execute_action / connect and replace only the decision.
# They have no table, so their lookups and table_misses always stay 0.
# ---------------------------------------------------------------------------------------------


class GridOnlyAgent(TableDrivenAgent):
    """Baseline: always buys from the grid and never touches the battery."""

    def __init__(self) -> None:
        super().__init__({})

    def decide_action(self) -> str:
        """Return BUY_FROM_GRID whatever the state is."""
        return "BUY_FROM_GRID"


class IdleAgent(TableDrivenAgent):
    """Baseline: does nothing. Its energy flows are identical to GridOnlyAgent by design."""

    def __init__(self) -> None:
        super().__init__({})

    def decide_action(self) -> str:
        """Return IDLE whatever the state is."""
        return "IDLE"


class RandomAgent(TableDrivenAgent):
    """Baseline: picks a random action every hour, from a seeded generator."""

    def __init__(self, seed: int = 0) -> None:
        """Create the agent.

        Args:
            seed: seed of the private generator, so that a "random" run can be repeated exactly.
        """
        super().__init__({})
        self._rng = random.Random(seed)

    def decide_action(self) -> str:
        """Return a uniformly random action."""
        return self._rng.choice(ACTIONS)


# ---------------------------------------------------------------------------------------------
# A non-table agent, to show what the table is missing.
# ---------------------------------------------------------------------------------------------


class ForecastPlanningAgent(TableDrivenAgent):
    """Model-based agent that knows the daily profiles and the outage schedule in advance.

    When it is connected to an environment it computes the best action for every hour with
    dynamic programming, then simply follows that plan. It has information a 180-row table cannot
    hold (the clock and the forecast), so it is an upper bound on what any agent could score.
    It is only valid in a deterministic world: the plan does not react to surprises.
    """

    def __init__(self) -> None:
        super().__init__({})
        self._plan: list[str] = []
        self._next_step = 0

    def connect(self, environment: HomeEnergyEnvironment) -> None:
        """Attach to a freshly reset environment and plan the whole episode."""
        super().connect(environment)
        self._plan = self._best_plan(environment)
        self._next_step = 0

    def decide_action(self) -> str:
        """Return the planned action for this hour."""
        action = self._plan[self._next_step]
        self._next_step += 1
        return action

    @staticmethod
    def _best_plan(environment: HomeEnergyEnvironment) -> list[str]:
        """Find the highest-scoring action sequence for the rest of the episode.

        Only the stored energy depends on past actions. So for each hour it is enough to remember
        the best way of reaching each battery charge, instead of trying all 6^48 sequences.
        """
        # battery units -> (score so far, plan so far, simulated world in that situation)
        best = {environment.battery_units: (0.0, [], environment)}
        for _ in range(environment.config.episode_hours - environment.step_count):
            following: dict[int, tuple[float, list[str], HomeEnergyEnvironment]] = {}
            for score, plan, world in best.values():
                for action in ACTIONS:
                    # Try the action on a copy, so the real environment is never changed.
                    trial = copy.copy(world)
                    trial.history = []  # performance() then reports this one hour only
                    trial.execute(action)
                    total = score + trial.performance()["score"]
                    known = following.get(trial.battery_units)
                    if known is None or total > known[0]:
                        following[trial.battery_units] = (total, plan + [action], trial)
            best = following
        return max(best.values(), key=lambda entry: entry[0])[1]
