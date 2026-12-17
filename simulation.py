"""
simulation.py - the MAIN LOOP that connects the agent to its environment.

Every simulated hour follows the same cycle:

    percept (sensors) -> perceive -> decide_action -> execute_action (actuators) -> next hour

The demo, the experiments and the tests all run episodes through run_episode(), so every agent is
measured in exactly the same way.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

from agent import TableDrivenAgent
from home_env import HomeEnergyEnvironment, HourRecord

# Performance figures copied from environment.performance() into the result.
RESULT_METRICS = (
    "money_saved",
    "grid_cost",
    "unserved_units",
    "blackout_hours",
    "self_sufficiency_percent",
    "wear",
    "score",
)


@dataclass(frozen=True)
class TraceStep:
    """One hour of an episode: what the agent SAW and what really HAPPENED.

    Both are kept because they can differ when a sensor is faulty (partial observability).
    """

    percept: tuple[str, ...]
    record: HourRecord


def step_episode(env: HomeEnergyEnvironment, agent: TableDrivenAgent) -> TraceStep:
    """Play one hour: percept -> perceive -> decide_action -> execute_action.

    This is the whole agent-environment cycle. run_episode() repeats it, and the GUI calls it
    once per animation step, so both always behave identically.

    Args:
        env: the world.
        agent: an agent already connected to that world.

    Returns:
        What the agent saw and what happened.
    """
    percept = env.percept()
    agent.perceive(percept)
    action = agent.decide_action()
    return TraceStep(percept, agent.execute_action(action))


def run_episode(
    env: HomeEnergyEnvironment,
    agent: TableDrivenAgent,
    max_steps: Optional[int] = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run one episode from the environment's starting state and report the result.

    Args:
        env: the world; it is reset first, so every run starts from the same situation.
        agent: any agent with the TableDrivenAgent interface.
        max_steps: stop after this many hours; None runs the full episode.
        verbose: print one line per hour.

    Returns:
        A dict with the RESULT_METRICS, table_misses (in this episode only), action_counts
        (action name -> hours) and trace (a list of TraceStep).
    """
    env.reset()
    agent.connect(env)
    misses_before = agent.table_misses  # the agent may already have played other episodes
    trace: list[TraceStep] = []

    while not env.done and (max_steps is None or len(trace) < max_steps):
        # Describe the hour before acting, because executing moves the clock to the next hour.
        description = env.render_text() if verbose else ""
        step = step_episode(env, agent)
        trace.append(step)
        if verbose:
            record = step.record
            warning = f"  *** BLACKOUT: {record.unserved} unserved ***" if record.blackout else ""
            print(f"{description} -> {record.action}{warning}")

    performance = env.performance()
    result: dict[str, Any] = {name: performance[name] for name in RESULT_METRICS}
    result["table_misses"] = agent.table_misses - misses_before
    result["action_counts"] = dict(Counter(step.record.action for step in trace))
    result["trace"] = trace
    return result
