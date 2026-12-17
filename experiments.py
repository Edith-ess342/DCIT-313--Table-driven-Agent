"""
experiments.py - the EVALUATION of the agent: how good is it, and where does it break?

Each experiment has a data function (e1_..., e2_...) that returns plain rows, and most have a
plot_... function that draws them. run_all() writes the rows to results/*.csv, the charts to
figures/*.png and the headline numbers to results/summary.json. The report takes every number
from those files, so nothing is ever typed by hand.

    E1 exhaustive test over all starting points     E5 partial observability (stuck sensor)
    E2 edge cases                                   E6 non-determinism (clouds, random outages)
    E3 missing table rows                           E7 state-space explosion
    E4 unseen sensor value                          E8 forecast-aware planner vs the tables

E3-E7 are meant to make the agent fail: they demonstrate the limits of a lookup table.
All randomness is seeded. Only the generation times in E7 change from run to run.
"""

from __future__ import annotations

import csv
import itertools
import json
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import table_generator as tg
from agent import ForecastPlanningAgent, GridOnlyAgent, IdleAgent, RandomAgent, TableDrivenAgent
from home_env import (
    ACTIONS,
    HOURS_PER_DAY,
    Battery,
    HomeConfig,
    HomeEnergyEnvironment,
    Tariff,
    build_profile,
)
from simulation import run_episode

Row = dict[str, Any]

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
TABLES_DIR = Path("tables")
TABLE_NAMES = ("rule_based", "offline_search")
METRICS = ("money_saved", "blackout_hours", "score")
METRIC_LABELS = {
    "money_saved": "Money saved",
    "blackout_hours": "Blackout hours",
    "score": "Score",
}


@dataclass(frozen=True)
class Settings:
    """Size of the experiments. The defaults are the real thing; tests use a smaller set."""

    start_hours: Sequence[int] = tuple(range(HOURS_PER_DAY))
    start_levels: Sequence[str] = tuple(level.name for level in Battery)
    removal_percents: Sequence[int] = tuple(range(0, 100, 10))
    removal_seeds: Sequence[int] = tuple(range(5))
    noise_levels: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5)
    noise_seeds: Sequence[int] = tuple(range(100))
    max_houses: int = 5
    measured_houses: int = 2  # tables up to this size are really built, larger ones extrapolated
    battery_levels: Sequence[int] = (5, 10, 15, 20)
    sequence_lengths: Sequence[int] = (1, 2, 3, 6, 12, 24, 48)


# ---------------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------------


def load_tables() -> dict[str, tg.LookupTable]:
    """Load the two full-world tables saved by `python main.py generate-tables`."""
    return {name: tg.load_table(TABLES_DIR / f"{name}.json") for name in TABLE_NAMES}


def mean(values: Iterable[float]) -> float:
    """Average of the values, rounded so the CSV files stay readable."""
    values = list(values)
    return round(sum(values) / len(values), 3)


def metrics_of(result: Row) -> Row:
    """Keep only the three headline metrics of a run_episode() result."""
    return {name: result[name] for name in METRICS}


def average_by(rows: Sequence[Row], keys: Sequence[str], metrics: Sequence[str] = METRICS) -> list[Row]:
    """Group rows by `keys` and average `metrics` in each group (first-seen order)."""
    groups: dict[tuple, list[Row]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    return [
        {
            **dict(zip(keys, group_key)),
            "episodes": len(group),
            **{metric: mean(row[metric] for row in group) for metric in metrics},
        }
        for group_key, group in groups.items()
    ]


def all_starts(settings: Settings) -> list[tuple[int, str]]:
    """Every (start hour, start battery level) combination: 24 x 5 = 120 by default."""
    return list(itertools.product(settings.start_hours, settings.start_levels))


# ---------------------------------------------------------------------------------------------
# E1 - exhaustive test
# ---------------------------------------------------------------------------------------------


def e1_exhaustive(tables: dict[str, tg.LookupTable], settings: Settings) -> list[Row]:
    """Run every agent from every possible starting point; one row per episode."""
    rows = []
    for index, (hour, battery) in enumerate(all_starts(settings)):
        agents = {name: TableDrivenAgent(table) for name, table in tables.items()}
        # A different seed per episode, so "random" is not one lucky or unlucky sequence.
        agents |= {"grid_only": GridOnlyAgent(), "random": RandomAgent(index), "idle": IdleAgent()}
        for name, agent in agents.items():
            result = run_episode(HomeEnergyEnvironment(start_hour=hour, start_battery=battery), agent)
            rows.append(
                {"agent": name, "start_hour": hour, "start_battery": battery, **metrics_of(result)}
            )
    return rows


def coverage(table: tg.LookupTable) -> int:
    """Count how many of the 180 states have a valid action in the table."""
    return sum(1 for state in tg.all_states() if table.get(state) in ACTIONS)


# ---------------------------------------------------------------------------------------------
# E2 - edge cases
# ---------------------------------------------------------------------------------------------


def e2_edge_cases(tables: dict[str, tg.LookupTable]) -> list[Row]:
    """Run hand-picked difficult situations, only for the hours that matter."""
    # In the default world the sun is already weak at peak time, so the sunny-peak case needs a
    # world whose expensive hours fall at midday.
    sunny_peak = replace(
        HomeConfig(),
        tariff_profile=build_profile(
            [(0, 10, Tariff.OFF_PEAK), (10, 14, Tariff.PEAK), (14, 24, Tariff.OFF_PEAK)]
        ),
    )
    # name -> (environment arguments, hours to run)
    scenarios: dict[str, tuple[Row, int]] = {
        "EMPTY battery when outage starts": (dict(start_hour=19, start_battery="EMPTY"), 2),
        "FULL battery at sunny peak": (
            dict(config=sunny_peak, start_hour=10, start_battery="FULL", outage_schedule=()),
            4,
        ),
        "Night outage, no sun": (
            dict(start_hour=22, start_battery="HALF", outage_schedule=((1, 0, 4),)),
            6,
        ),
    }
    rows = []
    for scenario, (arguments, hours) in scenarios.items():
        for name in (*tables, "grid_only"):
            agent = TableDrivenAgent(tables[name]) if name in tables else GridOnlyAgent()
            result = run_episode(HomeEnergyEnvironment(**arguments), agent, max_steps=hours)
            actions = " > ".join(step.record.action for step in result["trace"])
            rows.append(
                {
                    "scenario": scenario,
                    "agent": name,
                    "hours": hours,
                    **metrics_of(result),
                    "actions": actions,
                }
            )
    return rows


# ---------------------------------------------------------------------------------------------
# E3 - missing rows
# ---------------------------------------------------------------------------------------------


def remove_rows(table: tg.LookupTable, percent: int, seed: int) -> tg.LookupTable:
    """Return a copy of the table with `percent` % of its rows deleted at random.

    With the same seed, a higher percentage deletes the same rows plus more. The curve therefore
    shows the effect of losing more rows, not of losing different ones.
    """
    states = sorted(table)
    random.Random(seed).shuffle(states)
    removed = set(states[: len(states) * percent // 100])
    return {state: action for state, action in table.items() if state not in removed}


def e3_missing_rows(tables: dict[str, tg.LookupTable], settings: Settings) -> list[Row]:
    """Delete more and more rows; average over several random deletions and all start hours."""
    rows = []
    for name, percent, seed in itertools.product(
        tables, settings.removal_percents, settings.removal_seeds
    ):
        agent = TableDrivenAgent(remove_rows(tables[name], percent, seed))
        for hour in settings.start_hours:
            result = run_episode(HomeEnergyEnvironment(start_hour=hour), agent)
            rows.append(
                {
                    "agent": name,
                    "removed_percent": percent,
                    **metrics_of(result),
                    "table_misses": result["table_misses"],
                }
            )
    return average_by(rows, ("agent", "removed_percent"), (*METRICS, "table_misses"))


# ---------------------------------------------------------------------------------------------
# E4 - a sensor value the table has never seen
# ---------------------------------------------------------------------------------------------


class SuperPeakEnvironment(HomeEnergyEnvironment):
    """A world whose tariff sensor reports the new value SUPER_PEAK instead of PEAK."""

    def percept(self) -> tuple[str, ...]:
        """Return the normal percept with PEAK renamed to SUPER_PEAK."""
        battery, solar, demand, tariff, grid = super().percept()
        return (battery, solar, demand, "SUPER_PEAK" if tariff == "PEAK" else tariff, grid)


def e4_unseen_value(tables: dict[str, tg.LookupTable]) -> list[Row]:
    """Compare the normal world with a higher peak price that the table does / does not recognise.

    The middle case matters: it separates the cost of the higher price itself from the damage
    caused by the table misses.
    """
    default = HomeConfig()
    expensive = replace(default, prices={**default.prices, Tariff.PEAK: default.super_peak_price})
    cases: dict[str, tuple[type[HomeEnergyEnvironment], HomeConfig]] = {
        "normal tariff": (HomeEnergyEnvironment, default),
        "super-peak price, sensor says PEAK": (HomeEnergyEnvironment, expensive),
        "super-peak price, sensor says SUPER_PEAK": (SuperPeakEnvironment, expensive),
    }
    rows = []
    for name, table in tables.items():
        for case, (environment_class, config) in cases.items():
            result = run_episode(environment_class(config), TableDrivenAgent(table))
            rows.append(
                {
                    "agent": name,
                    "case": case,
                    "table_misses": result["table_misses"],
                    "grid_cost": result["grid_cost"],
                    **metrics_of(result),
                }
            )
    return rows


# ---------------------------------------------------------------------------------------------
# E5 - partial observability
# ---------------------------------------------------------------------------------------------


def e5_stuck_sensor(tables: dict[str, tg.LookupTable], settings: Settings) -> list[Row]:
    """Compare a working grid sensor with one that always says ON, over all starting points."""
    rows = []
    for name, mode in itertools.product(tables, ("full", "stuck_grid_sensor")):
        for hour, battery in all_starts(settings):
            env = HomeEnergyEnvironment(start_hour=hour, start_battery=battery, observability=mode)
            result = run_episode(env, TableDrivenAgent(tables[name]))
            rows.append({"agent": name, "sensor": mode, **metrics_of(result)})
    return average_by(rows, ("agent", "sensor"))


# ---------------------------------------------------------------------------------------------
# E6 - non-determinism
# ---------------------------------------------------------------------------------------------


def e6_randomness(tables: dict[str, tg.LookupTable], settings: Settings) -> list[Row]:
    """Turn on clouds or random outages (one at a time) and average over many seeds."""
    rows = []
    for source in ("cloud_prob", "random_outage_prob"):
        for name, probability, seed in itertools.product(
            tables, settings.noise_levels, settings.noise_seeds
        ):
            env = HomeEnergyEnvironment(seed=seed, **{source: probability})
            result = run_episode(env, TableDrivenAgent(tables[name]))
            rows.append(
                {"source": source, "agent": name, "probability": probability, **metrics_of(result)}
            )
    return average_by(rows, ("source", "agent", "probability"))


# ---------------------------------------------------------------------------------------------
# E7 - state-space explosion
# ---------------------------------------------------------------------------------------------

StreetTable = dict[tuple[tg.State, ...], tuple[str, ...]]  # one state and one action per house


def build_street_table(houses: int) -> StreetTable:
    """Really build the rule-based table for several houses controlled by one agent."""
    single = tg.rule_based_table()
    return {
        joint: tuple(single[state] for state in joint)
        for joint in itertools.product(single, repeat=houses)
    }


def street_table_bytes(table: StreetTable) -> int:
    """Size of the table as JSON text, in bytes."""
    as_json = {
        "||".join(tg.KEY_SEPARATOR.join(state) for state in joint): actions
        for joint, actions in table.items()
    }
    return len(json.dumps(as_json).encode("utf-8"))


def e7_houses(settings: Settings) -> list[Row]:
    """Table size for 1..max_houses: 180^h rows and 6^h joint actions.

    Small tables are built and measured. Larger ones are extrapolated from the largest measured
    table: time grows with the number of rows, and size with rows x houses (longer rows).
    """
    rows: list[Row] = []
    states = len(tg.all_states())
    for houses in range(1, settings.max_houses + 1):
        count = states**houses
        if houses <= settings.measured_houses:
            start = time.perf_counter()
            table = build_street_table(houses)
            seconds = time.perf_counter() - start
            size, how = street_table_bytes(table), "measured"
            reference = (houses, count, seconds, size)
        else:
            ref_houses, ref_count, ref_seconds, ref_size = reference
            growth = count / ref_count
            seconds, how = ref_seconds * growth, "extrapolated"
            size = round(ref_size * growth * houses / ref_houses)
        rows.append(
            {
                "houses": houses,
                "table_rows": count,
                "joint_actions": len(ACTIONS) ** houses,
                "generation_seconds": round(seconds, 4),
                "json_bytes": size,
                "source": how,
            }
        )
    return rows


def e7_battery_resolution(settings: Settings) -> list[Row]:
    """Table rows when the battery sensor gets finer, for one and more houses."""
    other_sensors = len(tg.all_states()) // len(Battery)  # 36 combinations without the battery
    return [
        {"battery_levels": levels, "houses": houses, "table_rows": (levels * other_sensors) ** houses}
        for levels in settings.battery_levels
        for houses in (1, 2, 3)
    ]


def e7_percept_sequences(settings: Settings) -> list[Row]:
    """Rows of the textbook table, indexed by the whole percept SEQUENCE: sum of 180^t."""
    states = len(tg.all_states())
    return [
        {"hours": hours, "table_rows": f"{sum(states**t for t in range(1, hours + 1)):.3e}"}
        for hours in settings.sequence_lengths
    ]


# ---------------------------------------------------------------------------------------------
# E8 - forecast-aware planner
# ---------------------------------------------------------------------------------------------


def e8_planner(settings: Settings) -> list[Row]:
    """Run the planner, which knows the outage schedule, from every starting point."""
    rows = []
    for hour, battery in all_starts(settings):
        env = HomeEnergyEnvironment(start_hour=hour, start_battery=battery)
        result = run_episode(env, ForecastPlanningAgent())
        rows.append(
            {"agent": "planner", "start_hour": hour, "start_battery": battery, **metrics_of(result)}
        )
    return rows


# ---------------------------------------------------------------------------------------------
# Charts. Colours come from the colour-blind-safe Okabe-Ito palette, one fixed colour per agent.
# ---------------------------------------------------------------------------------------------

AGENT_COLOURS = {
    "rule_based": "#0072B2",
    "offline_search": "#D55E00",
    "random": "#CC79A7",
    "grid_only": "#7F7F7F",
    "idle": "#B5B5B5",
    "planner": "#009E73",
}


def new_figure(rows: int, columns: int, height: float) -> tuple[Any, Any]:
    """Create a figure sized for A4 page width. Returns (figure, 2-D array of axes)."""
    # Imported here so the experiments' data functions (and tests) work without matplotlib.
    import matplotlib

    matplotlib.use("Agg")  # draw straight to files, no window needed
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt.subplots(rows, columns, figsize=(7.5, height), squeeze=False, layout="constrained")


def save_figure(figure: Any, title: str, path: Path) -> None:
    """Add the title, write the PNG and free the figure's memory."""
    import matplotlib.pyplot as plt

    figure.suptitle(title, fontsize=11, fontweight="bold")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_agent_bars(summary: Sequence[Row], title: str, path: Path) -> None:
    """One panel per metric, one labelled bar per agent (used by E1 and E8)."""
    figure, axes = new_figure(1, len(METRICS), 3.2)
    names = [row["agent"] for row in summary]
    for axis, metric in zip(axes[0], METRICS):
        values = [row[metric] for row in summary]
        bars = axis.barh(names, values, color=[AGENT_COLOURS[name] for name in names])
        axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        axis.margins(x=0.5)  # room for the labels
        axis.invert_yaxis()  # first agent on top
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xlabel(f"{METRIC_LABELS[metric]} (mean)")
        if metric != METRICS[0]:
            axis.set_yticklabels([])
    save_figure(figure, title, path)


def plot_lines(axis: Any, rows: Sequence[Row], x: str, metric: str) -> None:
    """Draw one line per agent on an axis."""
    for name in dict.fromkeys(row["agent"] for row in rows):
        mine = [row for row in rows if row["agent"] == name]
        axis.plot(
            [row[x] for row in mine],
            [row[metric] for row in mine],
            marker="o",
            markersize=4,
            color=AGENT_COLOURS[name],
            label=name,
        )
    axis.set_ylabel(f"{METRIC_LABELS[metric]} (mean)")
    axis.grid(axis="y", alpha=0.3)


def plot_missing_rows(rows: Sequence[Row], path: Path) -> None:
    """E3: score and blackout hours against the share of deleted rows."""
    figure, axes = new_figure(1, 2, 3.0)
    for axis, metric in zip(axes[0], ("score", "blackout_hours")):
        plot_lines(axis, rows, "removed_percent", metric)
        axis.set_xlabel("Table rows removed (%)")
    axes[0][0].legend(frameon=False)
    save_figure(figure, "E3: effect of missing table rows", path)


def plot_stuck_sensor(rows: Sequence[Row], path: Path) -> None:
    """E5: working against stuck grid sensor for both tables."""
    figure, axes = new_figure(1, 2, 3.0)
    names = list(dict.fromkeys(row["agent"] for row in rows))
    # sensor mode -> (legend label, colour, sideways shift of the bar)
    styles = {
        "full": ("working sensor", "#56B4E9", -0.2),
        "stuck_grid_sensor": ("stuck at ON", "#E69F00", 0.2),
    }
    for axis, metric in zip(axes[0], ("score", "blackout_hours")):
        for mode, (label, colour, shift) in styles.items():
            values = [row[metric] for row in rows if row["sensor"] == mode]
            positions = [index + shift for index in range(len(names))]
            bars = axis.bar(positions, values, width=0.38, color=colour, label=label)
            axis.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        axis.set_xticks(range(len(names)), names)
        axis.margins(y=0.15)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_ylabel(f"{METRIC_LABELS[metric]} (mean)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    save_figure(figure, "E5: grid sensor stuck at ON", path)


def plot_randomness(rows: Sequence[Row], path: Path) -> None:
    """E6: score and blackout hours against the strength of each kind of randomness."""
    figure, axes = new_figure(2, 2, 5.0)
    sources = {
        "cloud_prob": "Cloud probability per hour",
        "random_outage_prob": "Random outage probability per hour",
    }
    for column, (source, label) in enumerate(sources.items()):
        chosen = [row for row in rows if row["source"] == source]
        for line, metric in enumerate(("score", "blackout_hours")):
            axis = axes[line][column]
            if column > 0:
                axis.sharey(axes[line][0])  # same scale, so the two sources can be compared
            plot_lines(axis, chosen, "probability", metric)
            axis.set_xlabel(label)
    axes[0][0].legend(frameon=False)
    save_figure(figure, "E6: effect of randomness", path)


def plot_explosion(
    houses: Sequence[Row], resolution: Sequence[Row], sequences: Sequence[Row], path: Path
) -> None:
    """E7: three ways in which the number of table rows explodes (log scale)."""
    figure, axes = new_figure(1, 3, 3.2)
    first, second, third = axes[0]
    blue = AGENT_COLOURS["rule_based"]

    first.plot([r["houses"] for r in houses], [r["table_rows"] for r in houses], marker="o", color=blue)
    first.set_xticks([r["houses"] for r in houses])
    first.set_xlabel("Houses")
    first.set_ylabel("Table rows (log scale)")

    for count, shade in ((1, "#9ECAE1"), (2, "#4292C6"), (3, "#08519C")):
        mine = [r for r in resolution if r["houses"] == count]
        second.plot(
            [r["battery_levels"] for r in mine],
            [r["table_rows"] for r in mine],
            marker="o",
            color=shade,
            label="1 house" if count == 1 else f"{count} houses",
        )
    second.set_xlabel("Battery sensor levels")
    second.legend(frameon=False, fontsize=8, loc="center", bbox_to_anchor=(0.6, 0.24))

    third.plot(
        [r["hours"] for r in sequences],
        [float(r["table_rows"]) for r in sequences],
        marker="o",
        color=blue,
    )
    third.set_xlabel("Hours of percept history")

    for axis in axes[0]:
        axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.3)
    save_figure(figure, "E7: state-space explosion", path)


# ---------------------------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------------------------


def write_csv(rows: Sequence[Row], path: Path) -> None:
    """Write rows to a CSV file; the first row's keys become the header."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_data(settings: Settings = Settings()) -> dict[str, list[Row]]:
    """Run every experiment. Returns CSV file name (without .csv) -> rows."""
    tables = load_tables()
    e1, e8 = e1_exhaustive(tables, settings), e8_planner(settings)
    e1_tables_only = [row for row in e1 if row["agent"] in TABLE_NAMES]
    return {
        "e1_exhaustive": e1,
        "e1_summary": average_by(e1, ("agent",)),
        "e2_edge_cases": e2_edge_cases(tables),
        "e3_missing_rows": e3_missing_rows(tables, settings),
        "e4_unseen_value": e4_unseen_value(tables),
        "e5_stuck_sensor": e5_stuck_sensor(tables, settings),
        "e6_randomness": e6_randomness(tables, settings),
        "e7_houses": e7_houses(settings),
        "e7_battery_resolution": e7_battery_resolution(settings),
        "e7_percept_sequences": e7_percept_sequences(settings),
        "e8_planner": e8,
        "e8_summary": average_by(e1_tables_only + e8, ("agent",)),
    }


def clean_starts(rows: Sequence[Row], agent: str) -> int:
    """Number of starting points from which an agent had no blackout at all."""
    return sum(1 for row in rows if row["agent"] == agent and row["blackout_hours"] == 0)


def build_summary(data: dict[str, list[Row]]) -> Row:
    """Collect the headline numbers of all experiments for summary.json."""
    agents = [row["agent"] for row in data["e1_summary"]]
    removed = [row["removed_percent"] for row in data["e3_missing_rows"]]
    extremes = (min(removed), max(removed))
    return {
        "valid_states_per_table": {name: coverage(table) for name, table in load_tables().items()},
        "e1_mean_by_agent": data["e1_summary"],
        "e1_starts_without_blackout": {a: clean_starts(data["e1_exhaustive"], a) for a in agents},
        "e3_first_and_last": [r for r in data["e3_missing_rows"] if r["removed_percent"] in extremes],
        "e4_unseen_value": data["e4_unseen_value"],
        "e5_stuck_sensor": data["e5_stuck_sensor"],
        "e6_randomness": data["e6_randomness"],
        "e7_houses": data["e7_houses"],
        "e8_mean_by_agent": data["e8_summary"],
        "e8_planner_starts_without_blackout": clean_starts(data["e8_planner"], "planner"),
    }


def draw_figures(data: dict[str, list[Row]], folder: Path) -> None:
    """Draw every chart from the collected data."""
    plot_agent_bars(
        data["e1_summary"], "E1: average over all starting points", folder / "e1_exhaustive.png"
    )
    plot_missing_rows(data["e3_missing_rows"], folder / "e3_missing_rows.png")
    plot_stuck_sensor(data["e5_stuck_sensor"], folder / "e5_stuck_sensor.png")
    plot_randomness(data["e6_randomness"], folder / "e6_randomness.png")
    plot_explosion(
        data["e7_houses"],
        data["e7_battery_resolution"],
        data["e7_percept_sequences"],
        folder / "e7_explosion.png",
    )
    plot_agent_bars(
        data["e8_summary"], "E8: tables against a planner with a forecast", folder / "e8_planner.png"
    )


def print_table(title: str, rows: Sequence[Row]) -> None:
    """Print rows as an aligned text table."""
    print(f"\n{title}")
    widths = {key: max(len(key), *(len(str(row[key])) for row in rows)) for key in rows[0]}
    print("  ".join(key.ljust(width) for key, width in widths.items()))
    for row in rows:
        print("  ".join(str(row[key]).ljust(width) for key, width in widths.items()))


def run_all(
    settings: Settings = Settings(),
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> Row:
    """Run all experiments, write every output file, print a short summary and return it."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    data = collect_data(settings)
    for name, rows in data.items():
        write_csv(rows, results_dir / f"{name}.csv")
    summary = build_summary(data)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for name in (
        "e1_summary",
        "e2_edge_cases",
        "e3_missing_rows",
        "e4_unseen_value",
        "e5_stuck_sensor",
        "e6_randomness",
        "e7_houses",
        "e8_summary",
    ):
        # The long action lists stay in the CSV.
        print_table(name, [{k: v for k, v in row.items() if k != "actions"} for row in data[name]])
    print("\nStarts without any blackout:", summary["e1_starts_without_blackout"])
    print("Planner starts without any blackout:", summary["e8_planner_starts_without_blackout"])

    draw_figures(data, figures_dir)
    print(f"\nWrote {results_dir.as_posix()}/ and {figures_dir.as_posix()}/")
    return summary
