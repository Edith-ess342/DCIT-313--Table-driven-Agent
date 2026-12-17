"""
main.py - command-line entry point that wires the project's parts together.

Subcommands:
    generate-tables  build the three lookup tables (the agent program) and save them to tables/
    demo             run one episode and print an hour-by-hour trace
    experiments      run all evaluation experiments, write results/ and figures/
    gui              open the Tkinter dashboard
    build-report     fill the results into REPORT.md and print report.pdf

Run from the project root, e.g.:  python main.py generate-tables
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import table_generator as tg
from agent import TableDrivenAgent
from home_env import HOURS_PER_DAY, Battery, HomeEnergyEnvironment
from simulation import run_episode

TABLES_DIR = Path("tables")

# Tables an agent can drive the full world with. The manual table is left out because its keys
# describe the mini world (battery, grid) and would never match a 5-sensor percept.
PLAYABLE_TABLES = ("rule_based", "offline_search")


def cmd_generate_tables(args: argparse.Namespace) -> int:
    """Build manual, rule-based and offline-search tables, save them as JSON, print a summary."""
    builders = {
        "manual": tg.manual_table,
        "rule_based": tg.rule_based_table,
        "offline_search": lambda: tg.offline_search_table(depth=args.depth),
    }
    tables: dict[str, dict] = {}
    print(f"{'table':<16}{'rows':>6}{'seconds':>10}  file")
    for name, build in builders.items():
        table, seconds = tg.timed(build)
        path = TABLES_DIR / f"{name}.json"
        tg.save_table(table, path)
        tables[name] = table
        print(f"{name:<16}{len(table):>6}{seconds:>10.3f}  {path.as_posix()}")

    agree = tg.compare_tables(tables["rule_based"], tables["offline_search"])
    total = len(tables["rule_based"])
    print(f"\nrule_based vs offline_search agree on {agree}/{total} states "
          f"({100 * agree / total:.1f}%)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run one episode with a saved table; print an hour-by-hour trace and a final summary."""
    path = TABLES_DIR / f"{args.table}.json"
    if not path.exists():
        print(f"{path.as_posix()} not found. Run: python main.py generate-tables")
        return 1

    env = HomeEnergyEnvironment(start_hour=args.start_hour, start_battery=args.start_battery)
    agent = TableDrivenAgent(tg.load_table(path))
    print(f"Table: {args.table} ({len(agent.lookup_table)} rows)\n")
    result = run_episode(env, agent, verbose=True)

    print("\n--- Summary ---")
    print(f"money saved       {result['money_saved']:.1f}")
    print(f"net grid cost     {result['grid_cost']:.1f}")
    print(f"blackout hours    {result['blackout_hours']} ({result['unserved_units']} units unserved)")
    print(f"self-sufficiency  {result['self_sufficiency_percent']:.1f}%")
    print(f"battery wear      {result['wear']:.1f}")
    print(f"score             {result['score']:.1f}")
    print(f"table misses      {result['table_misses']}")
    print("actions           " + ", ".join(f"{a} x{n}" for a, n in result["action_counts"].items()))
    return 0


def cmd_experiments(_args: argparse.Namespace) -> int:
    """Run every experiment, write CSVs, figures and summary.json, print the headline numbers."""
    # Imported here so the other commands do not pay for loading the experiments.
    import experiments

    try:
        experiments.run_all()
    except ImportError as error:
        print(f"{error}\nInstall the requirements first: pip install -r requirements.txt")
        return 1
    return 0


def cmd_gui(_args: argparse.Namespace) -> int:
    """Open the dashboard window; explain what to do when it cannot be opened."""
    try:
        import gui  # imported here because some Python installs come without tkinter
    except ImportError:
        print("Tkinter is missing. On Linux run: sudo apt install python3-tk\n"
              "On Windows re-run the Python installer and tick 'tcl/tk and IDLE'.")
        return 1
    try:
        gui.run()
    except FileNotFoundError as error:
        print(f"{error.filename} not found. Run: python main.py generate-tables")
        return 1
    return 0


def cmd_build_report(_args: argparse.Namespace) -> int:
    """Fill the results into the report template; write REPORT.md and report.pdf."""
    import report_builder  # imported here because only this command needs the markdown package

    try:
        report_builder.build()
    except ImportError as error:
        print(f"{error}\nInstall the requirements first: pip install -r requirements.txt")
        return 1
    except RuntimeError as error:
        print(error)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argparse parser with one subcommand per project task."""
    parser = argparse.ArgumentParser(description="Smart Solar Home Battery Manager (table-driven agent)")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-tables", help="build and save the lookup tables")
    gen.add_argument("--depth", type=int, default=3, help="offline search look-ahead in hours (default 3)")
    gen.set_defaults(func=cmd_generate_tables)

    demo = sub.add_parser("demo", help="run one 48-hour episode and print every hour")
    demo.add_argument("--table", choices=PLAYABLE_TABLES, default="rule_based")
    demo.add_argument("--start-hour", type=int, choices=range(HOURS_PER_DAY), default=0, metavar="0-23")
    demo.add_argument("--start-battery", choices=[level.name for level in Battery], default="HALF")
    demo.set_defaults(func=cmd_demo)

    exp = sub.add_parser("experiments", help="run all experiments, write results/ and figures/")
    exp.set_defaults(func=cmd_experiments)

    gui_parser = sub.add_parser("gui", help="open the dashboard window")
    gui_parser.set_defaults(func=cmd_gui)

    report = sub.add_parser("build-report", help="create REPORT.md and report.pdf from the results")
    report.set_defaults(func=cmd_build_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the chosen subcommand. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
