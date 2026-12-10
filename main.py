"""
main.py - command-line entry point that wires the project's parts together.

Subcommands:
    generate-tables  build the three lookup tables (the agent program) and save them to tables/
    demo             run one episode and print an hour-by-hour trace        (Phase 3)
    experiments      run all evaluation experiments                         (Phase 4)
    gui              open the Tkinter dashboard                             (Phase 5)
    build-report     convert REPORT.md to report.pdf                        (Phase 6)

Run from the project root, e.g.:  python main.py generate-tables
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import table_generator as tg

TABLES_DIR = Path("tables")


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


def cmd_not_ready(phase: int) -> int:
    """Placeholder for subcommands that later phases implement."""
    print(f"This command is implemented in Phase {phase}.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Create the argparse parser with one subcommand per project task."""
    parser = argparse.ArgumentParser(description="Smart Solar Home Battery Manager (table-driven agent)")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-tables", help="build and save the lookup tables")
    gen.add_argument("--depth", type=int, default=3, help="offline search look-ahead in hours (default 3)")
    gen.set_defaults(func=cmd_generate_tables)

    for name, phase in (("demo", 3), ("experiments", 4), ("gui", 5), ("build-report", 6)):
        stub = sub.add_parser(name, help=f"(Phase {phase})")
        stub.set_defaults(func=lambda _args, p=phase: cmd_not_ready(p))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the chosen subcommand. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
