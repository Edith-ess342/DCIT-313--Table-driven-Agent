"""
gui.py - a live VIEW of the agent-environment loop (Tkinter dashboard).

The dashboard contains no simulation or decision logic of its own. Each animation step calls
simulation.step_episode(), the same function the experiments use, and then draws what happened:

    picture   the true world: weather, battery charge, energy flows, outages and blackouts
    panel     what the agent SAW (its sensors), the table row it used, and the running totals
    controls  start / pause / step / reset, speed, table, starting point
    break it  switches that expose the weaknesses of a lookup table

The picture and the panel can disagree: with the "stuck grid sensor" switch on, the picture shows
the grid down while the agent's sensor still says ON.

Run from the project root:  python main.py gui
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Optional

from agent import TableDrivenAgent
from experiments import TABLE_NAMES, load_tables, remove_rows
from home_env import HOURS_PER_DAY, Battery, Grid, HomeEnergyEnvironment, HourRecord, Solar
from simulation import TraceStep, step_episode

# Strength of the "break it" switches.
REMOVED_PERCENT = 50
RANDOM_CLOUD_PROB = 0.3
RANDOM_OUTAGE_PROB = 0.2
BREAK_IT_SEED = 1  # fixed, so a demonstration looks the same every time

SENSOR_LABELS = ("Battery", "Solar", "Demand", "Tariff", "Grid")

# Canvas layout: (x, y) centres of the four things energy can flow between.
CANVAS_WIDTH, CANVAS_HEIGHT = 680, 470
SOLAR_AT = (340, 120)
HOME_AT = (340, 300)
BATTERY_AT = (590, 300)
GRID_AT = (90, 300)
GROUND_Y = 360

COLOURS = {
    "day": "#CFE8F7",
    "night": "#1E2A44",
    "blackout": "#B3261E",
    "ground": "#7FA66A",
    "solar": "#E69F00",
    "battery": "#009E73",
    "grid": "#0072B2",
    "off": "#8A8A8A",
}


class Dashboard:
    """The window: owns the widgets, one environment and one agent."""

    def __init__(self, root: tk.Tk) -> None:
        """Build the window inside `root` and show the start of an episode."""
        self.root = root
        self.tables = load_tables()
        self.running = False
        self._next_step_id: Optional[str] = None  # pending root.after() calls, so that
        self._flash_id: Optional[str] = None  # they can be cancelled

        # User choices. Tkinter variables keep themselves in sync with their widgets.
        self.table_name = tk.StringVar(value=TABLE_NAMES[0])
        self.start_hour = tk.StringVar(value="0")
        self.start_battery = tk.StringVar(value=Battery.HALF.name)
        self.steps_per_second = tk.DoubleVar(value=2.0)
        self.delete_rows = tk.BooleanVar(value=False)
        self.stuck_sensor = tk.BooleanVar(value=False)
        self.randomness = tk.BooleanVar(value=False)

        root.title("Smart Solar Home Battery Manager")
        root.resizable(False, False)
        self.canvas = tk.Canvas(root, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=(10, 5), pady=10)
        self._build_panel()
        self._build_controls()
        self.reset()

    # ----- building the window ---------------------------------------------------------------

    def _build_panel(self) -> None:
        """Create the read-only panel on the right."""
        panel = ttk.Frame(self.root)
        panel.grid(row=0, column=1, sticky="n", padx=(5, 10), pady=10)
        self.values: dict[str, ttk.Label] = {}
        sections = {
            "What the agent sees": SENSOR_LABELS,
            "What the table says": ("State key", "Action"),
            "Totals": ("Time", "Money saved", "Blackout hours", "Score", "Table misses"),
        }
        for title, names in sections.items():
            box = ttk.LabelFrame(panel, text=title, padding=8)
            box.pack(fill="x", pady=(0, 8))
            for row, name in enumerate(names):
                ttk.Label(box, text=name, width=14).grid(row=row, column=0, sticky="nw")
                value = ttk.Label(box, width=26, wraplength=180, font=("Segoe UI", 9, "bold"))
                value.grid(row=row, column=1, sticky="w")
                self.values[name] = value
        self.status = ttk.Label(panel, wraplength=290)
        self.status.pack(fill="x")

    def _build_controls(self) -> None:
        """Create the buttons, selectors and "break it" switches at the bottom."""
        bar = ttk.Frame(self.root)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))

        run_box = ttk.LabelFrame(bar, text="Run", padding=6)
        run_box.pack(side="left", fill="y", padx=(0, 8))
        for text, command in (
            ("Start", self.start),
            ("Pause", self.pause),
            ("Step", self.step),
            ("Reset", self.reset),
        ):
            ttk.Button(run_box, text=text, command=command, width=7).pack(side="left", padx=2)
        ttk.Label(run_box, text="Speed").pack(side="left", padx=(8, 2))
        ttk.Scale(run_box, from_=0.5, to=10, variable=self.steps_per_second, length=90).pack(side="left")

        setup_box = ttk.LabelFrame(bar, text="Setup (restarts the episode)", padding=6)
        setup_box.pack(side="left", fill="y", padx=(0, 8))
        hours = [str(hour) for hour in range(HOURS_PER_DAY)]
        levels = [level.name for level in Battery]
        for text, variable, choices, width in (
            ("Table", self.table_name, TABLE_NAMES, 13),
            ("Hour", self.start_hour, hours, 3),
            ("Battery", self.start_battery, levels, 7),
        ):
            ttk.Label(setup_box, text=text).pack(side="left", padx=(4, 2))
            selector = ttk.Combobox(
                setup_box, textvariable=variable, values=choices, width=width, state="readonly"
            )
            selector.pack(side="left")
            selector.bind("<<ComboboxSelected>>", lambda _event: self.reset())

        break_box = ttk.LabelFrame(bar, text="Break it (restarts the episode)", padding=6)
        break_box.pack(side="left", fill="y")
        for text, variable in (
            (f"Delete {REMOVED_PERCENT}% of rows", self.delete_rows),
            ("Stuck grid sensor", self.stuck_sensor),
            ("Random weather/outages", self.randomness),
        ):
            ttk.Checkbutton(break_box, text=text, variable=variable, command=self.reset).pack(
                side="left", padx=4
            )

    # ----- controls --------------------------------------------------------------------------

    def reset(self) -> None:
        """Start a new episode with the current setup and "break it" switches."""
        self.pause()
        self._cancel_flash()
        table = self.tables[self.table_name.get()]
        if self.delete_rows.get():
            table = remove_rows(table, REMOVED_PERCENT, BREAK_IT_SEED)
        noisy = self.randomness.get()
        self.env = HomeEnergyEnvironment(
            start_hour=int(self.start_hour.get()),
            start_battery=self.start_battery.get(),
            observability="stuck_grid_sensor" if self.stuck_sensor.get() else "full",
            cloud_prob=RANDOM_CLOUD_PROB if noisy else 0.0,
            random_outage_prob=RANDOM_OUTAGE_PROB if noisy else 0.0,
            seed=BREAK_IT_SEED,
        )
        self.agent = TableDrivenAgent(table)
        self.agent.connect(self.env)
        self.last_step: Optional[TraceStep] = None
        self.status.config(text=f"Ready. The table has {len(table)} rows.")
        self.refresh()

    def start(self) -> None:
        """Run the episode automatically until it ends or Pause is pressed."""
        if not self.running and not self.env.done:
            self.running = True
            self._run()

    def pause(self) -> None:
        """Stop the automatic run; Step and Start continue from the same hour."""
        self.running = False
        if self._next_step_id is not None:
            self.root.after_cancel(self._next_step_id)
            self._next_step_id = None

    def _run(self) -> None:
        """Play one hour, then ask Tkinter to call this method again a little later.

        root.after() is used instead of a thread or a sleep, so the window stays responsive.
        """
        self._next_step_id = None
        self.step()
        if self.running:
            delay_ms = int(1000 / self.steps_per_second.get())
            self._next_step_id = self.root.after(delay_ms, self._run)

    def step(self) -> None:
        """Play exactly one hour and draw it."""
        if self.env.done:
            return
        misses_before = self.agent.table_misses
        self.last_step = step_episode(self.env, self.agent)
        record = self.last_step.record

        if record.blackout:
            message = f"BLACKOUT: {record.unserved} of {record.demand_units} units not supplied."
        elif self.agent.table_misses > misses_before:
            message = "This state is not in the table, so the default action was used."
        else:
            message = "The action was found in the table."
        if self.env.done:
            self.pause()
            message += " The episode has ended; press Reset to run again."
        self.status.config(text=message)
        self.refresh()
        if record.blackout:
            self._flash()

    # ----- drawing ---------------------------------------------------------------------------

    def refresh(self) -> None:
        """Redraw the picture and the panel from the current simulation objects."""
        self._update_panel()
        self._draw_world()

    def _update_panel(self) -> None:
        """Show the sensors, the table lookup and the totals."""
        # After a step we show the hour just played, so the sensors match the action beside them.
        percept = self.last_step.percept if self.last_step else self.env.percept()
        for name, reading in zip(SENSOR_LABELS, percept):
            self.values[name].config(text=reading)
        self.values["State key"].config(text=", ".join(percept))
        self.values["Action"].config(text=self.last_step.record.action if self.last_step else "-")

        totals = self.env.performance()
        day, hour = self._shown_time()
        self.values["Time"].config(text=f"Day {day + 1}, {hour:02d}:00")
        self.values["Money saved"].config(text=f"{totals['money_saved']:.1f}")
        self.values["Blackout hours"].config(text=str(totals["blackout_hours"]))
        self.values["Score"].config(text=f"{totals['score']:.1f}")
        self.values["Table misses"].config(text=str(self.agent.table_misses))

    def _shown_time(self) -> tuple[int, int]:
        """(day, hour) of the hour on screen: the last one played, or the first one to come."""
        if self.last_step:
            return self.last_step.record.day, self.last_step.record.hour_of_day
        return self.env.day, self.env.hour_of_day

    def _draw_world(self) -> None:
        """Draw the true state of the world, plus the energy flows of the hour just played."""
        record = self.last_step.record if self.last_step else None
        solar = record.solar if record else self.env.solar
        grid = record.grid if record else self.env.grid
        blackout = record is not None and record.blackout

        self.canvas.delete("all")
        self._draw_sky(solar)
        self._draw_solar_panel()
        self._draw_grid(grid)
        self._draw_home(blackout)
        self._draw_battery()
        if record:
            self._draw_flows(record)
        if blackout:
            self.canvas.create_rectangle(0, 0, CANVAS_WIDTH, 40, fill=COLOURS["blackout"], outline="")
            self.canvas.create_text(
                CANVAS_WIDTH / 2, 20, text="BLACKOUT", fill="white", font=("Segoe UI", 18, "bold")
            )

    def _draw_sky(self, solar: Solar) -> None:
        """Sky and weather. It is daytime whenever the clear-sky profile has any sun."""
        _, hour = self._shown_time()
        daytime = self.env.config.solar_profile[hour] > Solar.NONE
        self.canvas.create_rectangle(
            0, 0, CANVAS_WIDTH, GROUND_Y, fill=COLOURS["day" if daytime else "night"], outline="", tags="sky"
        )
        self.canvas.create_rectangle(
            0, GROUND_Y, CANVAS_WIDTH, CANVAS_HEIGHT, fill=COLOURS["ground"], outline=""
        )
        x, y = 90, 100
        if not daytime:
            # A moon is a pale disc with a sky-coloured disc covering one side.
            self.canvas.create_oval(x - 28, y - 28, x + 28, y + 28, fill="#F4F1D0", outline="")
            self.canvas.create_oval(
                x - 12, y - 34, x + 40, y + 20, fill=COLOURS["night"], outline="", tags="sky"
            )
            return
        if solar > Solar.NONE:
            radius = 36 if solar == Solar.STRONG else 26
            self.canvas.create_oval(
                x - radius, y - radius, x + radius, y + radius, fill="#FFC62E", outline=""
            )
        if solar < Solar.STRONG:
            for dx, dy, size in ((-5, 18, 20), (20, 8, 26), (46, 18, 20)):
                self.canvas.create_oval(
                    x + dx - size, y + dy - size, x + dx + size, y + dy + size, fill="white", outline=""
                )

    def _draw_solar_panel(self) -> None:
        """The panel is drawn above the house so the flow to the home is visible."""
        x, y = SOLAR_AT
        self.canvas.create_rectangle(x - 55, y - 25, x + 55, y + 25, fill="#24467A", outline="white", width=2)
        for dx in (-18, 18):
            self.canvas.create_line(x + dx, y - 25, x + dx, y + 25, fill="white")
        self.canvas.create_line(x - 55, y, x + 55, y, fill="white")
        self._caption(x, y - 38, "Solar panels")

    def _draw_home(self, blackout: bool) -> None:
        """The house; its windows go dark during a blackout."""
        x, y = HOME_AT
        self.canvas.create_rectangle(x - 55, y - 25, x + 55, GROUND_Y, fill="#F3E3C8", outline="#5B4636")
        self.canvas.create_polygon(
            x - 70, y - 25, x, y - 75, x + 70, y - 25, fill="#A4553C", outline="#5B4636"
        )
        light = "#2B2B2B" if blackout else "#FFE27A"
        for dx in (-32, 12):
            self.canvas.create_rectangle(
                x + dx, y - 8, x + dx + 20, y + 14, fill=light, outline="#5B4636"
            )
        self.canvas.create_rectangle(x - 9, y + 25, x + 9, GROUND_Y, fill="#5B4636", outline="")
        self._caption(x, GROUND_Y + 14, "Home", on_ground=True)

    def _draw_battery(self) -> None:
        """The battery, filled in proportion to the energy stored now."""
        x, y = BATTERY_AT
        top, bottom = y - 60, GROUND_Y
        stored, capacity = self.env.battery_units, self.env.config.battery_capacity_units
        self.canvas.create_rectangle(x - 12, top - 8, x + 12, top, fill="#555555", outline="")
        self.canvas.create_rectangle(x - 32, top, x + 32, bottom, fill="#EEEEEE", outline="#555555", width=3)
        if stored > 0:
            fill_top = bottom - 4 - (bottom - top - 8) * stored / capacity
            self.canvas.create_rectangle(
                x - 28, fill_top, x + 28, bottom - 4, fill=COLOURS["battery"], outline=""
            )
        self._caption(x, GROUND_Y + 14, f"Battery {stored}/{capacity}", on_ground=True)

    def _draw_grid(self, grid: Grid) -> None:
        """The power line; grey and crossed out during an outage."""
        x, _ = GRID_AT
        up = grid == Grid.ON
        colour = COLOURS["grid"] if up else COLOURS["off"]
        top = GROUND_Y - 120
        for x1, y1, x2, y2 in (
            (x - 25, GROUND_Y, x, top),
            (x + 25, GROUND_Y, x, top),
            (x - 30, top + 25, x + 30, top + 25),
            (x - 22, top + 50, x + 22, top + 50),
            (x - 17, GROUND_Y - 40, x + 17, GROUND_Y - 40),
        ):
            self.canvas.create_line(x1, y1, x2, y2, fill=colour, width=4)
        if not up:
            for slope in (-1, 1):
                self.canvas.create_line(
                    x - 35, 300 - 35 * slope, x + 35, 300 + 35 * slope, fill=COLOURS["blackout"], width=7
                )
        self._caption(x, GROUND_Y + 14, "Grid" if up else "Grid OUTAGE", on_ground=True)

    def _draw_flows(self, r: HourRecord) -> None:
        """One labelled arrow for every energy flow that really happened this hour."""
        solar_x, solar_y = SOLAR_AT
        home_x, home_y = HOME_AT
        battery_x, battery_y = BATTERY_AT
        grid_x, grid_y = GRID_AT
        under = GROUND_Y + 50  # grid <-> battery passes below the house
        below_battery, below_grid = (battery_x, GROUND_Y + 28), (grid_x, GROUND_Y + 28)
        flows = (
            (r.solar_to_home, "solar", [(solar_x, solar_y + 28), (home_x, home_y - 78)]),
            (r.solar_to_battery, "solar", [(solar_x + 60, solar_y + 10), (battery_x - 10, battery_y - 74)]),
            (r.solar_sold, "solar", [(solar_x - 60, solar_y + 10), (grid_x + 12, battery_y - 66)]),
            (r.battery_to_home, "battery", [(battery_x - 38, battery_y), (home_x + 62, home_y)]),
            (r.grid_to_home, "grid", [(grid_x + 38, grid_y), (home_x - 62, home_y)]),
            (
                r.battery_sold,
                "battery",
                [below_battery, (battery_x, under), (grid_x, under), below_grid],
            ),
            (
                r.grid_to_battery,
                "grid",
                [below_grid, (grid_x, under), (battery_x, under), below_battery],
            ),
        )
        for units, colour, points in flows:
            if units > 0:
                self._arrow(points, units, COLOURS[colour])

    def _arrow(self, points: list[tuple[float, float]], units: int, colour: str) -> None:
        """Draw an arrow through `points`; thicker and labelled for more energy."""
        # A white line underneath keeps the arrow visible on both the day and the night sky.
        for line_colour, extra in (("white", 4), (colour, 0)):
            self.canvas.create_line(
                *points, fill=line_colour, width=3 + 2 * units + extra, arrow="last", arrowshape=(16, 20, 8)
            )
        middle = len(points) // 2
        (x1, y1), (x2, y2) = points[middle - 1], points[middle]
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        self.canvas.create_oval(x - 13, y - 13, x + 13, y + 13, fill="white", outline=colour, width=2)
        self.canvas.create_text(x, y, text=str(units), fill="black", font=("Segoe UI", 10, "bold"))

    def _caption(self, x: float, y: float, text: str, on_ground: bool = False) -> None:
        """Write a name under or over a drawing, in a colour that fits the background."""
        _, hour = self._shown_time()
        night = self.env.config.solar_profile[hour] == Solar.NONE
        colour = "white" if night and not on_ground else "black"
        self.canvas.create_text(x, y, text=text, fill=colour, font=("Segoe UI", 10, "bold"))

    # ----- blackout flash --------------------------------------------------------------------

    def _flash(self) -> None:
        """Turn the sky red for a moment, then redraw the normal picture."""
        self._cancel_flash()
        self.canvas.itemconfig("sky", fill=COLOURS["blackout"])
        self._flash_id = self.root.after(200, self._end_flash)

    def _end_flash(self) -> None:
        """Called by Tkinter when the flash is over."""
        self._flash_id = None
        self._draw_world()

    def _cancel_flash(self) -> None:
        """Forget a pending flash, e.g. because the episode was reset."""
        if self._flash_id is not None:
            self.root.after_cancel(self._flash_id)
            self._flash_id = None


def run() -> None:
    """Open the dashboard and block until the window is closed."""
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()
