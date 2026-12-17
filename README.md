# Smart Solar Home Battery Manager

A **table-driven agent** that decides, every hour, where the electricity of a house with solar panels
and a battery should go. It looks each situation up in a table of 180 states. The project also shows
where this kind of agent fails.

The full write-up is in [report.pdf](report.pdf) (text version: [REPORT.md](REPORT.md)).

## Setup

Python 3.10 or newer is needed. Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dashboard uses Tkinter, which comes with Python on Windows. On Linux you may need
`sudo apt install python3-tk`.

## Commands

Run these from the project folder.

| Command | What it does |
|---|---|
| `python main.py gui` | opens the live dashboard, with switches that break the agent |
| `python main.py demo` | prints a 48-hour run, hour by hour |
| `python main.py generate-tables` | rebuilds the lookup tables in `tables/` |
| `python main.py experiments` | runs all experiments, writes `results/` and `figures/` |
| `python main.py build-report` | fills the results into the report, writes `REPORT.md` and `report.pdf` |
| `python -m unittest discover tests` | runs all tests |

`demo` also accepts `--table offline_search`, `--start-hour 19` and `--start-battery EMPTY`.

After changing `HomeConfig` or the rules, run `generate-tables`, `experiments` and `build-report`
in that order. Edit the report's text in `report_template.md`, not in `REPORT.md`, which is
overwritten. `build-report` needs Microsoft Edge, Google Chrome or LibreOffice to create the PDF.

## Files

| File | Role |
|---|---|
| `home_env.py` | the environment: the house, the clock and the score |
| `table_generator.py` | three ways of building the lookup table |
| `agent.py` | the table-driven agent, simple baselines and a planning agent |
| `simulation.py` | the loop that connects agent and environment |
| `experiments.py` | the evaluation |
| `gui.py` | the dashboard |
| `report_builder.py`, `report_template.md` | the report |
| `main.py` | the command line |
