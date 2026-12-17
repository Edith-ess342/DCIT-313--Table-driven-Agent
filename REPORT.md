# Smart Solar Home Battery Manager: a Table-Driven Agent

**DCIT 313 course project**

**Name(s) and student ID(s):** ______________________________

## 1. Introduction and problem statement

A table-driven agent is the simplest kind of intelligent agent. It stores one action for every situation it can meet, and at run time it only looks the answer up (Russell & Norvig, 2021). This project designs, implements and evaluates such an agent, and then shows where the idea stops working.

The agent controls the electricity of a house with solar panels and a home battery. Every hour it decides where the energy should go. It has two goals:

1. **Keep the lights on**, also when the grid fails because of load-shedding.
2. **Keep the electricity bill low**, by using sunshine and avoiding expensive peak-time power.

The goals pull against each other. Energy used now to save money is not there when the next outage starts.

**Main findings.** A table written by simple expert rules works well in the world it was designed for: 0.28 blackout hours on average, against 3.71 for a house that only buys from the grid. The same agent fails quickly when rows are missing, a sensor breaks or outages become random. The table also grows too fast to be used for more than a few houses.

## 2. Environment

The environment is the class `HomeEnergyEnvironment` in `home_env.py`. One step is one hour and one episode is 48 hours. It is fully observable and deterministic unless an experiment switches that off.

### 2.1 Percepts and states

The agent has five sensors. Because it can observe everything that matters in the current hour, the percept is used directly as the state.

| Sensor | Values | Meaning |
|---|---|---|
| Battery | EMPTY, LOW, HALF, HIGH, FULL | 2 energy units per level, 8 units when full |
| Solar | NONE, WEAK, STRONG | 0, 1 or 3 units per hour |
| Demand | LOW, MEDIUM, HIGH | 1, 2 or 3 units per hour |
| Tariff | OFF_PEAK, PEAK | price 1 or 3 per unit |
| Grid | ON, OUTAGE | whether power can be bought or sold |

This gives 5 × 3 × 3 × 2 × 2 = **180 states**. The battery sensor rounds down to a level, so 4 and 5 stored units both read HALF.

### 2.2 Actions

In every hour solar power serves the home first. The action decides what happens to the rest.

| Action | Effect |
|---|---|
| `CHARGE_FROM_SOLAR` | store surplus solar, up to 2 units |
| `CHARGE_FROM_GRID` | buy up to 2 units for the battery |
| `POWER_HOME_FROM_BATTERY` | cover the home's shortfall from the battery, up to 3 units |
| `BUY_FROM_GRID` | buy the shortfall and leave the battery alone |
| `SELL_TO_GRID` | sell surplus solar and up to 2 units from the battery |
| `IDLE` | do nothing; the shortfall is bought automatically |

Any remaining shortfall is bought from the grid. During an outage the grid actions do nothing, so a remaining shortfall is *unserved* and the hour counts as a **blackout hour**. `IDLE` and `BUY_FROM_GRID` have the same effect; `IDLE` is kept as a "do nothing" baseline.

### 2.3 How the world changes

The agent only changes the battery level. A clock that the agent cannot see controls everything else.

| Sensor | Daily profile |
|---|---|
| Solar | WEAK 06–09, STRONG 09–15, WEAK 15–18, otherwise NONE |
| Demand | LOW 00–06, MEDIUM 06–17, HIGH 17–22, LOW 22–24 |
| Tariff | PEAK 17–22, otherwise OFF_PEAK |
| Grid | load-shedding on day 1 at 19–21 and on day 2 at 05–07 |

### 2.4 Performance measure

- **Money saved** = the bill of a house without solar or battery, minus this house's bill. Sold energy earns 1 per unit.
- **Score** = money saved − 50 × unserved units − battery wear (0.2 per unit moved in or out of the battery).

The large penalty makes avoiding blackouts more important than saving money.

## 3. Agent design

### 3.1 State representation and table structure

The table is a Python dictionary. The key is the percept tuple and the value is the name of an action:

```python
{("LOW", "NONE", "LOW", "OFF_PEAK", "ON"): "CHARGE_FROM_GRID", ...}
```

The textbook version of this agent uses the whole *history* of percepts as the key. Here one percept is enough to know the current situation, which keeps the table at 180 rows. Section 5.7 shows what the history version would cost. If a state is missing, the agent uses the default action `BUY_FROM_GRID` and counts a *table miss*.

### 3.2 Three ways to fill the table

**1. By hand.** `manual_table()` has 10 rows typed by a person, for a mini world with only the battery and grid sensors. It is easy to read, but typing and checking 180 rows this way would be slow and error-prone.

**2. With rules.** `rule_based_table()` goes through all 180 states and uses the first rule that matches:

1. Outage → power the home from the battery.
2. Surplus sun and battery not full → store it.
3. Surplus sun, battery full, peak price → sell.
4. Peak price and battery full → power the home from the battery.
5. Off-peak price and battery LOW or EMPTY → charge from the grid.
6. Otherwise → buy from the grid.

**3. With offline search.** `offline_search_table()` tries all 6 × 6 × 6 sequences of three actions from every state in a simulator, and stores the first action of the best one. This is a form of offline training: the exploring happens before the agent is used. The table key contains no clock, so the search has to assume that the next hours look like the current one.

### 3.3 Sample rows

| State (battery, solar, demand, tariff, grid) | rule_based | offline_search |
|---|---|---|
| HIGH, NONE, HIGH, PEAK, OUTAGE | POWER_HOME_FROM_BATTERY | POWER_HOME_FROM_BATTERY |
| HALF, STRONG, MEDIUM, OFF_PEAK, ON | CHARGE_FROM_SOLAR | SELL_TO_GRID |
| FULL, STRONG, MEDIUM, PEAK, ON | SELL_TO_GRID | SELL_TO_GRID |
| FULL, NONE, HIGH, PEAK, ON | POWER_HOME_FROM_BATTERY | POWER_HOME_FROM_BATTERY |
| LOW, NONE, LOW, OFF_PEAK, ON | CHARGE_FROM_GRID | SELL_TO_GRID |
| HIGH, NONE, HIGH, PEAK, ON | BUY_FROM_GRID | POWER_HOME_FROM_BATTERY |

The two full tables agree on only 54 of 180 states. The number of states for each action shows why:

| Action | rule_based | offline_search |
|---|---|---|
| CHARGE_FROM_SOLAR | 16 | 0 |
| CHARGE_FROM_GRID | 14 | 0 |
| POWER_HOME_FROM_BATTERY | 97 | 72 |
| BUY_FROM_GRID | 51 | 64 |
| SELL_TO_GRID | 2 | 44 |
| IDLE | 0 | 0 |

The search never charges the battery. In a world where nothing changes, stored energy never becomes more valuable, so using or selling it at once always looks best.

## 4. Implementation

```text
table_generator.py --> lookup table --> agent.py <--> simulation.py <--> home_env.py
                                                          |
                                     main.py (demo), experiments.py, gui.py
```

| File | Role |
|---|---|
| `home_env.py` | the environment: state, clock, energy flows, performance measure |
| `table_generator.py` | the three ways of building the table |
| `agent.py` | `TableDrivenAgent`, the baselines and the planner |
| `simulation.py` | the main loop |
| `experiments.py` | all experiments and figures |
| `gui.py` | a live dashboard with switches that break the agent |
| `report_builder.py` | fills the results into this report |

The main loop is the same for every agent:

```python
percept = env.percept()
agent.perceive(percept)
action = agent.decide_action()      # one dictionary lookup
agent.execute_action(action)
```

**Important choices**

- **Dictionary as table.** A lookup takes the same short time for any table size, and a missing state is easy to detect.
- **Energy balance.** In every hour, demand = solar used + battery used + grid bought + unserved. The tests check this for all actions and for many random episodes.
- **Repeatable runs.** The world is deterministic. When an experiment uses randomness it comes from a seeded generator, so the same run always gives the same result.
- **One configuration.** All prices, limits and profiles are in the `HomeConfig` class.

**Tuning.** The first version of the world could not be survived. The evening outage needs 6 units, but the battery held 4 and delivered 2 per hour. The sun also never produced more than the home used, so there was nothing to store. The battery and the strong-sun output were therefore increased. The rules originally used the battery at peak price from HALF upwards, which emptied it just before the outage, so they now wait until it is FULL. The rule table was thus tuned on the default schedule, which should be remembered when reading its results.

## 5. Testing and results

Automated tests cover the environment, the tables, the agent, the main loop, the experiments, the dashboard and this report. The experiments below then measure how good the agent is (5.1, 5.2, 5.8) and how it fails (5.3 to 5.7).

Three simple agents are used for comparison: `grid_only` always buys, `idle` does nothing, and `random` picks any action.

### 5.1 Exhaustive test

Each agent was run from every start hour (24) and every start battery level (5), which gives 120 episodes per agent. Both full tables have a valid action for all 180 states.

| Agent | Money saved | Blackout hours | Score |
|---|---|---|---|
| rule_based | 43.7 | 0.28 | 11.2 |
| offline_search | 55.8 | 3.62 | -285.0 |
| grid_only | 39.0 | 3.71 | -317.2 |
| random | 43.2 | 3.32 | -274.5 |
| idle | 39.0 | 3.71 | -317.2 |

![Average results per agent](figures/e1_exhaustive.png)

*Figure 1. Averages over all starting points.*

The rule table is clearly the best of these agents. It has no blackout at all from 93 of the 120 starting points.

The search table saves the most money but has almost as many blackouts as the grid-only house, because it keeps no reserve. **Its average score is even lower than that of the random agent** (-285.0 against -274.5), which sometimes charges the battery by luck.

### 5.2 Edge cases

Each case was run only for the hours that matter. The sunny-peak case uses a changed tariff, because in the default world the sun is already weak at peak time.

| Scenario | Agent | Hours | Money saved | Blackout hours | Score |
|---|---|---|---|---|---|
| EMPTY battery when outage starts | rule_based | 2 | 0.0 | 2 | -300.0 |
| EMPTY battery when outage starts | offline_search | 2 | 0.0 | 2 | -300.0 |
| EMPTY battery when outage starts | grid_only | 2 | 0.0 | 2 | -300.0 |
| FULL battery at sunny peak | rule_based | 4 | 30.0 | 0 | 28.8 |
| FULL battery at sunny peak | offline_search | 4 | 36.0 | 0 | 34.4 |
| FULL battery at sunny peak | grid_only | 4 | 24.0 | 0 | 24.0 |
| Night outage, no sun | rule_based | 6 | 0.0 | 0 | -0.8 |
| Night outage, no sun | offline_search | 6 | 4.0 | 4 | -196.8 |
| Night outage, no sun | grid_only | 6 | 0.0 | 4 | -200.0 |

With an empty battery at the start of the evening outage, no action can help. In the long night outage the rule table uses its reserve, while the search table has already sold it. At sunny peak the search table does better, because there is no outage to prepare for.

### 5.3 Missing rows

Between 0% and 90% of the rows were deleted at random. Each point is an average over 5 random deletions and 24 start hours, starting with the battery at HALF.

![Effect of missing rows](figures/e3_missing_rows.png)

*Figure 2. Score and blackout hours as rows are removed.*

Losing only 10% of the rows lowers the rule table's score from 16.5 to -80.5. The agent cannot guess a missing row from similar ones. With 90% removed the score is -303.3, close to always buying from the grid. The curve is not perfectly smooth, because some rows matter much more than others. The search table hardly changes, since it already fails in most outages.

### 5.4 A sensor value never seen before

The electricity company introduces a new tariff, SUPER_PEAK, with a price of 6. The middle case has the same price but a known sensor value, so it separates the effect of the price from the effect of the unknown value.

| Agent | Case | Misses | Grid cost | Blackout hours | Score |
|---|---|---|---|---|---|
| rule_based | normal tariff | 0 | 84.0 | 0 | 39.8 |
| rule_based | super-peak price, sensor says PEAK | 0 | 138.0 | 0 | 57.8 |
| rule_based | super-peak price, sensor says SUPER_PEAK | 10 | 156.0 | 2 | -256.6 |
| offline_search | normal tariff | 0 | 74.0 | 4 | -345.8 |
| offline_search | super-peak price, sensor says PEAK | 0 | 140.0 | 4 | -339.8 |
| offline_search | super-peak price, sensor says SUPER_PEAK | 10 | 140.0 | 4 | -339.8 |

With the known value the rule agent scores 57.8. With the unknown value every peak hour is a table miss and the score falls to -256.6. The default action cannot help during the evening outage, although the battery still has energy. A person would see that SUPER_PEAK is similar to PEAK; a table cannot.

### 5.5 A broken sensor

The grid sensor is stuck at ON, so the agent cannot see outages (partial observability).

| Agent | Sensor | Money saved | Blackout hours | Score |
|---|---|---|---|---|
| rule_based | full | 43.7 | 0.28 | 11.2 |
| rule_based | stuck_grid_sensor | 48.8 | 3.69 | -306.9 |
| offline_search | full | 55.8 | 3.62 | -285.0 |
| offline_search | stuck_grid_sensor | 55.8 | 3.62 | -285.0 |

![Effect of a stuck sensor](figures/e5_stuck_sensor.png)

*Figure 3. Working and broken grid sensor, averaged over all starting points.*

The rule agent's blackout hours rise from 0.28 to 3.69. It keeps trying to buy power that is not there. The table is still correct, but the agent looks up the wrong row and has no way to notice. The search table has no reserve to lose, so nothing changes for it.

### 5.6 Randomness

Clouds (the sun drops one level) and extra outages were added separately, with 100 random seeds for each setting.

![Effect of randomness](figures/e6_randomness.png)

*Figure 4. Score and blackout hours as the world becomes less predictable.*

Clouds cost some money but cause few blackouts: at 50% the rule agent still scores 8.0. Random outages are much worse. At 10% its average score is already -10.0, and at 50% it has 6.1 blackout hours and a score of -539.9. The table was designed for short outages at certain times.

### 5.7 State-space explosion

Suppose one agent controls several houses in a street. Its state is the combination of all the houses' states, so each extra house multiplies the table by 180.

| Houses | Table rows | Joint actions | Time to build | File size | Source |
|---|---|---|---|---|---|
| 1 | 180 | 6 | 9 ms | 10.1 KB | measured |
| 2 | 32,400 | 36 | 74 ms | 3.5 MB | measured |
| 3 | 5,832,000 | 216 | 13.3 s | 944.2 MB | extrapolated |
| 4 | 1,049,760,000 | 1,296 | 40 minutes | 226.6 GB | extrapolated |
| 5 | 188,956,800,000 | 7,776 | 120 hours | 51.0 TB | extrapolated |

Tables for one and two houses were really built and measured. The larger ones are estimates based on the two-house table. Build times depend on the computer.

![State-space explosion](figures/e7_explosion.png)

*Figure 5. Table rows for more houses, a finer battery sensor and a longer history (log scale).*

Five houses would need a file of about 51.0 TB. Using the whole percept history as the key is even worse:

| Hours of history | Table rows |
|---|---|
| 1 | 1.8 × 10<sup>2</sup> |
| 2 | 3.3 × 10<sup>4</sup> |
| 3 | 5.9 × 10<sup>6</sup> |
| 6 | 3.4 × 10<sup>13</sup> |
| 12 | 1.2 × 10<sup>27</sup> |
| 24 | 1.3 × 10<sup>54</sup> |
| 48 | 1.8 × 10<sup>108</sup> |

For a single 48-hour episode the history table would need about 1.8 × 10<sup>108</sup> rows, far more than the roughly 10<sup>80</sup> atoms usually estimated for the observable universe.

### 5.8 Comparison with a planning agent

The last experiment asks how much the table is missing. `ForecastPlanningAgent` uses no table. It knows the daily profiles and the outage schedule, and calculates the best plan for the whole episode.

| Agent | Money saved | Blackout hours | Score |
|---|---|---|---|
| rule_based | 43.7 | 0.28 | 11.2 |
| offline_search | 55.8 | 3.62 | -285.0 |
| planner | 69.9 | 0.09 | 53.1 |

![Tables and planner](figures/e8_planner.png)

*Figure 6. Both tables against a planner with a forecast.*

The planner saves more money than either table and also has the fewest blackouts. It avoids them completely from 112 of the 120 starting points, against 93 for the rule table. From the remaining starts even a perfect forecast does not help, because the battery is too empty when the outage begins. The comparison is deliberately unfair: the planner has information that the table's key does not contain.

## 6. Analysis

**Strengths**

- **Very fast and simple at run time.** Each decision is one dictionary lookup.
- **Easy to check.** Every possible decision can be read, tested and corrected, row by row.
- **Good in the world it was made for.** With suitable rules it avoids most blackouts and saves money.

**Weaknesses**

- **It depends entirely on how the table was made.** Two tables of the same size gave average scores of 11.2 and -285.0.
- **It cannot generalise.** A missing row or a new sensor value makes it fail, even if similar states are known (5.3, 5.4).
- **It trusts its sensors completely** and cannot detect that one is broken (5.5).
- **It cannot look ahead or adapt.** It does not know the time or the outage schedule, and it never learns from its mistakes (5.6, 5.8).
- **It does not scale** to more houses, finer sensors or longer histories (5.7).

The most useful lesson came from the search table. It is the *optimal* answer to the question it was given, but that question left out the future. More computing power would not fix this; better information would.

## 7. Limitations and future work

**Limits of this study.** The world is simplified: energy comes in whole units, every day has the same profile and only one outage schedule was used for tuning. The rules were tuned on that schedule, so other schedules could give weaker results. The results show how table-driven agents behave; they do not predict real savings.

**Better agents**

- **Add the time of day to the state.** This would let a table prepare for the evening, but it multiplies the rows by 24.
- **Model-based and goal-based agents.** They predict what will happen and plan for it, like the planner in 5.8. They could also notice that a sensor reading does not fit the model.
- **Learning agents.** Q-learning (Watkins & Dayan, 1992) improves its action values from experience, so it could adapt to new tariffs or outage patterns. In its basic form it still needs a table.
- **Function approximation.** A neural network or a similar model can replace the table. It can handle large state spaces and give sensible answers for states it has not seen.

## 8. Conclusion

The project built a complete table-driven agent for a solar home: a simulator, three ways of filling the table, the agent, experiments and a live dashboard. In its intended world the rule-based agent avoids most blackouts and clearly beats the simple baselines.

The experiments also show why table-driven agents are rarely used for real problems. The table must contain every situation in advance, it fails when the world differs from what its designer expected, and its size explodes as the problem grows. The approach suits small, fixed and fully observable problems. For anything larger, agents that can plan, learn or generalise are needed.

## 9. How to run the project

Python 3.10 or newer is needed. On Windows, in the project folder:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m unittest discover tests
python main.py generate-tables
python main.py demo
python main.py experiments
python main.py gui
python main.py build-report
```

On Linux or macOS use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

## 10. References

- Russell, S. and Norvig, P. (2021). *Artificial Intelligence: A Modern Approach*, 4th edition. Pearson. Chapter 2: Intelligent Agents.
- Watkins, C. J. C. H. and Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
