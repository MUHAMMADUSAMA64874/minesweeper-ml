# Minesweeper AI — Logic + Constraint Solving + Deep Learning

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO%20%2B%20DQN-6A4CE2)](https://stable-baselines3.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)

An AI that plays Minesweeper, built from scratch: a random baseline, a logical rule-based
solver, reinforcement-learning agents (PPO, DQN), and a hybrid agent that combines logic,
constraint satisfaction and a supervised CNN.

**Final agent: Hybrid v2 (Logic + CSP + DL).** It wins **91.5%** of beginner games,
**77.7%** of intermediate games and **38.9%** of expert games on boards it never saw.

![Win rate on 1,000 unseen beginner boards](results/agent_comparison.png)

## Results

All agents were tested on boards they never saw during training. Test seeds start at 1,000,000 and training uses seeds from 0. Hybrid v2 was tuned on separate validation seeds (from 500,000), so the test boards were used only for the final numbers.

### Check the saved benchmarks

Run `python verify_results.py` from the project root with Python 3.12+. The command
uses only the standard library and reads the saved results without downloading
weights, training models or overwriting files.

For each difficulty it checks game counts and win/loss rates, then compares
the hybrid results against the corresponding `improvement_*.json` summary.
For example, the [expert CSV](results/comparison_expert.csv) shows **389 wins**
for Hybrid v2, **196** for the rules-only solver and **265** for Hybrid v1 out
of 1,000 games. Those gaps are **+19.3** and **+12.4 percentage points**,
respectively. The [paired summary](results/improvement_expert.json) compares v2
with v1.

The command exits with status 1 on missing or inconsistent data. It checks
saved aggregates only. Confirming board seeds and confidence intervals would
require per-game records. Use `--results PATH` to check another complete set.

### Beginner (9x9, 10 mines), 1,000 unseen boards

| Agent | Win rate | Avg moves | Notes |
|---|---|---|---|
| Random | 0.0% | 5.1 | Picks any closed cell |
| PPO + MLP | 0.0% | 6.3 | 1M training steps |
| DQN + CNN | 47.6% | 13.9 | 1M training steps |
| PPO + CNN | 51.2% | 14.0 | 1M training steps, shaped reward |
| PPO + CNN (sparse reward) | 55.6% | 15.3 | 1M training steps, win/lose reward only |
| Hybrid (Logic + PPO) | 80.0% | 18.1 | Logic first, PPO picks guesses |
| Rule-based solver | 88.5% | 19.0 | Logic rules + simple probability guess |
| Hybrid v1 (Logic + DL) | 89.0% | 19.2 | Logic first, CNN mine-probability model picks guesses |
| **Hybrid v2 (Logic + CSP + DL)** | **91.5%** | 20.0 | Adds a CSP solver and exact guess probabilities; density-aware CNN as fallback |

On a larger paired test (the same 10,000 boards for both agents), Hybrid v1 won 89.0% and Rule-based won 87.6%. The difference is +1.4 percentage points, with a 95% confidence interval of [+0.6, +2.2].

### All board sizes (1,000 unseen boards each)

| Level | Rule-based | Hybrid v1 (Logic + DL) | **Hybrid v2 (Logic + CSP + DL)** | v2 − v1 (95% CI) |
|---|---|---|---|---|
| Beginner (9x9, 10 mines) | 88.5% | 89.0% | **91.5%** | +2.5 [+0.1, +4.9] |
| Intermediate (16x16, 40 mines) | 69.1% | 76.3% | **77.7%** | +1.4 [−1.7, +4.5] |
| Expert (16x30, 99 mines) | 19.6% | 26.5% | **38.9%** | +12.4 [+9.0, +15.8] |

![Win rate by board size](results/level_comparison.png)

The v1 CNN was trained only on 9x9 boards. The v2 CNN was trained on all three sizes. Both use only convolutional layers, so they run on any board size.

### Training curves

![Average reward during training](results/training_reward.png)

### Key findings

1. **Network architecture matters more than the algorithm.** With the same algorithm (PPO), the same rewards and the same 1M steps, the MLP never learned to win (0%), while the CNN reached 51%. A CNN looks at each cell's neighbourhood, which matches how Minesweeper clues work.
2. **PPO and DQN reach similar results.** DQN starts learning later, partly because it has no action masking and must first learn not to click open cells, but by the end of training it is close to PPO (47.6% vs 51.2%).
3. **Reward shaping did not help.** The sparse reward (win/lose only) did slightly better than the shaped reward (55.6% vs 51.2%).
4. **Pure RL stays below logic.** After 1M steps, the best RL agent wins about 56%, while the rule-based solver wins 88.5%.
5. **The hybrid approach works best.** Logic handles the certain moves, and a supervised CNN estimates the risk of each closed cell for the forced guesses. Hybrid v1 beats the rule-based solver on every board size, and the gap grows on larger boards.
6. **Stronger logic gave the biggest final gain.** Hybrid v2 adds a constraint-satisfaction (CSP) solver, which finds more certain moves, and computes exact mine probabilities for guesses. Most of v2's improvement over v1 comes from this logic. The CNN is used only when a frontier group is too large to enumerate: in 0.1% of guesses on beginner, 2.1% on intermediate and 12.5% on expert.
7. **Telling the CNN the mine density helps on other board sizes.** Giving the CNN the mine density as an extra input, and training it on all three board sizes, lowered its validation loss on intermediate boards from 0.330 to 0.308 and on expert boards from 0.493 to 0.409.

## Quick start

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

streamlit run app/app.py   # dashboard: watch the agent play, risk heatmap, batch tests
python play.py             # play Minesweeper yourself in the terminal
```

## Project structure

```
minesweeper/
  game.py          Game rules: board, mines, flood-fill, win/lose
  env.py           Gymnasium environment: observation, actions, rewards, action masks
agents/
  random_agent.py  Baseline 1
  rule_based.py    Baseline 2: logical solver (single-cell + subset rules; optional CSP solver
                   and exact probabilities)
  rl_agent.py      Wrappers for trained PPO / DQN models
  hybrid_agent.py  Final agent: logic + CSP + exact probabilities + CNN fallback
training/
  networks.py      CNN feature extractor (RL) and mine-probability network (DL)
  train_ppo.py     MaskablePPO training (--policy cnn|mlp, --rewards shaped|sparse)
  train_dqn.py     DQN training
  train_mine_predictor.py  Supervised training of the mine-probability CNN (all board sizes)
  callbacks.py     Logs every training game to CSV
app/app.py         Streamlit dashboard (final agent only)
evaluate.py        Tests agents on unseen boards and writes results/*.csv
verify_results.py  Checks the saved comparison CSVs and improvement summaries
plot_results.py    Builds report graphs in results/*.png
tests/             Automatic tests (pytest)
models/            Final model (mine_predictor.pt); older models in models/archive/
results/           CSV results, training logs, graphs
```

## How to run

**Before evaluating**, keep a copy of the published CSVs if you want to compare
them later. A full run replaces the comparison file with the agents currently
available. In particular, a fresh run can drop the historical Hybrid v1 row.
Use a separate checkout for experiments to keep the published files intact.

```powershell
# Evaluate the final agent only (updates its row in results/comparison*.csv)
python evaluate.py --level beginner --best-only
python evaluate.py --level intermediate --best-only
python evaluate.py --level expert --best-only

# Compare the currently available agents on beginner boards
python evaluate.py --level beginner --games 1000

# Build graphs
python plot_results.py

# Run just the offline checks (standard library)
python -m unittest discover -s tests -p test_verify_results.py

# Run all tests
python -m pytest tests -q
```

### Re-training the models (CPU)

| Command | Approx. time on CPU |
|---|---|
| `python -m training.train_mine_predictor --games beginner=8000 intermediate=3000 expert=600 --epochs 3` | ~70 min |
| `python -m training.train_ppo --policy cnn --steps 1000000` | ~25 min |
| `python -m training.train_ppo --policy mlp --steps 1000000` | ~10 min |
| `python -m training.train_ppo --policy cnn --rewards sparse --name ppo_cnn_sparse` | ~30 min |
| `python -m training.train_dqn --steps 1000000` | ~50 min |

The PPO and DQN models are saved to `models/`. To compare them again, move the archived ones back from `models/archive/`.

## Design details

- **Observation:** a grid (9x9, 16x16 or 16x30). Closed cells are -1 and open cells are number/8. The agent never sees hidden mines.
- **Actions:** one discrete action per cell. PPO uses action masking so that it only picks closed cells. DQN learns this from a penalty during training and is masked at test time.
- **Shaped reward:** +1 win, -1 mine, +0.3 for a safe cell next to known information, -0.3 for a blind guess or an already-open cell.
- **First click** is always safe (mines are placed after the first click). The agents open a corner first.
- **Logic (rules 1-3):** a number equal to its known mines makes the other neighbours safe; a number equal to its closed neighbours makes them all mines; the subset rule combines two numbers.
- **CSP solver (rule 4):** splits the frontier into groups of linked cells and enumerates every mine arrangement that fits all numbers (groups up to 26 cells). A cell that is never a mine is safe; a cell that is always a mine is a mine.
- **Exact guess probability:** counts the arrangements of every group, weighted by the number of ways to place the remaining mines in cells away from the frontier. The agent guesses the closed cell with the lowest mine probability.
- **Mine-probability CNN (v2):** 6 convolutional layers, 11 board channels plus 1 mine-density channel. It was trained on 390,121 board states from 11,600 games (9x9, 16x16 and 16x30), starting from the v1 weights. The loss is binary cross-entropy on closed cells only, with random rotations and flips as data augmentation.

## Dashboard

The Streamlit app plays full games with the final agent, shows a per-cell mine-risk heatmap,
labels every move as logic or guess (and the guess source: exact probability or CNN), and runs
batch tests on unseen boards. All numbers in this README come from the evaluation scripts in
`evaluate.py` and the logs in `results/`.
