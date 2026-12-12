"""Step 3 check: environment sahi bana hai ya nahi, aur random agent kitna jeet-ta hai."""
import warnings

import numpy as np
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb3_check

from minesweeper.env import MinesweeperEnv

warnings.filterwarnings("ignore")  # library ki choti warnings chupao

env = MinesweeperEnv()
gym_check(env)
sb3_check(env)
print("Gymnasium + Stable-Baselines3 check: PASS")

# Random agent: sirf band cells mein se koi bhi random cell chunta hai
rng = np.random.default_rng(0)
n_games, wins, total_reward, total_moves = 1000, 0, 0.0, 0
for i in range(n_games):
    obs, info = env.reset(seed=i)
    done = False
    while not done:
        valid = np.flatnonzero(env.action_masks())
        action = rng.choice(valid)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    wins += info["won"]
    total_moves += info["moves"]

print(f"Random agent ({n_games} games):")
print(f"  Win rate     : {wins / n_games:.2%}  ({wins} jeetay)")
print(f"  Avg reward   : {total_reward / n_games:.2f}")
print(f"  Avg moves    : {total_moves / n_games:.1f}")