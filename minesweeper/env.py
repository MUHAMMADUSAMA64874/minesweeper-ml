"""
Phase 1: Gymnasium environment.
Ye file Minesweeper game ko AI ke liye "environment" banati hai:
  AI observation dekhta hai -> action (cell number) chunta hai -> reward milta hai.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from minesweeper.game import MinesweeperGame

# Reward system (Phase 4 mein inhe badal kar experiment karenge)
REWARDS = {
    "win": 1.0,           # game jeet li
    "lose": -1.0,         # mine par click
    "progress": 0.3,      # khule cell ke paas wala safe cell khola (soch samajh kar move)
    "guess": -0.3,        # bina kisi clue ke andaza lagaya (safe nikla, phir bhi risky tha)
    "no_progress": -0.3,  # pehle se khula cell dobara chuna (bekaar move)
}


class MinesweeperEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, rows=9, cols=9, n_mines=10, rewards=None, render_mode=None):
        super().__init__()
        self.rows, self.cols, self.n_mines = rows, cols, n_mines
        self.rewards = rewards or REWARDS
        self.render_mode = render_mode
        self.game = MinesweeperGame(rows, cols, n_mines)
        self.max_steps = rows * cols  # itne steps mein game khatam na ho to rok do

        # Action: ek number 0 .. rows*cols-1  (cell = row * cols + col)
        self.action_space = spaces.Discrete(rows * cols)
        # Observation: har cell ki value -1.0 .. 1.0
        #   -1.0 = band cell,  0.0 .. 1.0 = khula number (number / 8)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(rows, cols), dtype=np.float32)

    # ---------------- helpers ----------------
    def _get_obs(self):
        raw = self.game.get_observation()
        obs = raw.astype(np.float32) / 8.0
        obs[raw < 0] = -1.0  # band cell aur phati mine dono -1
        return obs

    def _has_revealed_neighbor(self, r, c):
        return any(self.game.revealed[n] for n in self.game.neighbors(r, c))

    def action_masks(self):
        """True = ye cell chuna ja sakta hai (abhi band hai). MaskablePPO isko use karega."""
        return ~self.game.revealed.flatten()

    # ---------------- Gym API ----------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game.rng = self.np_random  # seed se same board dobara ban sake
        self.game.reset()
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        r, c = divmod(int(action), self.cols)
        self.steps += 1

        if self.game.revealed[r, c]:
            result = "already"
            reward = self.rewards["no_progress"]
        else:
            is_guess = self.game.mines_placed and not self._has_revealed_neighbor(r, c)
            result, _ = self.game.reveal(r, c)
            if result == "mine":
                reward = self.rewards["lose"]
            elif result == "win":
                reward = self.rewards["win"]
            else:
                reward = self.rewards["guess"] if is_guess else self.rewards["progress"]

        terminated = self.game.done
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"result": result, "won": self.game.won, "moves": self.game.moves}

        if self.render_mode == "human":
            print(self.render())
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        return self.game.render(show_mines=self.game.done)