"""Training ke dauran har game ka result note karta hai (graphs banane ke liye)."""
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback


class WinRateCallback(BaseCallback):
    def __init__(self, log_path, print_every=1000):
        super().__init__()
        self.log_path = log_path
        self.print_every = print_every
        self.episodes = []  # har game: timestep, won, reward, moves

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "episode" in info:
                self.episodes.append({
                    "timestep": self.num_timesteps,
                    "won": int(info["won"]),
                    "reward": info["episode"]["r"],
                    "moves": info["moves"],
                })
                n = len(self.episodes)
                if n % self.print_every == 0:
                    last = self.episodes[-self.print_every:]
                    win_rate = sum(e["won"] for e in last) / len(last)
                    avg_r = sum(e["reward"] for e in last) / len(last)
                    print(f"  games: {n:7d} | steps: {self.num_timesteps:9d} | "
                          f"win rate (last {self.print_every}): {win_rate:6.1%} | avg reward: {avg_r:6.2f}")
        return True

    def _on_training_end(self):
        pd.DataFrame(self.episodes).to_csv(self.log_path, index=False)
        print(f"Training log saved: {self.log_path}")
