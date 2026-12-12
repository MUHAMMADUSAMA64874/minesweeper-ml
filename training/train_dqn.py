"""
Phase 3: DQN (Deep Q-Network) agent ki training - PPO se comparison ke liye.
DQN mein action masking nahi hoti, is liye agent ko khud seekhna padta hai ke
khule cells dobara na chune ("no_progress" penalty se).

Chalane ka tareeqa (main folder se):
    python -m training.train_dqn --steps 1000000
"""
import argparse
import time
import warnings

from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env

from minesweeper.env import MinesweeperEnv
from training.callbacks import WinRateCallback
from training.networks import MinesweeperCNN

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=1_000_000)
parser.add_argument("--envs", type=int, default=8)
parser.add_argument("--name", default="dqn_cnn")
args = parser.parse_args()

env = make_vec_env(MinesweeperEnv, n_envs=args.envs, seed=0)

model = DQN(
    "MlpPolicy",
    env,
    learning_rate=1e-4,
    buffer_size=200_000,        # purani moves yaad rakhne ki memory
    learning_starts=10_000,     # pehle 10k moves sirf random khelo, phir seekhna shuru
    batch_size=128,
    train_freq=2,               # har 2 steps (8 games x 2 = 16 moves) ke baad ek baar seekho
    gradient_steps=1,
    target_update_interval=2_000,
    exploration_fraction=0.3,   # shuru ke 30% training mein random moves dheere dheere kam
    exploration_final_eps=0.02,
    gamma=0.1,
    policy_kwargs=dict(
        features_extractor_class=MinesweeperCNN,
        features_extractor_kwargs=dict(channels=32, layers=3),
        net_arch=[],
    ),
    seed=0,
    verbose=0,
    device="cpu",
)

print(f"DQN (CNN) training shuru: {args.steps:,} steps")
callback = WinRateCallback(log_path=f"results/{args.name}_training_log.csv", print_every=5000)
start = time.time()
model.learn(total_timesteps=args.steps, callback=callback)
print(f"Training khatam: {(time.time() - start) / 60:.1f} minute")

model.save(f"models/{args.name}")
print(f"Model saved: models/{args.name}.zip")
