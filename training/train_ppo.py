"""
Phase 3: PPO agent ki training (action masking ke saath).
Chalane ka tareeqa (main folder se):
    python -m training.train_ppo --policy cnn --steps 1000000
    python -m training.train_ppo --policy mlp --steps 1000000
"""
import argparse
import time
import warnings

from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

from minesweeper.env import REWARDS, MinesweeperEnv
from training.callbacks import WinRateCallback
from training.networks import MinesweeperCNN

warnings.filterwarnings("ignore")

# Phase 4: alag reward systems ka experiment
REWARD_PRESETS = {
    # default: har achhi/buri move par foran feedback
    "shaped": REWARDS,
    # sparse: sirf game ke aakhir mein reward (jeet +1, haar -1), beech mein kuch nahi
    "sparse": {"win": 1.0, "lose": -1.0, "progress": 0.0, "guess": 0.0, "no_progress": -0.3},
}

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=1_000_000, help="kitne moves tak train karna hai")
parser.add_argument("--envs", type=int, default=8, help="ek saath kitne games chalein")
parser.add_argument("--policy", choices=["mlp", "cnn"], default="cnn", help="network ki qisam")
parser.add_argument("--rewards", choices=REWARD_PRESETS, default="shaped", help="reward system")
parser.add_argument("--name", default=None, help="model ka naam (default: ppo_<policy>)")
args = parser.parse_args()
args.name = args.name or f"ppo_{args.policy}"

if args.policy == "mlp":
    # MLP: board ko 81 alag numbers ki list samajhta hai
    policy_kwargs = dict(net_arch=[256, 256])
else:
    # CNN: board ko image ki tarah dekhta hai (aas paas ke cells ka pattern)
    policy_kwargs = dict(
        features_extractor_class=MinesweeperCNN,
        features_extractor_kwargs=dict(channels=32, layers=3),
        net_arch=dict(pi=[], vf=[64]),
    )

# 8 games ek saath chalte hain taake training tez ho
env = make_vec_env(MinesweeperEnv, n_envs=args.envs, seed=0,
                   env_kwargs=dict(rewards=REWARD_PRESETS[args.rewards]))

model = MaskablePPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=256,
    batch_size=512,
    n_epochs=4,
    gamma=0.1,          # Minesweeper mein har move ka asar foran pata chalta hai
    ent_coef=0.01,      # shuru mein thoda explore kare
    policy_kwargs=policy_kwargs,
    seed=0,
    verbose=0,
    device="cpu",
)

print(f"PPO ({args.policy.upper()}, {args.rewards} rewards) training shuru: {args.steps:,} steps")
callback = WinRateCallback(log_path=f"results/{args.name}_training_log.csv", print_every=5000)
start = time.time()
model.learn(total_timesteps=args.steps, callback=callback)
print(f"Training khatam: {(time.time() - start) / 60:.1f} minute")

model.save(f"models/{args.name}")
print(f"Model saved: models/{args.name}.zip")
