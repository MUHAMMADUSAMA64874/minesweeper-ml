"""
Agents ko naye (unseen) boards par test karo aur results save karo.

Chalane ka tareeqa:
    python evaluate.py                          # beginner 9x9, 1000 games
    python evaluate.py --level intermediate     # 16x16, 40 mines
    python evaluate.py --level expert --games 500
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from agents.random_agent import RandomAgent
from agents.rule_based import RuleBasedAgent
from minesweeper.env import MinesweeperEnv

warnings.filterwarnings("ignore")

TEST_SEED_START = 1_000_000  # test boards training boards se alag honge

LEVELS = {
    "beginner": (9, 9, 10),
    "intermediate": (16, 16, 40),
    "expert": (16, 30, 99),
}


def evaluate(agent, env, n_games=1000):
    wins, rewards, moves, guesses = 0, [], [], []
    start = time.time()
    for i in range(n_games):
        obs, info = env.reset(seed=TEST_SEED_START + i)
        done, total_reward, n_guess = False, 0.0, 0
        while not done:
            action = agent.act(obs, env.action_masks())
            n_guess += agent.last_move_type == "guess"
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        wins += info["won"]
        rewards.append(total_reward)
        moves.append(info["moves"])
        guesses.append(n_guess)

    return {
        "agent": agent.name,
        "games": n_games,
        "win_rate": wins / n_games,
        "loss_rate": 1 - wins / n_games,
        "avg_reward": float(np.mean(rewards)),
        "avg_moves": float(np.mean(moves)),
        "avg_guesses": float(np.mean(guesses)),
        "seconds": round(time.time() - start, 1),
    }


def build_agents(level):
    rows, cols, mines = LEVELS[level]
    agents = [RandomAgent(seed=0), RuleBasedAgent(n_mines=mines, seed=0)]

    # RL models (PPO / DQN) sirf 9x9 par train hue hain, is liye sirf beginner par test honge
    if level == "beginner":
        from agents.rl_agent import load_rl_agent
        for path in sorted(Path("models").glob("*.zip")):
            agents.append(load_rl_agent(path))

    # Hybrid agents (Logic + Learning)
    from agents.hybrid_agent import HybridAgent
    if level == "beginner" and Path("models/ppo_cnn.zip").exists():
        agents.append(HybridAgent(guesser="ppo", n_mines=mines, seed=0))
    if Path("models/mine_predictor.pt").exists():
        # DL model sirf convolution layers hai, is liye kisi bhi board size par chal sakta hai
        agents.append(HybridAgent(guesser="nn", n_mines=mines, seed=0))
    return agents


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=LEVELS, default="beginner")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--best-only", action="store_true",
                        help="sirf best agent test karo aur purani results file mein uski row update karo")
    args = parser.parse_args()

    rows, cols, mines = LEVELS[args.level]
    env = MinesweeperEnv(rows=rows, cols=cols, n_mines=mines)
    print(f"Level: {args.level} ({rows}x{cols}, {mines} mines), {args.games} games")

    if args.best_only:
        from agents.hybrid_agent import HybridAgent
        agents = [HybridAgent(guesser="nn", n_mines=mines, seed=0)]
    else:
        agents = build_agents(args.level)

    results = []
    for agent in agents:
        print(f"Testing {agent.name} ...")
        results.append(evaluate(agent, env, n_games=args.games))

    df = pd.DataFrame(results)
    df.insert(0, "level", args.level)
    print()
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    out = "results/comparison.csv" if args.level == "beginner" else f"results/comparison_{args.level}.csv"
    if args.best_only and Path(out).exists():
        old = pd.read_csv(out)
        df = pd.concat([old[old["agent"] != df["agent"].iloc[0]], df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
