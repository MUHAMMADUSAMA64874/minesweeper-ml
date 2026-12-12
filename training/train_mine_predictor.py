"""
Phase 4: Deep Learning model jo har band cell ke liye mine ka chance batata hai.

Tareeqa (supervised learning):
  1. Rule-based agent se hazaron games khilao (9x9, 16x16, 16x30)
  2. Har move se pehle board (jo AI dekhta hai) aur asli mines ki jagah save karo
  3. CNN ko sikhao: "board dekh kar batao mines kahan hain"

Model ko ek extra input bhi milta hai: "density" = mines / band cells.
Is se ek hi model har board size par sahi andaza lagata hai.

Chalane ka tareeqa (main folder se):
    python -m training.train_mine_predictor
    python -m training.train_mine_predictor --games beginner=12000 intermediate=4000 expert=1000 --epochs 4
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn

from agents.rule_based import RuleBasedAgent
from evaluate import LEVELS
from minesweeper.env import MinesweeperEnv
from training.networks import MineProbabilityNet, load_mine_model

parser = argparse.ArgumentParser()
parser.add_argument("--games", nargs="+", default=["beginner=12000", "intermediate=4000", "expert=1000"],
                    help="har level ke liye kitne games (level=games)")
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--init", default="models/mine_predictor.pt",
                    help="purane model se shuru karo (warm start). 'none' = bilkul naya model")
parser.add_argument("--out", default="models/mine_predictor.pt")
args = parser.parse_args()

torch.manual_seed(0)
random.seed(0)
start = time.time()


# ---------------- 1. Data banao ----------------
def generate_data(level, n_games):
    rows, cols, n_mines = LEVELS[level]
    env = MinesweeperEnv(rows, cols, n_mines)
    agent = RuleBasedAgent(n_mines=n_mines, seed=0)
    boards, mines, density = [], [], []
    for i in range(n_games):
        obs, _ = env.reset(seed=i)  # training seeds 0.., test seeds 1,000,000.. (alag)
        done = False
        while not done:
            if env.game.mines_placed:  # pehli move se pehle mines rakhi hi nahi gayi
                boards.append(obs.copy())
                mines.append(env.game.mines.copy())
                density.append(n_mines / (obs < 0).sum())
            action = agent.act(obs, env.action_masks())
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    print(f"  {level}: {n_games:,} games, {len(boards):,} boards ({time.time() - start:.0f} sec)")
    return (torch.tensor(np.array(boards)), torch.tensor(np.array(mines), dtype=torch.float32),
            torch.tensor(np.array(density), dtype=torch.float32))


def random_symmetry(x, y):
    """Board ko palat do (data zyada ho jata hai). Square board ko ghuma bhi sakte hain."""
    if x.shape[1] == x.shape[2]:
        k = random.randint(0, 3)
        x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2))
    if random.random() < 0.5:
        x, y = torch.flip(x, (2,)), torch.flip(y, (2,))
    if random.random() < 0.5:
        x, y = torch.flip(x, (1,)), torch.flip(y, (1,))
    return x, y


print("Data bana rahe hain...")
data = {}
for item in args.games:
    level, n = item.split("=")
    X, Y, D = generate_data(level, int(n))
    perm = torch.randperm(len(X))
    n_val = len(X) // 10  # 10% validation
    data[level] = {"train": perm[n_val:], "val": perm[:n_val], "X": X, "Y": Y, "D": D}

# ---------------- 2. Model ----------------
model = MineProbabilityNet(use_density=True)
if args.init != "none":
    old = load_mine_model(args.init)
    new_state = model.state_dict()
    for k, v in old.state_dict().items():
        if new_state[k].shape == v.shape:
            new_state[k] = v
        else:  # pehli layer: purane 11 channels copy, naya density channel 0 se shuru
            new_state[k].zero_()
            new_state[k][:, : v.shape[1]] = v
    model.load_state_dict(new_state)
    print(f"Warm start: {args.init}")

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
loss_fn = nn.BCEWithLogitsLoss(reduction="none")


def masked_loss(x, y, d):
    """Loss sirf band cells par - khule cells ka jawab to pehle se pata hai."""
    unknown = (x < 0).float()
    loss = loss_fn(model(x, density=d), y)
    return (loss * unknown).sum() / unknown.sum()


def validate():
    model.eval()
    out = {}
    with torch.no_grad():
        for level, d in data.items():
            idx = d["val"]
            losses = [masked_loss(d["X"][idx[i:i + 2048]], d["Y"][idx[i:i + 2048]], d["D"][idx[i:i + 2048]]).item()
                      for i in range(0, len(idx), 2048)]
            out[level] = float(np.mean(losses))
    return out


print("Shuru mein validation loss:", {k: round(v, 4) for k, v in validate().items()})
for epoch in range(1, args.epochs + 1):
    model.train()
    # Har level ke alag batches (board size alag hai), phir sab batches mila kar shuffle
    batches = []
    for level, d in data.items():
        shuffled = d["train"][torch.randperm(len(d["train"]))]
        batches += [(level, shuffled[i:i + args.batch]) for i in range(0, len(shuffled), args.batch)]
    random.shuffle(batches)

    total = 0.0
    for level, idx in batches:
        d = data[level]
        x, y = random_symmetry(d["X"][idx], d["Y"][idx])
        loss = masked_loss(x, y, d["D"][idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    val = validate()
    print(f"Epoch {epoch}/{args.epochs} | train loss: {total / len(batches):.4f} | validation: "
          + ", ".join(f"{k} {v:.4f}" for k, v in val.items()) + f" | {time.time() - start:.0f} sec")

torch.save({"state_dict": model.state_dict(), "use_density": True}, args.out)
print(f"Model saved: {args.out}")
