"""
Step 6: Report ke liye graphs banao.
Chalane ka tareeqa:  python plot_results.py
Graphs results/ folder mein PNG ban kar save honge:
  training_win_rate.png   - algorithms/networks ki training (PPO+CNN, PPO+MLP, DQN+CNN)
  training_reward.png     - unka average reward
  reward_experiment.png   - shaped vs sparse reward
  agent_comparison.png    - 9x9 par saare agents ka win rate
  level_comparison.png    - beginner / intermediate / expert boards
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("results")
WINDOW = 2000  # itne games ka rolling average (line smooth karne ke liye)

# Colors (colorblind-safe order - hamesha isi tarteeb mein)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

NAMES = {
    "ppo_cnn": "PPO + CNN",
    "ppo_mlp": "PPO + MLP",
    "dqn_cnn": "DQN + CNN",
    "ppo_cnn_sparse": "PPO + CNN (sparse reward)",
}
ARCHITECTURE_RUNS = ["ppo_cnn", "ppo_mlp", "dqn_cnn"]
REWARD_RUNS = {"ppo_cnn": "Shaped reward (default)", "ppo_cnn_sparse": "Sparse reward (win/lose only)"}

plt.rcParams.update({
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.titlelocation": "left",
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
})


def steps_format(x, _):
    return f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}k"


def load_log(key):
    path = RESULTS / f"{key}_training_log.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["win_rate"] = df["won"].rolling(WINDOW, min_periods=WINDOW // 4).mean() * 100
    df["avg_reward"] = df["reward"].rolling(WINDOW, min_periods=WINDOW // 4).mean()
    return df


def load_baselines():
    path = RESULTS / "comparison.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["agent"], df["win_rate"] * 100))


def line_chart(runs, column, title, ylabel, out_name, baselines=None, value_fmt="{:.0f}%",
               ylim=None, zero_line=False, legend_anchor=(0, 0.82)):
    """runs: {label: dataframe}. Har run ki ek line, aakhir mein seedha label."""
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ends = []
    for (label, df), color in zip(runs.items(), SERIES):
        ax.plot(df["timestep"], df[column], color=color, linewidth=2, label=label)
        last = df.dropna(subset=[column]).iloc[-1]
        ax.plot(last["timestep"], last[column], "o", color=color, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ends.append([last[column], last["timestep"], f"{label}  {value_fmt.format(last[column])}"])

    # Aakhri labels ek doosre par na charhein: kam az kam itna faasla rakho
    if ylim:
        ax.set_ylim(*ylim)
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, x, text in ends:
        ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=10, annotation_clip=False)
    for name, value in (baselines or {}).items():
        ax.axhline(value, color=TEXT_2, linewidth=1, linestyle="--")
        ax.annotate(f"{name} baseline  {value:.1f}%", (0, value), xytext=(4, 5),
                    textcoords="offset points", color=TEXT_2, fontsize=10)
    if zero_line:
        ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Training steps (moves)")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.xaxis.set_major_formatter(steps_format)
    if len(runs) >= 2:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=legend_anchor)
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.78)
    out = RESULTS / out_name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_comparison():
    path = RESULTS / "comparison.csv"
    if not path.exists():
        print("comparison.csv nahi mili - pehle 'python evaluate.py' chalaein")
        return
    df = pd.read_csv(path).sort_values("win_rate")
    df["label"] = df["agent"].map(lambda a: NAMES.get(a, a))

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(df) + 1.5))
    ax.barh(df["label"], df["win_rate"] * 100, color=SERIES[0], height=0.55)
    for y, value in enumerate(df["win_rate"] * 100):
        ax.annotate(f"{value:.1f}%", (value, y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=11)
    ax.set_title(f"Win rate on {int(df['games'].iloc[0]):,} unseen boards (9x9, 10 mines)")
    ax.set_xlabel("Win rate, %")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT, labelsize=11)
    out = RESULTS / "agent_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_levels():
    """Rule-based vs Hybrid v1 vs Hybrid v2 - teeno board sizes par."""
    levels = [("beginner", "Beginner\n9x9, 10 mines", "comparison.csv"),
              ("intermediate", "Intermediate\n16x16, 40 mines", "comparison_intermediate.csv"),
              ("expert", "Expert\n16x30, 99 mines", "comparison_expert.csv")]
    agents = ["Rule-based", "Hybrid v1 (Logic + DL)", "Hybrid v2 (Logic + CSP + DL)"]
    rows = []
    for _, label, file in levels:
        if (RESULTS / file).exists():
            df = pd.read_csv(RESULTS / file).set_index("agent")
            rows.append((label, [df.loc[a, "win_rate"] * 100 if a in df.index else 0 for a in agents]))
    if len(rows) < 2:
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    width = 0.26
    for i, (agent, color) in enumerate(zip(agents, SERIES)):
        xs = [j + (i - (len(agents) - 1) / 2) * (width + 0.02) for j in range(len(rows))]
        values = [r[1][i] for r in rows]
        ax.bar(xs, values, width=width, color=color, label=agent)
        for x, v in zip(xs, values):
            ax.annotate(f"{v:.1f}%", (x, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", color=TEXT, fontsize=10)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Win rate, %")
    ax.grid(axis="x", visible=False)
    ax.set_title("Win rate by board size (1,000 unseen boards each)")
    ax.legend(frameon=False, loc="upper right")
    out = RESULTS / "level_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    baselines = {k: v for k, v in load_baselines().items() if k in ("Rule-based", "Random")}

    arch_runs = {NAMES[k]: df for k in ARCHITECTURE_RUNS if (df := load_log(k)) is not None}
    line_chart(arch_runs, "win_rate", "Win rate during training (9x9, 10 mines)",
               f"Win rate, % (rolling {WINDOW:,} games)", "training_win_rate.png",
               baselines=baselines, ylim=(-2, 100))
    line_chart(arch_runs, "avg_reward", "Average reward per game during training",
               f"Avg reward (rolling {WINDOW:,} games)", "training_reward.png",
               value_fmt="{:.2f}", zero_line=True, legend_anchor=(0, 1))

    reward_runs = {label: df for k, label in REWARD_RUNS.items() if (df := load_log(k)) is not None}
    if len(reward_runs) == 2:
        line_chart(reward_runs, "win_rate", "Reward experiment: PPO + CNN with two reward systems",
                   f"Win rate, % (rolling {WINDOW:,} games)", "reward_experiment.png", ylim=(-2, 100))

    plot_comparison()
    plot_levels()
