"""
Phase 5: Streamlit dashboard - AI ko Minesweeper khelte hue dekho.

Chalane ka tareeqa (main folder se):
    streamlit run app/app.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from evaluate import LEVELS, evaluate  # noqa: E402
from minesweeper.env import MinesweeperEnv  # noqa: E402

st.set_page_config(page_title="Minesweeper AI Agent", page_icon="💣", layout="wide")

NUMBER_COLORS = {1: "#257de0", 2: "#008a17", 3: "#ec4647", 4: "#6a4ce2",
                 5: "#f47230", 6: "#00a888", 7: "#191919", 8: "#666666"}
MOVE_LABELS = {"logic": "🧠 Logic", "guess": "🎲 Guess"}
SOURCE_LABELS = {"exact": "exact probability", "dl": "DL model"}

# Sirf sab se behtar approach dashboard mein hai.
# Baaki agents ke results "Training & results" tab mein comparison ke liye maujood hain.
BEST_AGENT = "Hybrid v2 (Logic + CSP + DL)"


@st.cache_resource
def load_agent(name, level):
    from agents.hybrid_agent import HybridAgent
    return HybridAgent(guesser="nn", n_mines=LEVELS[level][2], seed=0)


# ---------------------------------------------------------------- game state
def new_game():
    rows, cols, mines = LEVELS[st.session_state.level]
    env = MinesweeperEnv(rows=rows, cols=cols, n_mines=mines)
    obs, _ = env.reset(seed=int(st.session_state.seed))
    st.session_state.update(env=env, obs=obs, history=[], done=False, last_cell=None,
                            total_reward=0.0, game_key=current_key())


def current_key():
    return (st.session_state.level, st.session_state.agent_name, int(st.session_state.seed))


def ai_move():
    s = st.session_state
    if s.done:
        return
    agent = load_agent(s.agent_name, s.level)
    env = s.env
    risk_map, source = agent.risk_map(s.obs)
    action = agent.act(s.obs, env.action_masks())
    r, c = divmod(action, env.cols)
    obs, reward, terminated, truncated, info = env.step(action)
    s.history.append({
        "Move": len(s.history) + 1,
        "Cell": f"({r}, {c})",
        "Decision": MOVE_LABELS.get(agent.last_move_type, agent.last_move_type)
                    + (f" ({SOURCE_LABELS[source]})" if agent.last_move_type == "guess" and len(s.history) else ""),
        "Mine risk": f"{risk_map[r, c]:.0%}" if risk_map is not None else "–",
        "Result": info["result"],
        "Reward": round(reward, 2),
    })
    s.obs, s.last_cell = obs, (r, c)
    s.total_reward += reward
    s.done = terminated or truncated


# ---------------------------------------------------------------- board drawing
def board_html(env, last_cell, show_mines, risk_map):
    g = env.game
    size = 34 if env.cols <= 16 else 26
    cells = []
    for r in range(env.rows):
        for c in range(env.cols):
            style, text = "", ""
            if g.revealed[r, c]:
                if g.mines[r, c]:
                    style, text = "background:#ec4647;color:white;", "💥"
                else:
                    style = "background:#ffffff;"
                    n = int(g.counts[r, c])
                    if n:
                        style += f"color:{NUMBER_COLORS[n]};"
                        text = str(n)
            else:
                style = "background:#aebccb;"
                if risk_map is not None and g.mines_placed:
                    p = float(risk_map[r, c])
                    # zyada risk = gehra rang
                    style = f"background:rgba(15,74,150,{0.15 + 0.8 * p:.2f});color:{'white' if p > 0.5 else '#191919'};font-size:{size * 0.32:.0f}px;font-weight:500;"
                    text = f"{p * 100:.0f}"
                if (show_mines or g.done) and g.mines[r, c]:
                    text = "💣"
            if last_cell == (r, c):
                style += "outline:3px solid #f2a600;outline-offset:-3px;"
            cells.append(f'<div class="cell" style="{style}">{text}</div>')
    return f"""
    <style>
      .board {{ display:grid; grid-template-columns:repeat({env.cols},{size}px); gap:2px;
               background:#dfe5ec; padding:6px; border-radius:8px; width:fit-content;
               border:1px solid #d0d7df; }}
      .cell {{ width:{size}px; height:{size}px; display:flex; align-items:center;
              justify-content:center; font-weight:700; font-size:{size * 0.5:.0f}px;
              border-radius:4px; font-family:system-ui, sans-serif; }}
    </style>
    <div class="board">{''.join(cells)}</div>
    """


# ---------------------------------------------------------------- sidebar
st.sidebar.title("💣 Minesweeper AI")
st.sidebar.selectbox("Board level", list(LEVELS), key="level",
                     format_func=lambda k: f"{k.title()} ({LEVELS[k][0]}x{LEVELS[k][1]}, {LEVELS[k][2]} mines)")
st.session_state.agent_name = BEST_AGENT
st.sidebar.markdown(f"**AI agent:** {BEST_AGENT}  \n"
                    "Logic rules + CSP solver for certain moves. For forced guesses: exact "
                    "mine probability, or the CNN mine-risk model when the board is too complex.")
st.sidebar.number_input("Board seed (same seed = same board)", min_value=0, value=7, step=1, key="seed")
st.sidebar.slider("Auto-play speed (sec / move)", 0.05, 1.0, 0.3, key="delay")
show_mines = st.sidebar.toggle("Show hidden mines (cheat view)", value=False)
show_risk = st.sidebar.toggle("Show AI risk heatmap", value=True)

if "env" not in st.session_state or st.session_state.game_key != current_key():
    new_game()

# ---------------------------------------------------------------- tabs
tab_play, tab_results, tab_batch = st.tabs(["▶️ Watch AI play", "📊 Training & results", "🧪 Batch test"])

with tab_play:
    s = st.session_state
    b1, b2, b3, _ = st.columns([1, 1, 1, 3])
    if b1.button("Next move", type="primary", disabled=s.done, width="stretch"):
        ai_move()
    autoplay = b2.button("Play to end", disabled=s.done, width="stretch")
    # Naya board: seed +1 (callback mein, taake sidebar wala seed bhi badle)
    b3.button("New game", width="stretch",
              on_click=lambda: st.session_state.update(seed=int(st.session_state.seed) + 1))

    left, right = st.columns([3, 2])
    board_slot = left.empty()
    status_slot = right.empty()
    log_slot = right.empty()

    def draw():
        agent = load_agent(s.agent_name, s.level)
        use_risk = show_risk and not s.done and s.env.game.mines_placed
        risk_map, risk_source = agent.risk_map(s.obs) if use_risk else (None, None)
        board_slot.markdown(board_html(s.env, s.last_cell, show_mines, risk_map), unsafe_allow_html=True)
        g = s.env.game
        safe_total = s.env.rows * s.env.cols - s.env.n_mines
        with status_slot.container():
            if g.won:
                st.success(f"AI jeet gaya! {g.moves} moves mein.")
            elif g.lost:
                st.error(f"Mine phat gayi. {g.moves} moves ke baad.")
            elif s.done:
                st.warning("Step limit poori ho gayi.")
            else:
                st.info(f"Agent: **{s.agent_name}** khel raha hai...")
            m1, m2, m3 = st.columns(3)
            m1.metric("Moves", g.moves)
            m2.metric("Safe cells opened", f"{int((g.revealed & ~g.mines).sum())} / {safe_total}")
            m3.metric("Total reward", f"{s.total_reward:.2f}")
            if use_risk:
                st.caption("Band cells par number = AI ke hisaab se mine hone ka chance (%). "
                           f"Gehra rang = zyada khatra. Source: {SOURCE_LABELS[risk_source]}.")
        if s.history:
            log_slot.dataframe(pd.DataFrame(s.history[::-1]), hide_index=True, width="stretch",
                               height=min(38 * len(s.history) + 38, 420))

    draw()
    if autoplay:
        while not s.done:
            ai_move()
            draw()
            time.sleep(float(s.delay))
        st.rerun()

with tab_results:
    st.subheader("Agents ka comparison (unseen boards)")
    for level in LEVELS:
        path = Path("results/comparison.csv" if level == "beginner" else f"results/comparison_{level}.csv")
        if path.exists():
            df = pd.read_csv(path)
            show = df[["agent", "win_rate", "avg_moves", "avg_reward", "avg_guesses"]].copy()
            show["win_rate"] = (show["win_rate"] * 100).round(1).astype(str) + "%"
            show.columns = ["Agent", "Win rate", "Avg moves", "Avg reward", "Avg guesses"]
            r, c, m = LEVELS[level]
            st.markdown(f"**{level.title()}** ({r}x{c}, {m} mines), {int(df['games'].iloc[0]):,} games")
            st.dataframe(show.sort_values("Agent"), hide_index=True, width="stretch")
    for img, caption in [("agent_comparison.png", "Win rate comparison"),
                         ("training_win_rate.png", "Win rate during training"),
                         ("training_reward.png", "Average reward during training"),
                         ("reward_experiment.png", "Reward structure experiment"),
                         ("level_comparison.png", "Bigger boards")]:
        if Path("results", img).exists():
            st.image(f"results/{img}", caption=caption)

with tab_batch:
    st.subheader("Selected agent ko bohat se naye boards par test karo")
    st.write(f"Agent: **{st.session_state.agent_name}**, level: **{st.session_state.level}**")
    n_games = st.slider("Kitne games", 50, 1000, 200, step=50)
    if st.button("Run test", type="primary"):
        rows, cols, mines = LEVELS[st.session_state.level]
        env = MinesweeperEnv(rows=rows, cols=cols, n_mines=mines)
        with st.spinner("Games chal rahi hain..."):
            res = evaluate(load_agent(st.session_state.agent_name, st.session_state.level), env, n_games)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Win rate", f"{res['win_rate']:.1%}")
        c2.metric("Loss rate", f"{res['loss_rate']:.1%}")
        c3.metric("Avg moves", f"{res['avg_moves']:.1f}")
        c4.metric("Avg reward", f"{res['avg_reward']:.2f}")
        st.caption(f"{n_games} games, {res['seconds']} sec. Test boards training boards se alag hain.")
