"""
Game aur environment ke automatic tests.
Chalane ka tareeqa (main folder se):  python -m pytest tests -q
"""
import numpy as np
import pytest

from agents.rule_based import RuleBasedAgent
from minesweeper.env import MinesweeperEnv
from minesweeper.game import UNREVEALED, MinesweeperGame


def test_first_click_is_always_safe():
    for seed in range(200):
        game = MinesweeperGame(seed=seed)
        result, _ = game.reveal(4, 4)
        assert result != "mine"
        assert game.mines.sum() == 10


def test_numbers_match_neighbouring_mines():
    game = MinesweeperGame(seed=1)
    game.reveal(0, 0)
    for r in range(9):
        for c in range(9):
            expected = sum(game.mines[n] for n in game.neighbors(r, c))
            assert game.counts[r, c] == expected


def test_observation_hides_unrevealed_cells():
    game = MinesweeperGame(seed=2)
    game.reveal(0, 0)
    obs = game.get_observation()
    assert (obs[~game.revealed] == UNREVEALED).all()
    assert (obs[game.revealed] >= 0).all()


def test_clicking_a_mine_loses_and_opening_all_safe_cells_wins():
    game = MinesweeperGame(seed=3)
    game.reveal(0, 0)
    safe = [(r, c) for r in range(9) for c in range(9) if not game.mines[r, c]]
    for cell in safe:
        if game.done:
            break
        game.reveal(*cell)
    assert game.won and not game.lost

    game = MinesweeperGame(seed=3)
    game.reveal(0, 0)
    mine = tuple(np.argwhere(game.mines)[0])
    assert game.reveal(*mine)[0] == "mine"
    assert game.lost


def test_same_seed_gives_same_board():
    env = MinesweeperEnv()
    env.reset(seed=42)
    env.step(0)
    first = env.game.mines.copy()
    env.reset(seed=42)
    env.step(0)
    assert (env.game.mines == first).all()


def test_rule_based_logic_moves_never_hit_a_mine():
    env, agent = MinesweeperEnv(), RuleBasedAgent(seed=0)
    for seed in range(300):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action = agent.act(obs, env.action_masks())
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if agent.last_move_type == "logic":
                assert info["result"] in ("safe", "win")


@pytest.mark.parametrize("rows, cols, mines", [(9, 9, 10), (16, 16, 40), (16, 30, 99)])
def test_env_works_for_all_levels(rows, cols, mines):
    env = MinesweeperEnv(rows, cols, mines)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (rows, cols)
    assert env.action_masks().sum() == rows * cols


def test_csp_logic_moves_never_hit_a_mine():
    env, agent = MinesweeperEnv(16, 16, 40), RuleBasedAgent(n_mines=40, seed=0, use_csp=True)
    for seed in range(40):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action = agent.act(obs, env.action_masks())
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if agent.last_move_type == "logic":
                assert info["result"] in ("safe", "win")


def test_exact_probabilities_add_up_to_mines_left():
    from agents.rule_based import decode_obs
    env, agent = MinesweeperEnv(16, 16, 40), RuleBasedAgent(n_mines=40, seed=0, use_csp=True)
    checked = 0
    for seed in range(15):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            board = decode_obs(obs)
            if not (board == -1).all():
                agent.rows, agent.cols = board.shape
                _, mines = agent.deduce(board)
                _, mines = agent.csp_deduce(board, mines)
                prob = agent.exact_probabilities(board, mines)
                if prob is not None:
                    unknown = (board == -1)
                    for cell in mines:
                        unknown[cell] = False
                    assert abs(prob[unknown].sum() - (40 - len(mines))) < 1e-6
                    assert prob.min() >= 0 and prob.max() <= 1 + 1e-9
                    checked += 1
            obs, _, terminated, truncated, _ = env.step(agent.act(obs, env.action_masks()))
            done = terminated or truncated
    assert checked > 0
