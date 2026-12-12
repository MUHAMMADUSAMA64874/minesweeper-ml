"""Trained RL models (PPO / DQN) ko baaki agents jaisa interface do: act(obs, mask) -> action."""
import numpy as np
import torch


class PPOAgent:
    def __init__(self, model_path, name="PPO"):
        from sb3_contrib import MaskablePPO
        self.model = MaskablePPO.load(model_path, device="cpu")
        self.name = name
        self.last_move_type = None

    def act(self, obs, mask):
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        self.last_move_type = "rl"
        return int(action)


class DQNAgent:
    """
    DQN har cell ke liye ek "Q-value" (kitna faida hoga) deta hai.
    Test ke waqt sirf band cells mein se sab se zyada Q-value wala cell chunte hain.
    """

    def __init__(self, model_path, name="DQN"):
        from stable_baselines3 import DQN
        self.model = DQN.load(model_path, device="cpu")
        self.name = name
        self.last_move_type = None

    def act(self, obs, mask):
        with torch.no_grad():
            q_values = self.model.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()
        q_values[~mask] = -np.inf
        self.last_move_type = "rl"
        return int(np.argmax(q_values))


def load_rl_agent(model_path, name=None):
    """File ke naam se pehchano: dqn_* -> DQNAgent, baaki -> PPOAgent."""
    from pathlib import Path
    stem = Path(model_path).stem
    cls = DQNAgent if stem.startswith("dqn") else PPOAgent
    return cls(str(model_path), name=name or stem)
