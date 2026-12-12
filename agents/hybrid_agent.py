"""
Phase 4: Hybrid agent = Logic + Learning.  (Project ka sab se behtar agent)

  1. Pehle logic: Rule 1-3 (numbers aur subset rule), phir Rule 4 (CSP solver)
     - agar pakka safe cell mile to wahi kholo
  2. Agar logic se koi pakki move na mile (guess karna majboori ho):
       - guess_mode="exact" (default): CSP se har cell ka exact mine-chance; agar frontier ka
         group bohat bada ho to Deep Learning model (mine_predictor.pt) andaza lagata hai
       - guess_mode="nn": sirf Deep Learning model ka andaza
       - guesser="ppo": trained PPO (RL) agent decide karta hai (purana experiment)
"""
import numpy as np
import torch

from agents.rule_based import RuleBasedAgent
from training.networks import load_mine_model


class HybridAgent(RuleBasedAgent):
    def __init__(self, guesser="nn", model_path=None, n_mines=10, seed=None, use_csp=True,
                 guess_mode="exact"):
        """
        guess_mode (sirf guesser="nn" ke liye):
          "nn"    -> sirf DL model ka andaza
          "exact" -> CSP se exact probability (agar group bohat bada ho to DL)
          "blend" -> dono ka average
        """
        super().__init__(n_mines=n_mines, seed=seed, use_csp=use_csp)
        self.guesser = guesser
        self.guess_mode = guess_mode
        self.guess_sources = {}  # ginti: kitne guess exact probability se, kitne DL se
        self.last_guess_source = None
        if guesser == "nn":
            self.name = ("Hybrid v2 (Logic + CSP + DL)" if use_csp and guess_mode == "exact"
                         else "Hybrid v1 (Logic + DL)")
            self.model = load_mine_model(model_path or "models/mine_predictor.pt")
        elif guesser == "ppo":
            from sb3_contrib import MaskablePPO
            self.name = "Hybrid (Logic + PPO)"
            self.model = MaskablePPO.load(model_path or "models/ppo_cnn.zip", device="cpu")
        else:
            raise ValueError("guesser 'nn' ya 'ppo' hona chahiye")

    def act(self, obs, mask):
        self._obs, self._mask = obs, mask
        return super().act(obs, mask)  # logic pehle, phir zaroorat ho to best_guess()

    def risk_map(self, obs):
        """
        Wahi mine-chance jo agent guess ke waqt use karega (dashboard heatmap ke liye).
        Return: (probabilities, source) - source = "exact" ya "dl"
        """
        from agents.rule_based import decode_obs
        board = decode_obs(obs)
        self.rows, self.cols = board.shape
        if self.guess_mode == "exact" and not (board == -1).all():
            _, mines = self.deduce(board)
            if self.use_csp:
                _, mines = self.csp_deduce(board, mines)
            exact = self.exact_probabilities(board, mines)
            if exact is not None:
                return exact, "exact"
        return self.mine_probabilities(obs), "dl"

    def mine_probabilities(self, obs):
        """Har cell ke liye mine ka chance (0..1). Dashboard mein heatmap ke liye bhi kaam aata hai."""
        density = self.n_mines / max(int((obs < 0).sum()), 1)  # band cells mein mines ka average
        with torch.no_grad():
            logits = self.model(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), density=[density])
        return torch.sigmoid(logits)[0].numpy()

    def best_guess(self, board, mines):
        allowed = self._mask.copy().reshape(self.rows, self.cols)
        for cell in mines:  # logic ne jo mines pakki pehchan li hain, unhe kabhi na chuno
            allowed[cell] = False
        if not allowed.any():  # aisa ho nahi sakta, lekin hifazat ke liye
            allowed = self._mask.reshape(self.rows, self.cols)

        if self.guesser == "nn":
            probs = self.mine_probabilities(self._obs)
            source = "dl"
            if self.guess_mode in ("exact", "blend"):
                exact = self.exact_probabilities(board, mines)
                if exact is not None:
                    probs = exact if self.guess_mode == "exact" else (probs + exact) / 2
                    source = "exact" if self.guess_mode == "exact" else "blend"
            self.guess_sources[source] = self.guess_sources.get(source, 0) + 1
            self.last_guess_source = source
            probs[~allowed] = np.inf
            return np.unravel_index(int(np.argmin(probs)), probs.shape)

        action, _ = self.model.predict(self._obs, action_masks=allowed.flatten(), deterministic=True)
        return divmod(int(action), self.cols)
