"""
Phase 1: Minesweeper game logic.
Is file mein sirf game ke rules hain - koi AI ya Gym nahi.
"""
import numpy as np

UNREVEALED = -1   # band cell (AI ko pata nahi andar kya hai)
MINE = -2         # sirf haarne par dikhai deti hai


class MinesweeperGame:
    def __init__(self, rows=9, cols=9, n_mines=10, seed=None):
        if n_mines >= rows * cols:
            raise ValueError("Mines ki tadaad cells se kam honi chahiye")
        self.rows = rows
        self.cols = cols
        self.n_mines = n_mines
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ---------------- setup ----------------
    def reset(self):
        """Naya game shuru karo. Mines pehle click ke baad rakhi jati hain."""
        self.mines = np.zeros((self.rows, self.cols), dtype=bool)
        self.counts = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.revealed = np.zeros((self.rows, self.cols), dtype=bool)
        self.mines_placed = False
        self.lost = False
        self.won = False
        self.moves = 0

    @property
    def done(self):
        return self.lost or self.won

    def neighbors(self, r, c):
        """(r, c) ke aas paas ke 8 (ya kam) cells."""
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    yield nr, nc

    def _place_mines(self, safe_r, safe_c):
        """Random mines rakho, lekin pehla click wala cell hamesha safe."""
        safe_index = safe_r * self.cols + safe_c
        candidates = [i for i in range(self.rows * self.cols) if i != safe_index]
        chosen = self.rng.choice(candidates, size=self.n_mines, replace=False)
        self.mines.flat[chosen] = True
        for r in range(self.rows):
            for c in range(self.cols):
                self.counts[r, c] = sum(self.mines[n] for n in self.neighbors(r, c))
        self.mines_placed = True

    # ---------------- game play ----------------
    def reveal(self, r, c):
        """
        Ek cell kholo.
        Return: (result, new_cells)
          result    -> 'invalid' | 'already' | 'mine' | 'safe' | 'win'
          new_cells -> kitne naye cells khule (reward ke liye kaam aayega)
        """
        if self.done:
            raise RuntimeError("Game khatam ho chuki hai, pehle reset() karein")
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return "invalid", 0
        if self.revealed[r, c]:
            return "already", 0
        if not self.mines_placed:
            self._place_mines(r, c)

        self.moves += 1
        if self.mines[r, c]:
            self.revealed[r, c] = True
            self.lost = True
            return "mine", 0

        new_cells = self._flood_reveal(r, c)
        if self.revealed.sum() == self.rows * self.cols - self.n_mines:
            self.won = True
            return "win", new_cells
        return "safe", new_cells

    def _flood_reveal(self, r, c):
        """Agar cell 0 hai to aas paas ke saare cells khud khul jate hain."""
        stack = [(r, c)]
        count = 0
        while stack:
            cr, cc = stack.pop()
            if self.revealed[cr, cc]:
                continue
            self.revealed[cr, cc] = True
            count += 1
            if self.counts[cr, cc] == 0:
                for n in self.neighbors(cr, cc):
                    if not self.revealed[n]:
                        stack.append(n)
        return count

    # ---------------- AI ke liye ----------------
    def get_observation(self):
        """
        AI ko sirf wahi dikhao jo insaan ko dikhta hai:
          -1 = band cell, 0..8 = khula number, -2 = phati hui mine
        """
        obs = np.full((self.rows, self.cols), UNREVEALED, dtype=np.int8)
        obs[self.revealed] = self.counts[self.revealed]
        obs[self.revealed & self.mines] = MINE
        return obs

    def render(self, show_mines=False):
        """Terminal mein board print karo."""
        lines = ["   " + " ".join(str(c) for c in range(self.cols))]
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                if self.revealed[r, c]:
                    if self.mines[r, c]:
                        row.append("*")
                    else:
                        row.append("." if self.counts[r, c] == 0 else str(self.counts[r, c]))
                elif show_mines and self.mines[r, c]:
                    row.append("M")
                else:
                    row.append("#")
            lines.append(f"{r:2} " + " ".join(row))
        return "\n".join(lines)