"""
Baseline 2: Rule-based agent (logical solver).
Insaan ki tarah numbers dekh kar sochta hai:
  Rule 1: number = flagged mines  -> baaki band padosi SAFE
  Rule 2: number = band padosi    -> saare band padosi MINE
  Rule 3: subset rule             -> do numbers ko mila kar naya nateeja
  Agar koi pakki move na mile     -> sab se kam risk wala cell guess karo
"""
import numpy as np


def decode_obs(obs):
    """Env ki observation (-1 .. 1) ko wapas board banao: -1 = band, 0..8 = number."""
    return np.where(obs < 0, -1, np.rint(obs * 8)).astype(int)


class RuleBasedAgent:
    name = "Rule-based"

    def __init__(self, n_mines=10, seed=None, use_csp=False):
        self.n_mines = n_mines
        self.use_csp = use_csp  # Rule 4 (CSP solver) on/off
        self.rng = np.random.default_rng(seed)
        self.last_move_type = None  # 'logic' ya 'guess' (dashboard mein dikhayenge)

    # ---------------- main ----------------
    def act(self, obs, mask):
        board = decode_obs(obs)
        self.rows, self.cols = board.shape
        unknown = board == -1

        # Pehli move: corner (wahan 0 milne ka chance zyada hota hai)
        if unknown.all():
            self.last_move_type = "guess"
            return 0

        safe, mines = self.deduce(board)
        if not safe and self.use_csp:
            safe, mines = self.csp_deduce(board, mines)
        if safe:
            self.last_move_type = "logic"
            r, c = sorted(safe)[0]
            return r * self.cols + c

        self.last_move_type = "guess"
        r, c = self.best_guess(board, mines)
        return r * self.cols + c

    # ---------------- logic ----------------
    def neighbors(self, r, c):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if (dr or dc) and 0 <= nr < self.rows and 0 <= nc < self.cols:
                    yield nr, nc

    def constraints(self, board, safe, mines):
        """
        Har khule number se ek 'constraint' banao:
          (band cells ka set, un mein kitni mines hain)
        """
        result = set()
        for r in range(self.rows):
            for c in range(self.cols):
                if board[r, c] <= 0:
                    continue
                cells, count = [], board[r, c]
                for n in self.neighbors(r, c):
                    if n in mines:
                        count -= 1
                    elif board[n] == -1 and n not in safe:
                        cells.append(n)
                if cells:
                    result.add((frozenset(cells), count))
        return result

    def deduce(self, board):
        """Rules 1-3 baar baar lagao jab tak naya kuch pata chalta rahe."""
        safe, mines = set(), set()
        changed = True
        while changed:
            changed = False
            cons = self.constraints(board, safe, mines)

            # Rule 1 aur 2
            for cells, count in cons:
                if count == 0:
                    safe |= cells
                    changed = True
                elif count == len(cells):
                    mines |= cells
                    changed = True
            if changed:
                continue

            # Rule 3: agar A, B ka hissa hai to (B - A) mein (countB - countA) mines
            for a_cells, a_count in cons:
                for b_cells, b_count in cons:
                    if a_cells < b_cells:
                        diff = b_cells - a_cells
                        diff_count = b_count - a_count
                        if diff_count == 0:
                            safe |= diff
                            changed = True
                        elif diff_count == len(diff):
                            mines |= diff
                            changed = True
                if changed:
                    break
        return safe, mines

    # ---------------- Rule 4: CSP solver ----------------
    MAX_CSP_CELLS = 26  # is se bade group ko skip karo (bohat slow ho jata hai)

    def csp_deduce(self, board, mines):
        """
        Rule 4: Board ke kinaare (frontier) ke band cells ki HAR mumkin mine-arrangement
        check karo jo saare numbers se match kare. Jo cell kisi bhi arrangement mein mine
        nahi -> pakka SAFE. Jo har arrangement mein mine -> pakki MINE.
        """
        mines = set(mines)
        cons = [(sorted(cells), count) for cells, count in self.constraints(board, set(), mines)]
        if not cons:
            return set(), mines
        mines_left = self.n_mines - len(mines)

        # Jo cells kisi constraint mein saath hain, woh ek group (component) mein
        cell_cons = {}
        for i, (cells, _) in enumerate(cons):
            for cell in cells:
                cell_cons.setdefault(cell, []).append(i)
        seen, safe = set(), set()
        for start in cell_cons:
            if start in seen:
                continue
            group, stack = [], [start]
            seen.add(start)
            while stack:
                cell = stack.pop()
                group.append(cell)
                for i in cell_cons[cell]:
                    for other in cons[i][0]:
                        if other not in seen:
                            seen.add(other)
                            stack.append(other)
            if len(group) > self.MAX_CSP_CELLS:
                continue
            ever_mine, always_mine = self._enumerate(group, cons, cell_cons, mines_left)
            if ever_mine is None:
                continue
            safe |= {c for c in group if not ever_mine[c]}
            mines |= {c for c in group if always_mine[c]}
        return safe, mines

    def exact_probabilities(self, board, mines):
        """
        Har band cell ka EXACT mine-chance (Rule 4 ke saare arrangements + total mines ka hisaab).
        Return: (rows, cols) array; agar koi group bohat bada ho to None.
        """
        from math import comb
        mines = set(mines)
        cons = [(sorted(cells), count) for cells, count in self.constraints(board, set(), mines)]
        unknown = [(r, c) for r in range(self.rows) for c in range(self.cols)
                   if board[r, c] == -1 and (r, c) not in mines]
        mines_left = self.n_mines - len(mines)
        cell_cons = {}
        for i, (cells, _) in enumerate(cons):
            for cell in cells:
                cell_cons.setdefault(cell, []).append(i)

        groups, seen = [], set()
        for start in cell_cons:
            if start in seen:
                continue
            group, stack = [], [start]
            seen.add(start)
            while stack:
                cell = stack.pop()
                group.append(cell)
                for i in cell_cons[cell]:
                    for other in cons[i][0]:
                        if other not in seen:
                            seen.add(other)
                            stack.append(other)
            if len(group) > self.MAX_CSP_CELLS:
                return None
            ever, _ = self._enumerate(group, cons, cell_cons, mines_left)
            if ever is None:
                return None
            groups.append((group, dict(self._solutions), {c: dict(h) for c, h in self._cell_hits.items()}))

        outside = [c for c in unknown if c not in seen]  # kisi number ke paas nahi
        n_out = len(outside)

        def combine(skip):
            dist = {0: 1}
            for j, (_, sols, _) in enumerate(groups):
                if j == skip:
                    continue
                new = {}
                for t, w in dist.items():
                    for k, n in sols.items():
                        new[t + k] = new.get(t + k, 0) + w * n
                dist = new
            return dist

        def ways_outside(m):
            return comb(n_out, m) if 0 <= m <= n_out else 0

        full = combine(None)
        total = sum(w * ways_outside(mines_left - t) for t, w in full.items())
        if total == 0:
            return None
        prob = np.zeros((self.rows, self.cols))
        for j, (group, sols, hits) in enumerate(groups):
            rest = combine(j)
            for cell in group:
                num = sum(h * w * ways_outside(mines_left - t - k)
                          for k, h in hits[cell].items() for t, w in rest.items())
                prob[cell] = num / total
        if n_out:
            expected_out = sum(w * ways_outside(mines_left - t) * (mines_left - t)
                               for t, w in full.items()) / total
            for cell in outside:
                prob[cell] = expected_out / n_out
        for cell in mines:
            prob[cell] = 1.0
        return prob

    def _enumerate(self, group, cons, cell_cons, mines_left):
        """Backtracking: group ke cells ko mine/safe assign karo, galat raste foran chhod do."""
        index = {cell: i for i, cell in enumerate(group)}
        con_ids = sorted({i for cell in group for i in cell_cons[cell]})
        need = {i: cons[i][1] for i in con_ids}          # aur kitni mines chahiye
        free = {i: len(cons[i][0]) for i in con_ids}     # kitne cells abhi assign nahi hue
        value = [0] * len(group)
        ever_mine = {cell: False for cell in group}
        always_mine = {cell: True for cell in group}
        found = [0]
        # Exact probability ke liye: solutions[k] = kitne arrangements mein k mines,
        # cell_hits[cell][k] = un mein se kitno mein ye cell mine hai
        self._solutions = {}
        self._cell_hits = {cell: {} for cell in group}

        def place(k, used):
            if k == len(group):
                found[0] += 1
                self._solutions[used] = self._solutions.get(used, 0) + 1
                for cell, v in zip(group, value):
                    if v:
                        ever_mine[cell] = True
                        self._cell_hits[cell][used] = self._cell_hits[cell].get(used, 0) + 1
                    else:
                        always_mine[cell] = False
                return
            cell = group[k]
            for v in (0, 1):
                if v and used >= mines_left:
                    continue
                ok = True
                for i in cell_cons[cell]:
                    free[i] -= 1
                    need[i] -= v
                    if need[i] < 0 or need[i] > free[i]:
                        ok = False
                if ok:
                    value[k] = v
                    place(k + 1, used + v)
                for i in cell_cons[cell]:
                    free[i] += 1
                    need[i] += v

        place(0, 0)
        if found[0] == 0:
            return None, None
        return ever_mine, always_mine

    def best_guess(self, board, mines):
        """Har band cell ka mine hone ka andaza lagao, sab se kam wala chuno."""
        cons = self.constraints(board, set(), mines)
        prob = {}
        for cells, count in cons:
            p = count / len(cells)
            for cell in cells:
                prob[cell] = max(prob.get(cell, 0.0), p)

        unknown_cells = [(r, c) for r in range(self.rows) for c in range(self.cols)
                         if board[r, c] == -1 and (r, c) not in mines]
        mines_left = max(self.n_mines - len(mines), 0)
        default_p = mines_left / len(unknown_cells)  # bina clue wale cells ka andaza
        scores = [prob.get(cell, default_p) for cell in unknown_cells]

        best = min(scores)
        options = [cell for cell, s in zip(unknown_cells, scores) if s == best]
        return options[self.rng.integers(len(options))]