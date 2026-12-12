"""Terminal mein khud Minesweeper khel kar game check karein."""
from minesweeper.game import MinesweeperGame

game = MinesweeperGame(rows=9, cols=9, n_mines=10)
print("Minesweeper 9x9, 10 mines. Move likhein: row col  (jaise: 4 4). Band karne ke liye: q")

while not game.done:
    print()
    print(game.render())
    text = input("Move> ").strip()
    if text.lower() == "q":
        break
    try:
        r, c = map(int, text.split())
    except ValueError:
        print("Galat input. Do numbers likhein, jaise: 3 5")
        continue
    result, new_cells = game.reveal(r, c)
    print(f"Result: {result}, naye cells khule: {new_cells}")

print()
print(game.render(show_mines=True))
if game.won:
    print("JEET GAYE! Moves:", game.moves)
elif game.lost:
    print("MINE PHAT GAYI! Moves:", game.moves)