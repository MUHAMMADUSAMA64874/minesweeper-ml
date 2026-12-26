"""Cross-check the published Minesweeper comparisons without loading the models."""

import argparse
import csv
import json
import math
from pathlib import Path


RULES = "Rule-based"
V1 = "Hybrid v1 (Logic + DL)"
V2 = "Hybrid v2 (Logic + CSP + DL)"
LEVELS = ("beginner", "intermediate", "expert")
RESULTS = Path(__file__).resolve().parent / "results"


def check_level(directory, level):
    """Validate per-agent counts and cross-check the paired experiment summary."""
    name = "comparison.csv" if level == "beginner" else f"comparison_{level}.csv"
    summary_name = f"improvement_{level}.json"
    summary = json.loads((directory / summary_name).read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or summary.get("level") != level:
        raise ValueError(f"{summary_name} has the wrong level")
    games = summary.get("games")
    if type(games) is not int or games <= 0:
        raise ValueError(f"{summary_name} needs a positive integer game count")

    wins = {}
    with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        required = {"level", "agent", "games", "win_rate", "loss_rate"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError(f"{name} is missing required columns")
        for row in rows:
            source = f"{name} line {rows.line_num}"
            agent = (row["agent"] or "").strip()
            if not agent or agent in wins:
                raise ValueError(f"{source} has a missing or duplicate agent")
            if row["level"] != level or row["games"] != str(games):
                raise ValueError(f"{source} disagrees with {summary_name} on level or games")
            try:
                win, loss = float(row["win_rate"]), float(row["loss_rate"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source} needs numeric rates") from exc
            if not (0 <= win <= 1 and 0 <= loss <= 1 and math.isclose(win + loss, 1)):
                raise ValueError(f"{source} has invalid win/loss rates")
            count = win * games
            if not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-7):
                raise ValueError(f"{source} implies a fractional win count")
            wins[agent] = round(count)

    for agent in (RULES, V1, V2):
        if agent not in wins:
            raise ValueError(f"{name} is missing {agent}")

    delta = (wins[V2] - wins[V1]) / games
    for key, field, expected in (
        ("old (DL v1, no CSP)", "win_rate", wins[V1] / games),
        ("new (CSP + exact + DL v2)", "win_rate", wins[V2] / games),
        ("diff", "mean", delta),
    ):
        section = summary.get(key)
        value = section.get(field) if isinstance(section, dict) else None
        if type(value) not in (float, int) or not math.isclose(value, expected, abs_tol=1e-12):
            raise ValueError(f"{summary_name} {key}.{field} disagrees with {name}")

    baseline_delta = (wins[V2] - wins[RULES]) / games
    return (
        f"{level.capitalize()} ({games:,} games)  "
        f"Rules {wins[RULES]:,} | v1 {wins[V1]:,} | v2 {wins[V2]:,} wins "
        f"({wins[V2] / games:.1%})  "
        f"{100 * baseline_delta:+.1f} pp vs rules, {100 * delta:+.1f} pp vs v1"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Saved results folder")
    args = parser.parse_args()
    for level in LEVELS:
        try:
            print(check_level(args.results, level))
        except (OSError, csv.Error, ValueError, OverflowError) as exc:
            parser.exit(1, f"{level} check failed: {exc}\n")


if __name__ == "__main__":
    main()
