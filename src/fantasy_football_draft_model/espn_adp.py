"""espn_adp.py: Turns ESPN's live draft results into the ADP files for our model.

It saves two files in data_cache/:
1.  adp_<season>_espn_adp_ppr.tsv: each player's ADP.
2.  espn_<season>_full.csv: the same players with injury details.

ESPN gives every undrafted player an ADP of about 170, so the order of those players
doesn't mean anything. I kept them because they barely change the top 100.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import sys

from fantasy_football_draft_model import paths

HERE = paths.ROOT

# The table header, which repeats every 50 players.
HEADER = {"Rank", "Player", "AVG PICK", "7 DAY +/-", "AVG SALARY", "%ROST"}
# ESPN's injury and status tags.
TAGS = {"Q", "O", "IR", "D", "SSPD", "P"}
SKILL = ["QB", "RB", "WR", "TE"]
ALL_POS = set(SKILL) | {"K", "D/ST"}


def parse(text: str) -> list[dict]:
    """Reads the copied table into one row per player."""
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l and l not in HEADER]

    # Starts a new player each time it reaches the next rank.
    blocks, cur, expect = [], None, 1
    for l in lines:
        if l == str(expect):
            if cur is not None:
                blocks.append(cur)
            cur, expect = [], expect + 1
        elif cur is not None:
            cur.append(l)
    if cur is not None:
        blocks.append(cur)

    # Pulls out each player's name, team, position, and ADP.
    rows = []
    for i, b in enumerate(blocks, start=1):
        if len(b) < 6:
            raise ValueError(f"rank {i}: short block {b!r} -- paste truncated?")
        name, rest = b[1], b[2:]
        if b[0] not in (name + name, name):
            raise ValueError(f"rank {i}: name lines disagree: {b[0]!r} vs {name!r}")
        tag = ""
        if rest[0] in TAGS:
            tag, rest = rest[0], rest[1:]
        team, pos = rest[0], rest[1].split(",")[0].strip()
        if pos not in ALL_POS:
            raise ValueError(f"rank {i} ({name}): unexpected position {pos!r}")
        rows.append({"rank": i, "name": name, "pos": pos, "team": team,
                     "adp": float(rest[2]), "d7": float(rest[3]),
                     "salary": float(rest[4]), "injury": tag})
    return rows


def write(rows: list[dict], season: int, cache: str, max_adp: float | None) -> tuple[str, str]:
    """Saves the two ADP files."""
    # Leaves out kickers and defenses, then sorts by ADP.
    skill = [r for r in rows if r["pos"] in SKILL]
    if max_adp is not None:
        skill = [r for r in skill if r["adp"] < max_adp]
    skill.sort(key=lambda r: r["adp"])
    if not skill:
        raise ValueError("no skill players survived parsing -- wrong paste?")

    # Saves the ADP file.
    os.makedirs(cache, exist_ok=True)
    tsv = os.path.join(cache, f"adp_{season}_espn_adp_ppr.tsv")
    with open(tsv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        for r in skill:
            w.writerow([r["name"], r["pos"], r["team"], f"{r['adp']:.1f}",
                        f"{r['adp'] - r['d7']:.1f}", f"{r['d7']:.1f}"])

    # Saves the details file, leaving the team blank for free agents.
    det = os.path.join(cache, f"espn_{season}_full.csv")
    with open(det, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["market_rank", "espn_rank", "name", "pos", "team_abbr",
                    "adp", "adp_7day", "avg_salary", "injury"])
        for i, r in enumerate(skill, start=1):
            w.writerow([i, r["rank"], r["name"], r["pos"],
                        "" if r["team"] == "FA" else r["team"],
                        f"{r['adp']:.1f}", f"{r['d7']:.1f}",
                        f"{r['salary']:.1f}", r["injury"]])
    return tsv, det


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paste", help="text file holding the copied ESPN table")
    ap.add_argument("--season", type=int, default=datetime.date.today().year,
                    help="season the file is for (default: this year)")
    ap.add_argument("--cache", default=paths.CACHE_DIR)
    ap.add_argument("--max-adp", type=float, default=None, metavar="ADP",
                    help="drop players at or above this AVG PICK. 168.5 cuts "
                         "the 2026 undrafted pin; see the module docstring "
                         "for what that is measured to be worth (very little "
                         "above pick 100, and a real difference below 150).")
    a = ap.parse_args(argv)

    # Reads the table and saves both files.
    rows = parse(open(a.paste, encoding="utf-8").read())
    tsv, det = write(rows, a.season, a.cache, a.max_adp)

    # Prints how many players it saved.
    skill = [r for r in rows if r["pos"] in SKILL]
    kept = sum(1 for r in skill if a.max_adp is None or r["adp"] < a.max_adp)
    print(f"parsed {len(rows)} rows, {len(skill)} skill, {kept} written")
    for p in SKILL:
        print(f"    {p:<4} {sum(1 for r in skill if r['pos'] == p):>4}")
    near = sum(1 for r in skill if r["adp"] >= 168.5)
    exact = sum(1 for r in skill if r["adp"] >= 169.9)
    if near and a.max_adp is None:
        print(f"  note: {near} of them are at or above AVG PICK 168.5, where "
              f"ESPN's ordering stops meaning anything\n"
              f"        ({exact} sit on the exact 169.9-170.0 undrafted pin). "
              f"Pass --max-adp 168.5 to drop them;\n"
              f"        measured cost of keeping them is ~nothing above pick "
              f"100. See the module docstring.")
    print(f"  {tsv}\n  {det}")
    print(f"\nNow:  ff-board --market {os.path.relpath(tsv, HERE)} "
          f"\\\n                 --market-details {os.path.relpath(det, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
