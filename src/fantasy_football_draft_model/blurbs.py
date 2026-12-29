"""The hand-written scouting note that rides beside each player on the board.

    data_cache/blurbs.md  ->  `bl` in warroom_payload.json  ->  the detail panel

WHY A SEPARATE FILE AND NOT A COLUMN.
The board is derived: every number in `output/draft_board_2026*.csv` is
reproducible from the cache and the fitted models, and `ff-board` overwrites it
on every run. A blurb is the opposite kind of thing -- it is written by hand,
it is the one place in this repo where a human opinion is allowed to reach the
page, and it must survive a rebuild untouched. So it lives in its own file,
keyed by name, and nothing in the pipeline writes to it. Editing one blurb is
editing one paragraph of Markdown; it needs no rebuild of anything upstream of
`ff-payload`.

THE FORMAT is the smallest thing that is still pleasant to edit by hand:

    ## Bijan Robinson
    Last year he became the second player since 1999 to run for 1,400 yards
    and catch 800 more in the same season -- Steven Jackson in 2006 is the
    other. **Atlanta gave him 103 targets**, a career high.

    ## Jahmyr Gibbs
    ...

A `##` heading starts a player. Everything until the next heading is his
blurb. Hard line breaks inside a blurb are soft -- the lines are rejoined with
spaces, so you can wrap the file however you like without changing what the
page shows. A blank line between paragraphs is likewise just a space: one
blurb is one paragraph, because the panel renders it as one paragraph and a
format that promises more than the renderer delivers is a lie in the file.
`**bold**` survives to the page; nothing else does, and nothing is HTML.

A line whose first non-space character is `>` is a comment: kept in the file,
dropped from the blurb. That is where a source link or a "revisit after Week 1"
note goes.

NAME MATCHING IS NORMALISED, AND A MISS IS LOUD.
Headings are matched to board names on a normalised key -- case, punctuation,
and the generational suffixes (Jr, Sr, II-V) are all removed -- so
`## Chris Godwin` finds `Chris Godwin Jr.` and `## Deebo Samuel` finds
`Deebo Samuel Sr.`. What the normaliser will not do is guess: a heading that
matches nobody is REPORTED, every build, by name. That is the whole safety
property of this module. A typo'd heading is invisible in the file (it looks
exactly like a correct one) and invisible on the page (the player just has no
note), which is the same silent-miss shape as the `scheme_data.csv` bug -- an
editorial file that quietly stopped being read. So `ff-payload` prints the
unmatched headings and the top-N coverage on every run.

Duplicate headings for one player are an error rather than a last-one-wins,
because a file long enough to hold 200 of these is long enough to hold the
same man twice by accident, and silently keeping one of the two paragraphs is
the worst available answer.
"""
from __future__ import annotations

import os
import re
import unicodedata

from fantasy_football_draft_model import paths

BLURBS_NAME = "blurbs.md"

# Generational suffixes only. NOT nicknames, NOT initials -- those distinguish
# real people (`Michael Wilson` and `Michael Pittman` share nothing but a first
# name, and stripping more would start to merge them).
_SUFFIX = re.compile(r"\b(?:jr|sr|ii|iii|iv|v)\b")
_PUNCT = re.compile(r"[^a-z0-9 ]+")
_SPACE = re.compile(r"\s+")


def normalize(name: str) -> str:
    """The key both sides of the join are reduced to.

    Accents are folded (`Amon-Ra St. Brown` and any smart-quoted variant of
    `Ja'Marr Chase` land on the same key), punctuation and generational
    suffixes are dropped, whitespace is collapsed.
    """
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace("'", "").replace("’", "")
    s = _PUNCT.sub(" ", s)
    s = _SUFFIX.sub(" ", s)
    return _SPACE.sub(" ", s).strip()


def blurbs_path() -> str:
    """`$FF_BLURBS` overrides, for tests and for a second board."""
    return os.environ.get("FF_BLURBS") or os.path.join(paths.CACHE_DIR, BLURBS_NAME)


def parse(text: str) -> dict[str, str]:
    """Markdown -> {heading as written: blurb as one paragraph}.

    Raises on a duplicate heading. Sections with no prose are dropped -- an
    empty section is a placeholder the writer has not filled in yet, and
    shipping an empty string would put an empty paragraph on the page.
    """
    out: dict[str, str] = {}
    seen: dict[str, str] = {}
    heading: str | None = None
    lines: list[str] = []

    def flush() -> None:
        if heading is None:
            return
        body = _SPACE.sub(" ", " ".join(lines)).strip()
        if body:
            out[heading] = body

    for raw in text.splitlines():
        line = raw.rstrip()
        m = re.match(r"^##\s+(.*\S)\s*$", line)
        if m:
            flush()
            heading = m.group(1)
            key = normalize(heading)
            if key in seen:
                raise ValueError(
                    f"{BLURBS_NAME}: '{heading}' and '{seen[key]}' are the same player. "
                    f"Merge them -- keeping one silently would drop the other's note."
                )
            seen[key] = heading
            lines = []
            continue
        if heading is None:
            continue                      # preamble above the first heading
        if line.lstrip().startswith(">"):
            continue                      # a note to the writer, not to the reader
        if line.startswith("#"):
            continue                      # a section divider inside the file
        lines.append(line)
    flush()
    return out


def load(path: str | None = None) -> dict[str, str]:
    """Read the file if it exists. A missing file is empty, not an error --
    the board is useful before anyone has written a word of commentary."""
    p = path or blurbs_path()
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return parse(f.read())


class Attached:
    """The join, and everything a build needs to say about it.

    `by_name` is keyed by the BOARD's spelling, so the caller never has to
    normalise again.
    """

    def __init__(self, by_name: dict[str, str], unmatched: list[str],
                 covered: list[str], missing: list[str], path: str, existed: bool):
        self.by_name = by_name
        self.unmatched = unmatched      # headings that match no player on the board
        self.covered = covered          # board names that got one
        self.missing = missing          # board names in scope that did not
        self.path = path
        self.existed = existed

    def get(self, name: str) -> str | None:
        return self.by_name.get(name)

    def coverage(self, names: list[str]) -> tuple[int, int]:
        return sum(1 for n in names if n in self.by_name), len(names)

    def notes(self, scope: int = 200) -> list[str]:
        """Lines for the build to print. Empty when there is nothing to say."""
        msgs = []
        if not self.existed:
            return [f"blurbs: no {self.path} -- no scouting notes on this board"]
        head = self.missing[:scope]
        if self.unmatched:
            msgs.append(
                f"blurbs: {len(self.unmatched)} heading(s) match nobody on this board "
                f"-- check the spelling: " + ", ".join(sorted(self.unmatched)[:12])
                + (" ..." if len(self.unmatched) > 12 else "")
            )
        if head:
            msgs.append(
                f"blurbs: {len(head)} of the top {scope} have no note: "
                + ", ".join(head[:12]) + (" ..." if len(head) > 12 else "")
            )
        return msgs


def attach(board_names: list[str], path: str | None = None, scope: int = 200) -> Attached:
    """Join the file onto a board, in board order.

    `scope` is only about REPORTING -- every player who has a blurb gets it,
    however deep he sits. It names the region the build is asked to be
    complete over, so "the top 200 are covered" is a fact the build checks
    rather than a claim in a README.
    """
    p = path or blurbs_path()
    existed = os.path.isfile(p)
    raw = load(p)
    by_key = {normalize(h): (h, t) for h, t in raw.items()}

    by_name: dict[str, str] = {}
    used: set[str] = set()
    for name in board_names:
        k = normalize(name)
        if k in by_key:
            by_name[name] = by_key[k][1]
            used.add(k)
    unmatched = [h for k, (h, _) in by_key.items() if k not in used]
    covered = [n for n in board_names if n in by_name]
    missing = [n for n in board_names[:scope] if n not in by_name]
    return Attached(by_name, unmatched, covered, missing, p, existed)
