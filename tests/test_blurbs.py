"""The scouting-note file: parsing, the name join, and the loud miss.

The property under test is not "blurbs render". It is that a heading which
matches nobody is REPORTED. That file is edited by hand, two hundred entries
long, and a typo in one heading looks exactly like a correct heading and
produces exactly the same page as a player who simply has no note yet. Nothing
downstream can notice. So the tests below spend most of their weight on
`attach`'s bookkeeping rather than on the Markdown.
"""
from __future__ import annotations

import os
import textwrap

import pytest

from fantasy_football_draft_model import blurbs


# ---------------------------------------------------------------- normalize

def test_normalize_folds_suffixes_punctuation_and_case():
    assert blurbs.normalize("Chris Godwin Jr.") == blurbs.normalize("chris godwin")
    assert blurbs.normalize("Deebo Samuel Sr.") == blurbs.normalize("Deebo Samuel")
    assert blurbs.normalize("Ja'Marr Chase") == blurbs.normalize("JaMarr Chase")
    assert blurbs.normalize("Amon-Ra St. Brown") == blurbs.normalize("Amon Ra St Brown")
    assert blurbs.normalize("Kenneth Walker III") == blurbs.normalize("Kenneth Walker")
    assert blurbs.normalize("  Bijan   Robinson ") == "bijan robinson"


def test_normalize_does_not_merge_different_people():
    """The suffix rule is deliberately narrow. Two men who share a first name
    must not collapse onto one key -- that would silently give one of them the
    other's note, which is worse than no note at all."""
    assert blurbs.normalize("Michael Wilson") != blurbs.normalize("Michael Pittman")
    assert blurbs.normalize("Jaylen Warren") != blurbs.normalize("Jaylen Waddle")
    assert blurbs.normalize("Brian Robinson") != blurbs.normalize("Bijan Robinson")
    # An initial is not a suffix.
    assert blurbs.normalize("Brian Thomas Jr.") != blurbs.normalize("Brian Thomas Sr. II J")


# -------------------------------------------------------------------- parse

def test_parse_joins_soft_wraps_into_one_paragraph():
    src = textwrap.dedent("""\
        ## Bijan Robinson
        Second player since 1999 to run for 1,400
        and catch 800 in the same season.

        Steven Jackson in 2006 is the other.
        """)
    out = blurbs.parse(src)
    assert list(out) == ["Bijan Robinson"]
    assert out["Bijan Robinson"] == (
        "Second player since 1999 to run for 1,400 and catch 800 in the same "
        "season. Steven Jackson in 2006 is the other."
    )


def test_parse_keeps_bold_and_drops_writer_comments():
    src = "## X\n> source: rotowire 8/29, revisit after week 1\nHe is **the** guy.\n"
    assert blurbs.parse(src) == {"X": "He is **the** guy."}


def test_parse_ignores_preamble_and_lone_hash_dividers():
    src = "Notes on the 2026 board.\n\n# Running backs\n\n## X\nOne.\n\n# Receivers\n\n## Y\nTwo.\n"
    assert blurbs.parse(src) == {"X": "One.", "Y": "Two."}


def test_parse_drops_empty_sections():
    """A heading with nothing under it is a placeholder, not a blurb. Shipping
    it would put an empty paragraph on the panel."""
    assert blurbs.parse("## X\n\n## Y\nreal\n") == {"Y": "real"}


def test_parse_rejects_a_duplicate_player():
    with pytest.raises(ValueError, match="same player"):
        blurbs.parse("## Chris Godwin\nOne.\n\n## Chris Godwin Jr.\nTwo.\n")


# ------------------------------------------------------------------- attach

BOARD = ["Bijan Robinson", "Chris Godwin Jr.", "Ja'Marr Chase", "Josh Allen"]


def _write(tmp_path, text):
    p = tmp_path / "blurbs.md"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_attach_joins_on_the_normalised_key_and_returns_board_spelling(tmp_path):
    path = _write(tmp_path, "## Chris Godwin\nSlot.\n\n## JaMarr Chase\nAlpha.\n")
    got = blurbs.attach(BOARD, path=path)
    assert got.by_name == {"Chris Godwin Jr.": "Slot.", "Ja'Marr Chase": "Alpha."}
    assert got.get("Chris Godwin Jr.") == "Slot."
    assert got.get("Josh Allen") is None


def test_attach_names_unmatched_headings(tmp_path):
    """The one thing this module exists to do."""
    path = _write(tmp_path, "## Bijan Robnison\nTypo'd.\n\n## Josh Allen\nFine.\n")
    got = blurbs.attach(BOARD, path=path)
    assert got.unmatched == ["Bijan Robnison"]
    assert any("Bijan Robnison" in n for n in got.notes())


def test_attach_reports_missing_only_inside_the_scope(tmp_path):
    path = _write(tmp_path, "## Bijan Robinson\nOne.\n")
    got = blurbs.attach(BOARD, path=path, scope=2)
    assert got.missing == ["Chris Godwin Jr."]        # #3 and #4 are out of scope
    assert got.coverage(BOARD[:2]) == (1, 2)


def test_attach_ships_a_blurb_for_a_player_below_the_scope(tmp_path):
    """`scope` bounds the REPORT, not the join. A note written for the 240th
    man still reaches the page."""
    path = _write(tmp_path, "## Josh Allen\nDeep.\n")
    got = blurbs.attach(BOARD, path=path, scope=1)
    assert got.get("Josh Allen") == "Deep."
    assert got.unmatched == []


def test_missing_file_is_empty_not_fatal(tmp_path):
    got = blurbs.attach(BOARD, path=str(tmp_path / "nope.md"))
    assert got.by_name == {} and got.existed is False
    assert got.notes() == [f"blurbs: no {tmp_path / 'nope.md'} -- no scouting notes on this board"]


def test_clean_file_says_nothing(tmp_path):
    path = _write(tmp_path, "".join(f"## {n}\nx\n\n" for n in BOARD))
    got = blurbs.attach(BOARD, path=path)
    assert got.notes() == []
    assert got.coverage(BOARD) == (4, 4)


def test_env_override_points_at_another_file(tmp_path, monkeypatch):
    p = _write(tmp_path, "## Josh Allen\nOverridden.\n")
    monkeypatch.setenv("FF_BLURBS", p)
    assert blurbs.blurbs_path() == p
    assert blurbs.load()["Josh Allen"] == "Overridden."


# ------------------------------------------------------- the shipped file

def test_the_shipped_file_parses_and_matches_the_board():
    """The real data_cache/blurbs.md against the real board, when both exist.

    This is the test that fails when somebody edits a name into a typo. It is
    skipped rather than failed when the board has not been built, because a
    fresh checkout has no output/ and that is not a defect in the blurbs."""
    import pandas as pd
    from fantasy_football_draft_model import paths

    path = blurbs.blurbs_path()
    board_csv = os.path.join(paths.OUT_DIR, "draft_board_2026_blended.csv")
    if not (os.path.isfile(path) and os.path.isfile(board_csv)):
        pytest.skip("no shipped blurbs.md or no built board")

    names = (pd.read_csv(board_csv)
             .query("source == 'blend'")
             .sort_values("blend_rank")["name"].tolist())
    got = blurbs.attach(names, path=path)
    assert got.unmatched == [], f"headings matching nobody on the board: {got.unmatched}"
    covered, total = got.coverage(names[:200])
    assert covered == total, f"only {covered}/{total} of the top 200 carry a note"


def test_no_html_in_the_shipped_file():
    """Blurbs are escaped in the view layer, so a stray tag would be shown as
    text rather than rendered -- ugly, not dangerous. Catching it here keeps
    the file honest about being prose."""
    path = blurbs.blurbs_path()
    if not os.path.isfile(path):
        pytest.skip("no shipped blurbs.md")
    for name, text in blurbs.load(path).items():
        assert "<" not in text and ">" not in text, f"{name}: blurbs are plain text"
