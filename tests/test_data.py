"""
test_data.py: Checks that data.py skips a season that isn't finished yet.
"""
from __future__ import annotations
import pandas as pd
import pytest

from fantasy_football_draft_model import artifacts, data


def _season(season: int, games: int) -> pd.DataFrame:
    """Makes a small season file, with the league row nflverse adds to each one."""
    return pd.DataFrame({
        "player_id": ["00-1", "00-2", None],
        "season": season,
        "season_type": "REG",
        "games": [games, games - 1, games * 16],
    })


@pytest.fixture
def two_seasons(tmp_path, monkeypatch):
    """Sets up one finished season (2024) and one that's only 5 games in (2025)."""
    _season(2024, 17).to_csv(tmp_path / "stats_player_reg_2024.csv", index=False)
    _season(2025, 5).to_csv(tmp_path / "stats_player_reg_2025.csv", index=False)
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(data, "FIRST_SEASON", 2024)
    monkeypatch.setattr(data, "_fetch", lambda url, name, force=False: str(tmp_path / name))
    monkeypatch.setattr(data, "_current_last_completed_season", lambda: 2025)
    monkeypatch.setattr(artifacts, "load_object", lambda *a, **k: None)
    monkeypatch.setattr(artifacts, "save_object", lambda *a, **k: None)
    return tmp_path


def test_league_row_does_not_count_as_a_player():
    assert data._most_games_played(_season(2025, 5)) == 5


def test_unfinished_season_is_skipped(two_seasons):
    df = data.load_season_stats()
    assert set(df["season"]) == {2024}
    assert not (two_seasons / "stats_player_reg_2025.csv").exists()


def test_unfinished_season_is_kept_if_you_ask_for_it(two_seasons):
    df = data.load_season_stats(through_season=2025)
    assert set(df["season"]) == {2024, 2025}
