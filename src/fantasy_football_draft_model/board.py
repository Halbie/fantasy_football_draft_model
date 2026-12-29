"""
board.py: Builds the draft board.

    ff-board                 # writes output/draft_board_<season>.csv
    ff-board --refit         # ignores cached fits and refits from scratch
    ff-board --teams 10 --quiet
    ff-board --market data_cache/adp_2026_espn_adp_ppr.tsv

research/pipeline.py (ff-research) runs all the backtests and checks whether
the model is any good. This file runs only the steps the board needs and reads
everything else from a cache, so it takes seconds once ff-build has run.

This caches:
  team_season_context              built by ff-build
  player_season_injury_features    built by ff-build
  model_<POS>, rookie_model_<POS>  saved the first time this runs
  age/games, durability, and mover correction fits

Every cache key includes a fingerprint of the data and code that produced it,
so changing either one forces a refit.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# The rookie model's smallest positions can leave a cross-validation fold with
# no valid scores, which makes numpy warn about an empty slice. It doesn't
# actually affect the final model, so I silence it.
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)

from fantasy_football_draft_model import artifacts
from fantasy_football_draft_model import injuries
from fantasy_football_draft_model import roster
from fantasy_football_draft_model import paths
from fantasy_football_draft_model.injuries import FIRST_SEASON as DEFAULT_INJURY_FIRST_SEASON
from fantasy_football_draft_model import scheme_data
from fantasy_football_draft_model import team_context
from fantasy_football_draft_model import durability_model
from fantasy_football_draft_model.config import DEFAULT_TEAMS, STARTERS
from fantasy_football_draft_model.data import (
    load_season_stats, load_player_bio, latest_available_season,
)
from fantasy_football_draft_model.market_blend import (
    BLEND_W, add_blend_rank, format_report, load_market,
)
from fantasy_football_draft_model.market_blend import key as mb_key
from fantasy_football_draft_model.features import (
    POSITIONS, POS_FEATURES, add_rate_features, add_context_features, build_supervised_panel,
    latest_season_inputs,
)
from fantasy_football_draft_model.model import last_train_season, run_all_cached
from fantasy_football_draft_model.rookie_model import (
    bio_draft_class_status, build_rookie_projections, run_all_rookie_cached,
)
from fantasy_football_draft_model.valuation import (
    add_vor_and_tiers, build_projections, compute_tier_gaps, draftable_pool_size,
    fit_age_games_model,
)

logger = logging.getLogger(__name__)

HERE = paths.ROOT
OUT_DIR = paths.OUT_DIR


# Caching the three fits:
# It caches the age/games model, the durability model, and the mover correction
def _cached_fit(name: str, key: dict, build, note: str = "", refit: bool = False):
    """Loads a fit from the cache if its key matches, or builds and saves it."""
    obj = None if refit else artifacts.load_object(name, key)
    if obj is not None:
        logger.info("%s: loaded from cache.", name)
        return obj
    obj = build()
    artifacts.save_object(name, obj, key, note=note)
    return obj


def _src(*names: str) -> str:
    """Fingerprint (hash) of these source files, for cache keys."""
    return artifacts.hash_files(*paths.source_files(*names))


@dataclass
class BoardInputs:
    """Everything between the raw data and the fitted models.

    Bundled into one object since research/pipeline.py needs the same pieces.
    """
    stats: pd.DataFrame
    bio: pd.DataFrame
    latest: int
    df: pd.DataFrame
    full_panel: pd.DataFrame
    team_context_df: pd.DataFrame | None = None
    scheme_df: pd.DataFrame | None = None
    season_injury_features: pd.DataFrame | None = None
    # The team each player will play for in `target_season`. Only used to
    # label the board, not as a feature (see roster.py).
    current_teams: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def target_season(self) -> int:
        """The season being drafted for."""
        return self.latest + 1


def load_inputs(verbose: bool = True, market_details_path: str | None = None) -> BoardInputs:
    """Turns the raw nflverse data into the fully featured player-season table.

    It reads the team context and injury tables from ff-build's cache.

    The file at `market_details_path` has a team column that helps label each
    player with his current team (roster.py).
    """
    say = print if verbose else (lambda *a, **k: None)

    # Load season stats and player bios.
    stats = load_season_stats()
    bio = load_player_bio()
    latest = latest_available_season(stats)
    say(f"Loaded {len(stats):,} player-season rows, {stats.season.min()}-{latest}")

    # Where each player is going.
    market_details = None
    if market_details_path and os.path.exists(market_details_path):
        market_details = pd.read_csv(market_details_path)
    current_teams, team_rep = roster.current_team_map(bio=bio, market_details=market_details)
    say(f"  current-team map: {team_rep['n_total']:,} players "
        f"({team_rep['n_market']} from the market file, {team_rep['n_bio']:,} from nflverse bio)")
    if team_rep["n_both"]:
        say(f"    the two sources overlap on {team_rep['n_both']}, agree on "
            f"{team_rep['n_agree']}, conflict on {team_rep['n_conflict']}")
    # Adds each player's next-season team and reports how many moved.
    stats = roster.add_target_team(stats, current_teams=current_teams, latest_season=latest)
    tt = roster.target_team_report(stats, latest)
    say(f"  moving into {latest + 1}: {tt['latest_moved']} of {tt['latest_rows']} players "
        f"with a {latest} season; training history {tt['hist_moved']:,}/{tt['hist_rows']:,} "
        f"({tt['hist_moved'] / max(tt['hist_rows'], 1):.1%})")

    # Builds the features. It only uses seasons before the backtest cutoff to
    # estimate the shrinkage M (model.last_train_season).
    df = add_rate_features(stats, bio, fit_seasons_max=last_train_season(), verbose=verbose)

    notes: list[str] = []
    seasons = range(int(stats["season"].min()), latest + 1)

    # Load the cached team context table.
    team_context_df = team_context.load_cached_team_context(seasons)
    if team_context_df is None:
        notes.append(
            "team_season_context artifact missing or stale -- pace/PROE/personnel features "
            "are filled to their all-missing default. Run `ff-build`."
        )
    else:
        say(f"  team-season context: {len(team_context_df):,} rows (cached)")

    # Load the offensive scheme data.
    try:
        scheme_df = scheme_data.load_scheme_data()
        say(f"  scheme-family rows: {len(scheme_df):,}")
    except Exception as e:
        scheme_df = None
        notes.append(f"scheme_data.csv unavailable ({e}) -- scheme_changed / "
                     f"new_team_scheme_mismatch fall back to all-missing.")

    # Add the team context and scheme features.
    df = add_context_features(df, stats, team_context_df, scheme_df)
    df = roster.add_move_features(df, team_context_df)
    df = roster.add_destination_context(df, team_context_df)

    # Load the cached injury table.
    season_injury_features = injuries.load_cached_injury_features(latest)
    if season_injury_features is None:
        notes.append(
            "player_season_injury_features artifact missing or stale -- the games-played "
            "model still runs on playing-time history (which needs only the stats table), "
            "but the injury candidates can't be evaluated against it this run. "
            "Run `ff-build`."
        )
    else:
        say(f"  player-season injury features: {len(season_injury_features):,} rows (cached)")

    # Training rows for every position.
    full_panel = pd.concat([build_supervised_panel(df, pos) for pos in POSITIONS],
                            ignore_index=True)

    # Add a note for each recorded team conflict between the market and nflverse.
    for c in team_rep["conflicts"][:20]:
        notes.append(f"team conflict for {c['k']}: market says {c['market']}, "
                     f"nflverse says {c['bio']} -- market wins, verify before drafting him")

    # The notes print once after the board is done.
    if verbose and notes:
        say(f"  {len(notes)} note(s) to read after the board -- see NOTE below.")

    return BoardInputs(stats=stats, bio=bio, latest=latest, df=df, full_panel=full_panel,
                       team_context_df=team_context_df, scheme_df=scheme_df,
                       season_injury_features=season_injury_features,
                       current_teams=current_teams, warnings=notes)


def fit_age_games(full_panel: pd.DataFrame, refit: bool = False) -> dict:
    cols = ["position", "age", "season", "label_games"]
    key = {"panel": artifacts.hash_frame(full_panel, cols),
           "n_rows": int(len(full_panel)),
           "code": _src("valuation.py")}
    return _cached_fit("age_games_model", key,
                       lambda: fit_age_games_model(full_panel),
                       note="per-position age->games bucket model", refit=refit)


def fit_durability(inputs: BoardInputs, age_games_model: dict, verbose: bool = True,
                    refit: bool = False) -> dict:
    """Fit the games-played model for each position. It only ships the version
    with injury history if that beat the age-only baseline when tested one
    season at a time (durability_model.fit_durability_model)."""
    say = print if verbose else (lambda *a, **k: None)
    baseline = {pos: age_games_model[pos]["cv_mae"] for pos in POSITIONS if pos in age_games_model}

    # Add the playing-time features.
    # Add the injury features if that cached table exists.
    panel = durability_model.add_availability_features(inputs.full_panel, inputs.stats)
    if inputs.season_injury_features is not None:
        panel = injuries.add_current_season_injury_features(panel, inputs.season_injury_features)
        panel = injuries.add_trailing_injury_history(panel, inputs.season_injury_features)

    # Cache it on the finished panel.
    key = {"panel": artifacts.hash_frame(panel),
           "n_rows": int(len(panel)),
           "baseline": {k: round(float(v), 6) for k, v in sorted(baseline.items())},
           "code": _src("durability_model.py", "injuries.py")}
    durability = _cached_fit(
        "durability_model", key,
        lambda: durability_model.fit_durability_model(panel, baseline),
        note="per-position games-played model + its candidate scoreboard", refit=refit)
    # Print which model shipped for each position and how it compared to the age-only baseline.
    for pos in POSITIONS:
        d = durability.get(pos)
        if d is None:
            continue
        if d["edge_mae"] is None:
            say(f"{pos}: {d['method']} -- not enough data to validate; keeping age-only baseline")
        else:
            flag = "" if d["edge_mae"] > 0 else "  <-- no edge over age-only baseline, keeping it"
            say(f"{pos}: shipped '{d['method']}'  cv_mae={d['cv_mae']:.2f} vs age-only baseline="
                f"{d['baseline_cv_mae']:.2f}  (edge {d['edge_mae']:+.2f} games){flag}")
            era = d.get("injury_era") or {}
            if era:
                # Show how each injury-report version did against the
                # playing-time version.
                ref = era.get(durability_model.BASE_CANDIDATE, {}).get("cv_mae")
                say(f"      injury-report candidates, {len(era) - 1} tried, scored on "
                    f"{d['n_injury_era_scored']} held-out rows from "
                    f"{DEFAULT_INJURY_FIRST_SEASON}+ (playing-time reference "
                    f"MAE={ref:.3f}):")
                for name, v in sorted(era.items(), key=lambda kv: kv[1]["cv_mae"]):
                    if name == durability_model.BASE_CANDIDATE:
                        continue
                    mark = "  <== beat it, shipped" if v["shipped"] else ""
                    se = f" +/- {v['se']:.4f}" if v["se"] is not None else ""
                    say(f"        {name:<32} MAE={v['cv_mae']:.3f}  "
                        f"delta={v['delta_vs_playing_time']:+.4f}{se}{mark}")
    return durability


def build_board(
    inputs: BoardInputs,
    results: dict,
    rookie_results: dict,
    teams: int = DEFAULT_TEAMS,
    starters: dict | None = None,
    verbose: bool = True,
    refit: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Turns the fitted models into the VOR board.

    Returns (board, extras). `extras` holds the in-between pieces
    research/pipeline.py looks at (age/games model, durability model, and
    tier gaps).
    """
    say = print if verbose else (lambda *a, **k: None)
    starters = dict(STARTERS if starters is None else starters)
    latest = inputs.latest

    # Fits the age/games and durability models.
    age_games_model = fit_age_games(inputs.full_panel, refit=refit)
    durability = fit_durability(inputs, age_games_model, verbose=verbose, refit=refit)

    season_inputs = {pos: latest_season_inputs(inputs.df, pos, latest) for pos in POSITIONS}
    # The latest season's rows, with exactly the same columns the durability
    # model was fit on.
    season_inputs = {
        pos: durability_model.add_availability_features(rows, inputs.stats)
        for pos, rows in season_inputs.items()
    }
    if inputs.season_injury_features is not None:
        season_inputs = {
            pos: injuries.add_trailing_injury_history(
                injuries.add_current_season_injury_features(rows, inputs.season_injury_features),
                inputs.season_injury_features)
            for pos, rows in season_inputs.items()
        }

    # A second model, fit for each position, that adjusts
    # projections for players changing teams. It fits on the shipped model's
    # errors and is only used if it helps (roster.fit_mover_correction). Players
    # staying on their team aren't impacted.
    say("Mover correction (second stage, team-changers only):")
    mover_correction = {}
    for pos in POSITIONS:
        p = inputs.full_panel[inputs.full_panel["position"] == pos]
        if not len(p):
            continue
        base = results[pos]["model"].predict(p[POS_FEATURES[pos]])
        key = {"position": pos,
               "panel": artifacts.hash_frame(p),
               "n_rows": int(len(p)),
               "base_pred": hashlib.sha256(
                   np.ascontiguousarray(base, dtype=np.float64).tobytes()).hexdigest()[:16],
               "code": _src("roster.py")}
        fit = _cached_fit(f"mover_correction_{pos}", key,
                          lambda p=p, base=base, pos=pos: roster.fit_mover_correction(
                              p, base, pos, verbose=False),
                          note=f"{pos}: team-changer residual correction + its gate",
                          refit=refit)
        mover_correction[pos] = fit
        say(roster.format_mover_correction(pos, fit))

    # Builds the veteran projections and labels which model made them.
    proj = build_projections(inputs.df, results, inputs.full_panel, season_inputs,
                              age_games_model=age_games_model, durability_model=durability,
                              mover_correction=mover_correction)
    # Labels each row with the model its position used.
    shipped_by_pos = {pos: results[pos]["metrics"]["shipped_model"] for pos in POSITIONS}
    proj["model"] = "veteran_" + proj["pos"].map(shipped_by_pos).fillna("ridge")

    # Adds the rookie projections.
    rookie_proj = build_rookie_projections(inputs.bio, rookie_results,
                                            latest + 1, age_games_model)
    if len(rookie_proj):
        say(f"Projected {len(rookie_proj)} incoming rookies across "
            f"{sorted(rookie_proj['pos'].unique())}")
        proj = pd.concat([proj, rookie_proj], ignore_index=True)
    else:
        _explain_missing_rookies(inputs.bio, latest + 1, say)

    # Rookies were just drafted and have no previous team, so their mover
    # adjustment is 0.
    if "mover_adj_ppg" in proj.columns:
        proj["mover_adj_ppg"] = proj["mover_adj_ppg"].fillna(0.0)
    else:
        proj["mover_adj_ppg"] = 0.0
    n_adj = int((proj["mover_adj_ppg"].abs() > 1e-9).sum())
    if n_adj:
        say(f"Mover correction applied to {n_adj} of {len(proj)} projected players "
            f"(mean {proj.loc[proj.mover_adj_ppg.abs() > 1e-9, 'mover_adj_ppg'].mean():+.2f} "
            f"PPG, range {proj.mover_adj_ppg.min():+.2f} to {proj.mover_adj_ppg.max():+.2f})")

    # Relabel each player with his current team.
    if inputs.current_teams:
        proj, team_rep = roster.apply_current_teams(proj, inputs.current_teams)
        say(f"Current teams applied to {team_rep['n_mapped']}/{team_rep['n_rows']} rows "
            f"({team_rep['n_unmapped']} keep last season's); "
            f"{team_rep['n_changed']} changed teams this offseason")
    else:
        proj["prev_team"] = proj["team"]
        proj["changed_team"] = False

    # Add VOR and tiers. Tiers only cover players who actually get drafted
    # (teams x roster spots), not the whole player pool.
    pool_size = draftable_pool_size(teams)
    board = add_vor_and_tiers(proj, teams, starters, pool_size=pool_size)
    # Tier gaps and each position's projection error.
    tier_gaps = compute_tier_gaps(board[board.tier > 0])
    resid_std_by_pos = {pos: results[pos]["metrics"]["resid_std"] for pos in POSITIONS}

    return board, {
        "age_games_model": age_games_model,
        "durability": durability,
        "tier_gaps": tier_gaps,
        "tier_pool_size": pool_size,
        "resid_std_by_pos": resid_std_by_pos,
        "proj": proj,
    }


def _explain_missing_rookies(bio: pd.DataFrame, target_season: int, say) -> None:
    status = bio_draft_class_status(bio, target_season)
    if not status["has_target_draft_class"]:
        say(f"No rookie projections: nflverse's player bio data doesn't have the "
            f"{status['target_season']} draft class yet (newest draft_year on file: "
            f"{status['newest_draft_year_in_bio']}). This is an upstream data-lag gap, not a "
            f"pipeline bug -- re-run once nflverse publishes the updated players.csv.")
    else:
        say("No rookie projections produced despite the draft class being present in bio data -- "
            "every position likely had too few historical rookie rows to validate a fit (see "
            "rookie_model.MIN_ROOKIE_ROWS). Proceeding with veteran board only.")


# The board you draft from needs two long file paths (--market and
# --market-details), and getting either wrong breaks the board without any
# error. So I have successful runs save which files they used, and a later run
# just reuses them.
# If there's no saved choice and more than one candidate file, it
# lists them and builds the unblended board instead of guessing.
CHOICE_PATH = os.path.join(OUT_DIR, "last_market_choice.json")
MARKET_GLOB = "adp_{season}_*.tsv"
DETAILS_GLOB = "*_{season}_full.csv"


def _remember_market(market: str | None, details: str | None) -> None:
    """Save which market files this run used."""
    if not market:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        with open(CHOICE_PATH, "w", encoding="utf-8") as f:
            json.dump({"market": market, "market_details": details}, f, indent=2)
    except OSError as e:  # can't save the choice, but don't fail the run
        logger.warning("Could not record the market choice (%s).", e)


def _recall_market() -> dict:
    """The market files the last successful run used, or {} if none."""
    try:
        with open(CHOICE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _newest_market_season(cache_dir: str) -> int | None:
    """The latest season any `adp_<season>_*.tsv` file in data_cache/ is for."""
    seasons = []
    for path in glob.glob(os.path.join(cache_dir, "adp_*.tsv")):
        m = re.match(r"adp_(\d{4})_", os.path.basename(path))
        if m:
            seasons.append(int(m.group(1)))
    return max(seasons) if seasons else None


def resolve_market(market: str | None, details: str | None,
                    say) -> tuple[str | None, str | None]:
    """Fill in whichever market paths weren't given, and print where each one
    came from. In order, it uses:
      1. what you passed on the command line
      2. what the last successful run used, if those files still exist
      3. the season's only candidate file in data_cache/
    """
    cache_dir = paths.CACHE_DIR
    remembered = _recall_market()
    target_season = _newest_market_season(cache_dir)
    if market is None and details is None and target_season is None and not remembered:
        return None, None

    # The market file.
    if market is None:
        prev = remembered.get("market")
        if prev and os.path.exists(prev):
            market = prev
            say(f"  market: {prev} (same as last run; --market overrides)")
        else:
            found = sorted(glob.glob(os.path.join(cache_dir,
                                                   MARKET_GLOB.format(season=target_season))))
            if len(found) == 1:
                market = found[0]
                say(f"  market: {market} (the only {target_season} file in data_cache/)")
            elif found:
                say(f"  no --market given and {len(found)} candidates for {target_season}; "
                    f"building the unblended board only. Pick one with --market:")
                for f in found:
                    say(f"      {f}")
            else:
                say("  no --market given and no adp_<season>_*.tsv in data_cache/; "
                    "building the unblended board only.")

    # The market details file.
    if market is not None and details is None:
        prev = remembered.get("market_details")
        if prev and os.path.exists(prev) and prev != remembered.get("market"):
            details = prev
            say(f"  market details: {prev} (same as last run)")
        else:
            found = sorted(glob.glob(os.path.join(cache_dir,
                                                   DETAILS_GLOB.format(season=target_season))))
            if len(found) == 1:
                details = found[0]
                say(f"  market details: {details} (the only {target_season} detail file)")
            elif found:
                say(f"  {len(found)} detail-file candidates for {target_season}; pass one with "
                    f"--market-details for bye weeks, injury tags and market team labels:")
                for f in found:
                    say(f"      {f}")

    return market, details


# A board built for a different league size won't overwrite the main file.
# `draft_board_<season>.csv` is the board for the league in config.py, which
# ff-draft and ff-payload read. Any other `--teams` writes
# `draft_board_<season>_<N>tm.csv` instead.
# Edit config.ValuationConfig to change your actual league settings.
def board_suffix(teams: int) -> str:
    """"" for the configured league size, or "_<N>tm" for any other."""
    return "" if int(teams) == int(DEFAULT_TEAMS) else f"_{int(teams)}tm"


def save_board(board: pd.DataFrame, latest: int, teams: int = DEFAULT_TEAMS) -> str:
    """Writes the board to output/ and returns its path."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"draft_board_{latest + 1}{board_suffix(teams)}.csv")
    board.to_csv(path, index=False)
    return path


# Columns written to the blended board.
BLEND_COLUMNS = ["blend_rank", "source", "market_rank", "board_rank", "tilt", "move",
                 "name", "pos", "team", "prev_team", "changed_team",
                 "market_team", "team_source_conflict",
                 "age", "proj_points", "mover_adj_ppg", "floor_points",
                 "ceil_points", "vor", "tier", "proj_games", "market", "blend_w",
                 # present only with --market-details
                 "fpts", "adp", "bye", "injury", "risk"]

# Columns to carry over from the market's detail file.
DETAIL_COLUMNS = ["fpts", "adp", "bye", "injury", "risk"]


def save_blended_board(board: pd.DataFrame, market_path: str, latest: int,
                       w: float = BLEND_W,
                       details_path: str | None = None,
                       teams: int = DEFAULT_TEAMS) -> tuple[str, dict]:
    """This writes two files: the blended board you draft from and
    `*_board_only.csv`, with players the board ranks but that have no ADP.
    """
    # Blends the board with the market.
    os.makedirs(OUT_DIR, exist_ok=True)
    market = load_market(market_path)
    blended, report = add_blend_rank(board, market, w=w)

    # Add the detail columns, matched by normalized name.
    if details_path:
        det = pd.read_csv(details_path)
        keep = [c for c in DETAIL_COLUMNS if c in det.columns]
        det = det.assign(k=det["name"].map(mb_key))[["k"] + keep]
        det = det[~det.k.duplicated(keep="first")]
        blended = blended.merge(det, on="k", how="left", suffixes=("", "_market"))

    # Write the blended board.
    cols = [c for c in BLEND_COLUMNS if c in blended.columns]
    sfx = board_suffix(teams)
    path = os.path.join(OUT_DIR, f"draft_board_{latest + 1}{sfx}_blended.csv")
    blended[cols].to_csv(path, index=False)

    if len(report["board_only"]):
        report["board_only"].to_csv(
            os.path.join(OUT_DIR, f"draft_board_{latest + 1}{sfx}_board_only.csv"),
            index=False)
    return path, report


def print_top_blend(blended: pd.DataFrame, n: int = 15) -> None:
    """Print the top of the blended board."""
    num = lambda v, w, sign="": ("-".rjust(w) if pd.isna(v)
                                 else f"{v:>{sign}{w}.0f}")
    print(f"\n--- TOP {n}, BLENDED ---")
    print(f"{'#':>3}  {'player':<24}{'pos':<5}{'tier':>5}{'mkt':>6}{'board':>7}"
          f"{'tilt':>7}{'move':>7}")
    for _, r in blended.head(n).iterrows():
        flag = "" if r.get("source", "blend") == "blend" else "  (market only)"
        # This is the blended board's own tier, so it doesn't match the same
        # player's tier on the final VOR board.
        tier = r.get("tier")
        tier_s = f"{int(tier)}" if pd.notna(tier) and int(tier) > 0 else "-"
        print(f"{int(r.blend_rank):>3}  {r['name']:<24}{r.pos:<5}"
              f"{('T' + tier_s) if tier_s != '-' else '-':>5}"
              f"{num(r.market_rank, 6)}{num(r.board_rank, 7)}"
              f"{num(r.tilt, 7, '+')}{num(r.move, 7, '+')}{flag}")


def print_top(board: pd.DataFrame, n: int = 5) -> None:
    """Prints the top `n` players by VOR at each position."""
    print(f"\n--- TOP {n} VOR BY POSITION ---")
    for pos in POSITIONS:
        print(f"\n{pos}:")
        for _, r in board[board.pos == pos].head(n).iterrows():
            print(f"   {r['name']:<24} proj {r['proj_points']:>6.1f}  "
                  f"(floor {r['floor_points']:>6.1f} / ceil {r['ceil_points']:>6.1f})  "
                  f"VOR {r['vor']:+.1f}  T{int(r['tier'])}")


def main() -> None:
    """Command-line entry point for ff-board."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teams", type=int, default=DEFAULT_TEAMS,
                    help=f"League size to VALUE the board at (default {DEFAULT_TEAMS}, "
                         f"from config.ValuationConfig.default_teams). Any other size "
                         f"writes draft_board_<season>_<N>tm.csv and leaves the "
                         f"canonical board alone -- this flag is for comparing "
                         f"leagues, not for changing the one you draft in.")
    ap.add_argument("--refit", action="store_true",
                    help="Ignore every cached fit -- position models, rookie models, "
                         "age/games, durability and the mover correction -- and refit "
                         "from scratch. Needed only if you suspect a cache problem: the "
                         "cache keys already cover data, features, config and source "
                         "changes.")
    ap.add_argument("--quiet", action="store_true", help="Only print the output path.")
    ap.add_argument("--fit-jobs", type=int, default=1, metavar="N",
                    help="How many positions to fit at the same time when they aren't "
                         "cached (default: 1). More than 1 can freeze or crash on "
                         "Windows.")
    ap.add_argument("--market", metavar="TSV",
                    help="Market ranking file (data_cache/adp_*.tsv schema). Optional: "
                         "with no value this reuses the file the last successful run "
                         "blended against, or the season's only candidate in "
                         "data_cache/, and prints which. When a market is in play, "
                         "this also writes draft_board_<season>_blended.csv, which "
                         "is the board you should actually draft from: six seasons "
                         "say this board LOSES to the market head-to-head but ADDS "
                         "signal on top of it, so it belongs in a blend, not on its "
                         "own. See market_blend.py.")
    ap.add_argument("--blend-w", type=float, default=BLEND_W, metavar="W",
                    help=f"Weight on the board in the blend (default {BLEND_W:.2f}, "
                         "chosen leave-one-season-out over 2020-2025). 1.0 is the "
                         "board alone, 0.0 is the market alone.")
    ap.add_argument("--market-details", metavar="CSV",
                    help="CSV from the same market source with a `name` "
                         "column plus any of fpts/adp/bye/injury/risk, merged onto "
                         "the blended board. Bye week and injury tag belong in front "
                         "of you at the draft and the six-column market schema has "
                         "nowhere to put them. Its `team_abbr` column is also the "
                         "first source consulted when relabelling the board with "
                         "each player's CURRENT team (see roster.py).")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s: %(message)s")
    verbose = not args.quiet
    say = print if verbose else (lambda *a, **k: None)

    say("=" * 70)
    say("FANTASY FOOTBALL DRAFT MODEL: draft board")
    say("=" * 70)

    # Picks the market files, loads the data, fits the models, and builds
    # the board.
    market, market_details = resolve_market(args.market, args.market_details, say)

    inputs = load_inputs(verbose=verbose, market_details_path=market_details)
    results = run_all_cached(inputs.df, refit=args.refit, n_jobs=args.fit_jobs, say=say)
    rookie_results = run_all_rookie_cached(inputs.df, inputs.bio, refit=args.refit, say=say)
    board, _ = build_board(inputs, results, rookie_results,
                            teams=args.teams, verbose=verbose, refit=args.refit)
    path = save_board(board, inputs.latest, teams=args.teams)

    # Blends with the market.
    blend_path, blend_report = None, None
    if market:
        blend_path, blend_report = save_blended_board(
            board, market, inputs.latest, w=args.blend_w,
            details_path=market_details, teams=args.teams)
        if args.teams == DEFAULT_TEAMS:
            _remember_market(market, market_details)

    # Prints the results and any notes.
    if verbose:
        print(f"\nSaved {len(board)} projected players -> {path}")
        print_top(board)
        if blend_path:
            print("\n" + "=" * 70)
            print("BLENDED BOARD: draft from this one")
            print("=" * 70)
            print(format_report(blend_report))
            blended = pd.read_csv(blend_path)
            print_top_blend(blended)
            print(f"\nSaved -> {blend_path}")
        for w in inputs.warnings:
            print(f"\nNOTE: {w}")
        print("\nNext: ff-draft --slot <your draft slot>")
    else:
        print(blend_path or path)


if __name__ == "__main__":
    main()
