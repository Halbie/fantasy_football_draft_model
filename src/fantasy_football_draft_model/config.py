"""
config.py: Holds every setting the project uses in one place.

Each group of settings is its own frozen dataclass, and DEFAULT_CONFIG at the
bottom collects them all. If you want to change your league, edit
ValuationConfig.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class IngestionConfig:
    """Where the season stats and player bios come from."""
    first_season: int = 1999
    min_expected_games: int = 14
    stats_base_url: str = (
        "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_reg_{season}.csv"
    )
    players_url: str = (
        "https://github.com/nflverse/nflverse-data/releases/download/players/players.csv"
    )


@dataclass(frozen=True)
class FeatureConfig:
    """Settings for the Empirical Bayes shrinkage in features.py."""
    prior_games_weight: float = 8.0  # fallback M if it can't be estimated
    min_players_for_stabilization: int = 20


@dataclass(frozen=True)
class InjuryConfig:
    """Settings for the injury report data in injuries.py.

    nflverse's injury reports start in 2009, so first_season can't go any
    earlier.
    """
    injuries_base_url: str = (
        "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.csv"
    )
    first_season: int = 2009
    # How many past seasons count toward "games missed." I chose 3 to catch
    # repeat injuries without reaching back to seasons that don't really impact a player now.
    trailing_seasons_window: int = 3
    # Keywords that sort each injury into soft tissue or structural, matched
    # anywhere in the injury text. Soft tissue injuries
    # usually heal faster but come back more often. Structural ones usually
    # take longer and more often need surgery.
    soft_tissue_keywords: List[str] = field(
        default_factory=lambda: [
            "hamstring", "groin", "quad", "quadricep", "calf", "hip flexor",
            "oblique", "hip", "adductor", "ribs", "rib",
        ]
    )
    structural_keywords: List[str] = field(
        default_factory=lambda: [
            "knee", "acl", "mcl", "pcl", "meniscus", "ankle", "foot",
            "achilles", "shoulder", "back", "spine", "disc", "neck",
            "wrist", "hand", "finger", "thumb", "elbow", "fracture",
            "break", "pectoral", "labrum", "turf toe", "lisfranc",
        ]
    )
    # I tried sorting injuries by body part (knee, ankle, hamstring, and so
    # on), but it didn't work, since the report only
    # lists a body region, never a diagnosis. This means a torn ACL and a bruised
    # knee both just say "Knee." Players on IR also drop off the report, so
    # the worst injuries are almost always missing.
    
    dnp_practice_status: str = "Did Not Participate In Practice"
    # Status report as out means they missed a game.
    missed_game_statuses: List[str] = field(default_factory=lambda: ["Out"])
    request_timeout: float = 30.0
    max_retries: int = 3
    backoff_factor: float = 1.0


@dataclass(frozen=True)
class TeamContextConfig:
    """Settings for the team offense features in team_context.py: Pace, pass
    rate over expected (PROE), and how often a team uses 11 personnel.

    Each one comes from data that starts in a different year, so each has
    its own first season.
    """
    pbp_base_url: str = (
        "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
    )
    participation_base_url: str = (
        "https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_{season}.csv"
    )
    # Pace only needs basic play-by-play, so it goes back as far as the stats.
    pace_first_season: int = 1999
    # PROE needs nflfastR's expected-pass model, so 2006 on.
    proe_first_season: int = 2006
    # Personnel data starts in 2016.
    personnel_first_season: int = 2016
    # Drops team-seasons with fewer plays than this, so a short
    # season doesn't produce averages from a handful of plays.
    min_team_season_plays: int = 100
    request_timeout: float = 60.0
    max_retries: int = 3
    backoff_factor: float = 1.5


@dataclass(frozen=True)
class ModelConfig:
    """Settings for the position models in model.py."""
    # Ridge penalty values to try.
    alphas: List[float] = field(
        default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    )
    min_train_years: int = 3
    # The train/test cutoff at 2020.
    backtest_cutoff_label_year: int = 2020


@dataclass(frozen=True)
class ValuationConfig:
    """The league you personally draft in. These are the only settings you may
    need to change.

    Every VOR number is measured against replacement level, which depends on
    how many teams there are and how many starters each one has. So league
    size changes the order of the board, not just how it looks. For instance, in 16-team
    leagues, the replacement RB is RB33 instead of RB25 in a 12 team league.

    `default_roster_spots` is starters plus bench. Tiers only go that deep
    (teams x spots).
    """

    default_teams: int = 16
    default_roster_spots: int = 12   # 7 starters + 5 bench
    default_starters: Dict[str, int] = field(
        default_factory=lambda: {
            "QB": 1,
            "RB": 2,
            "WR": 2,
            "TE": 1,
            "FLEX": 1,  # RB / WR / TE
        }
    )


@dataclass(frozen=True)
class DraftMDPConfig:
    """Settings for the draft decision model in draft_mdp.py.
    """
    # Spread used by the fallback availability model when there's no ADP:
    # sigma = c * sqrt(rank). I set it at 1.8, meaning, for example, a player ranked
    # 36th usually goes within about 11 picks of there. calibrate_sigma_coef
    # can measure it instead.
    fallback_sigma_coef: float = 1.8
    # Where my k-th best player at a position usually goes, only used when
    # there's no ADP data:
    #
    #     expected_pick = scale * position_rank ** exponent
    #
    # This is a fallback if not fed any ADP data. I found my board rank to be biased by position.
    # So, this fixes that even without ADP data to draft against.
    #
    # I fit these weights on seven seasons of real ADP (Fantasy Football Calculator
    # 2020-2023, CBS 2024, DraftKings 2025, and ESPN 2026). Tested one held-out
    # season at a time, they beat raw board rank in all 7 test seasons (average
    # miss of 26.1 picks vs 52.0).
    fallback_pick_by_pos: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            #      exponent  scale
            "QB": (0.517, 27.696),   # QB1 goes around pick 28, QB12 around 100
            "RB": (1.028, 2.280),    # ~linear: RB k goes at about pick 2.3k
            "WR": (0.849, 3.991),
            "TE": (0.604, 23.467),   # similar shape to QB
        }
    )
    # The same curve fallback for when there's no position column, fit on overall board
    # rank instead. It also beat raw rank in all 7 seasons (miss of 31.3 vs
    # 52.0) but is about 5 picks worse than the per-position version.
    fallback_pick_pooled: Tuple[float, float] = (0.686, 3.525)
    min_sigma_coef: float = 0.5
    # How many players per position the model looks at. It only needs enough
    # to cover every pick in the draft. 120 covers a 12-team starting
    # lineup (84 picks) easily.
    max_candidates_per_pos: int = 120
    # Simulated drafts per option in the rollout. Every option at a pick uses
    # the same simulated drafts, so 400 is enough to separate the options.
    # ActionValue.std_error shows how precise each decision was.
    rollout_sims: int = 400
    # Simulations for monte_carlo_kth_best. Only used for tests.
    mc_sims: int = 2000


@dataclass(frozen=True)
class Config:
    """All the settings groups together."""
    ingestion: IngestionConfig = IngestionConfig()
    features: FeatureConfig = FeatureConfig()
    injuries: InjuryConfig = InjuryConfig()
    team_context: TeamContextConfig = TeamContextConfig()
    model: ModelConfig = ModelConfig()
    valuation: ValuationConfig = ValuationConfig()
    draft_mdp: DraftMDPConfig = DraftMDPConfig()


# The one settings object every other file reads from.
DEFAULT_CONFIG = Config()

# Shortcuts for the league settings most files use.
DEFAULT_TEAMS: int = DEFAULT_CONFIG.valuation.default_teams
ROSTER_SPOTS: int = DEFAULT_CONFIG.valuation.default_roster_spots
STARTERS: Dict[str, int] = DEFAULT_CONFIG.valuation.default_starters