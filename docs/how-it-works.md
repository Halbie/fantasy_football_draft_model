# How It Works

A walkthrough of the project in the order it runs, from downloading the raw NFL data to recommending a pick on your draft day. Each step says what happens, which file does it, and why I chose to make it that way.

The project is designed to determine how a player's stats one season predict his fantasy points the next year, also relying on information like age and the team's offensive scheme. It turns those predictions into season value, blends that value with where real drafts take players (ADP), and then treats each pick as a Markov decision process about timing instead of just taking the best player available.

## The commands

| command | when to run it | what it does |
|---|---|---|
| `ff-build` | once per data refresh | the slow precomputing (play-by-play, injury reports) |
| `ff-board` | before a draft | builds the draft board and the blended board |
| `ff-draft` | during a draft | terminal draft assistant |
| `ff-payload` + `ff-warroom` | before a draft | builds the war room web page |
| `ff-research` | when evaluating | backtests and calibration checks |
| `ff-rebuild` + `ff-benchmark` + `ff-pooled` | when evaluating | the six-season test against the market |

Steps 1 to 11 below are what `ff-build` and `ff-board` do. Steps 12 to 14 are for draft day. Step 15 is how to check the whole thing.

## 1. Downloading data

**Files:** `data.py`, `injuries.py`, `team_context.py`

Everything comes from [nflverse](https://github.com/nflverse/nflverse-data), a free public archive of NFL data:

- player season stats from 1999 to 2025, including usage stats like target share, air yards share, and EPA per play
- player bios (age, draft pick, current team)
- play-by-play for every game, and personnel data for which players were on the field
- weekly injury reports from 2009 on

Inputs stored in `data_cache/`:

- **ADP files.** Where players get drafted on average, for each season from 2020 to 2026. The 2026 file comes from pasting ESPN's live draft results into `espn_adp.py`.
- **`scheme_data.csv`.** Each team's offensive scheme by season (West Coast, Air Raid, etc.), taken from Pro Football Reference.

Every download is saved to disk the first time, so later runs don't need to download it again.

## 2. Precomputing the large parts

**Files:** `build_artifacts.py` (`ff-build`), `artifacts.py`

Play-by-play is about 480 MB compressed and shrinks to a table of around 860 team-seasons. The injury reports shrink to about 22,000 player-seasons.

`ff-build` makes these once and saves them. The saved files are labeled with what went into them. If any input or code changes, the label stops matching and the table gets rebuilt.

The team table has one row per team per season:

- pace, plays per game
- pass rate over expected, how much a team throws compared to expectation (only back to 2006)
- 11-personnel rate, how often they use 3 receivers, 1 running back, and 1 tight end (only back to 2016)
- how each of those changed from the year before

## 3. Building the feature table

**File:** `features.py`

Turns raw stats into a table the model can use. Each row is one player-season, and the target is that player's points per game the next season.

- It uses rates instead of totals, like targets per game and yards per carry. That way the model learns about role and efficiency instead of just who played more games.
- It shrinks small samples. A backup who played 4 games with great efficiency would otherwise get unfairly projected like a star. Each rate stat gets shrunk toward the position median based on how many games he played, using a method called Empirical Bayes shrinkage. The strength is estimated separately for each stat, since stats normalize at different rates. For instance, yards per game becomes reliable much faster than EPA per carry does.
- It drops seasons with fewer than 4 games. QBs also have a separate playing time minimum, so a backup who came in during garbage time in 5 games doesn't count as a QB season.
- It fills in missing stats. The row gets a "this was missing" flag, and the gap is filled with the position median as of that season or a zero, depending on the stat.
- It attaches the team information and stats for each player.

## 4. Fitting a model for each position

**File:** `model.py`

QB, RB, WR, and TE each get their own model.

Each position tries three candidates:

- a Ridge regression, a linear model with an L2 penalty, adding the sum of the squared coefficients to the error it minimizes, to ensure no single feature gets an unearned large weight. This keeps the model stable when features move together, like targets, catches, and receiving yards.
- a gradient-boosting model (GBM), which makes its predictions by adding up lots of small decision trees, each one correcting the mistakes of the ones before it. This allows it to pick up on patterns that the ridge model's simple weighted sum misses.
- a stacked blend of the two models

Whichever has the lowest error on held-out seasons gets used.

How it's tested:

- An out-of-time backtest. Models train only on seasons before 2020 and get tested only on 2020 onward.
- A dumb baseline. Every result is compared to a baseline that uses the logic of next season's points per game equals this season's. Here R² measures how well the model predicts next season's points per game, and the models beat the baseline at every position. For example, WR R² was 0.655 against 0.578 for the baseline.
- The market. A separate test checks whether the board's ranking knows anything that average draft position (ADP) doesn't. Over six seasons (2020 to 2025, 1,047 player-seasons), the board lost to ADP head to head in five of six. Its rank correlation with how players actually finished trailed the market's every year except 2022. But when used in conjunction with ADP, it helped noticeably. In a regression of end-of-season value rank on market rank and board rank, board rank was significant (t = +5.36, standard errors clustered by player). R² in this test went from 0.264 with ADP alone to 0.292 with the board added. The final board used this information, and blends 40% pure model with 60% ADP. Tested on held-out seasons, that blend beat pure ADP in five of six seasons.
- A walk-forward backtest. The model is retrained every year and predicts only the next season, to catch if it's falling apart over time.

The model also gives each player a floor and ceiling. There are two versions of this: a per-player model of a bad (20th percentile) and good (80th percentile) season, and a simple fixed range per position taken from the model's past errors. Each position uses whichever version scored better on held-out data. The per-player range only won at RB.

Fitted models get cached, so after the first run `ff-board` should take seconds.

## 5. Project the rookies

**File:** `rookie_model.py`

Rookies have no previous NFL season, so the main model can't see them at all. They get a separate, simpler model.

The core input is draft capital, since where a player gets picked is the best pre-season signal to that player's success. Draft value drops off steeply after the top picks, so pick number goes in as a curve instead of a straight line. I also tried college stats, combine numbers, and the drafting team's offense, but none of them helped, so I deleted them.

## 6. Correct for players who changed teams

**File:** `roster.py`

A player who switched teams still has features built from his old team's offense. A small second model, trained only on players who switched teams, adjusts their projection based on the move.

It's only used at QB and WR, where it showed improvement. At RB and TE it made things worse, so they remain untouched.

## 7. Turn points per game into season totals

**Files:** `durability_model.py`, `valuation.py`

Points per game times 17 would assume everybody plays every game. Instead, a separate model predicts how many games each player will play next season, using his age and his last two years of playing time. Season points are points per game times that.

## 8. Fix the team labels

**File:** `roster.py`

The stats table lists the team a player played for last season. On the 2026 board that was wrong for 110 of 579 players. The board gets relabeled with where each player is now, using nflverse's roster file and checking it against the ADP file.

## 9. Compute value and tiers

**File:** `valuation.py`

Raw points can't compare across positions. 300 points from a QB and 300 from an RB aren't worth the same, because replacement QBs score a lot more than replacement RBs.

- **Replacement level.** The model simulates every team in the league filling its starting lineup. The best player left over at each position sets that position's replacement level.
- **Value (VOR).** A player's projected points minus replacement level at his position.
- **Tiers.** A new tier starts where the next guy available is a big drop in value.

This makes `output/draft_board_2026.csv`.

## 10. Blend with the market

**File:** `market_blend.py`

Head to head, my board lost to ADP in five of six seasons. But, added on top of ADP, it still helped. The effect was positive in all six seasons. So instead of replacing the market with my model, I use them together.

- Blend rank = 40% board rank + 60% market rank. I picked 40% by fitting on five seasons and testing on the sixth, rotating through all six.
- QBs are the only position where the full 40% measured as too much, so the model's effect on them is cut in half. This is likely because there is a much smaller sample size for quarterbacks, so the model is less accurate.
- Players who missed last season have no stats to project from. They're added at market rank and pushed 60 spots down, because over six seasons they did about 37 points worse than players drafted around them. QBs are exempt from this rule, since the biggest positive surprises in that group were backup QBs who finally got a chance to start.
- Tiers get recut in the new order.

This makes `output/draft_board_2026_blended.csv`, the board you draft from.

## 11. Account for draft-day injuries

**File:** `valuation.py` (`apply_availability_discount`)

A player on IR on draft day isn't going to have a full season, so I artificially readjusted for players with injury markers:

| designation | games removed |
|---|---|
| IR | 9 |
| Out | 3 |
| Doubtful | 1 |
| Questionable | 0 |

This only lowers the model's half of the blend since ADP should already reflect the injury news.

## 12. Figure out who will still be there

**File:** `draft_mdp.py`

Each player gets an availability curve, the chance he's still on the board at any given pick. It's a normal distribution centered on where the market expects him to go.

## 13. Decide the pick

**Files:** `draft_mdp.py`, `exact_policy.py`

Taking the highest-value player is the wrong way to draft. The real question is which position will lose the most value before your next pick.

The draft is set up as a Markov decision process:

- the state is which roster spots you've filled
- the choice is which position to take
- between your picks, other players come off the board
- the reward is value

For each option, it looks at the value of the rest of the draft if you then keep taking the best available, and it picks the best total. `exact_policy.py` calculates that value exactly instead of simulating it, so the answer is the same every time. In tests on random boards, it never lost to always taking the best available and closed about 68% of the gap to a perfect draft.

The other output is the cost of waiting until the next round. For each position it's the best value available now minus the expected best value at your next pick.

## 14. Show it

**Terminal** (`draft_cli.py`, `ff-draft --slot 5`) shows the board, the recommendation, the cost of waiting, and how many points each alternative would cost you.

**War room** (`warroom/payload.py`, `warroom/build.py`):

1. `ff-payload` turns the blended board into `output/warroom_payload.json`. Along the way it:
   - lays projected points and value onto the board's order, so they only go down as you read down a position
   - adds the scouting notes from `data_cache/blurbs.md`, matched by player name
   - writes a lookup table of normal-distribution probabilities
2. `ff-warroom` puts the HTML, the JavaScript and that data file into one `warroom.html`.

See [using-the-warroom.md](using-the-warroom.md).

## 15. Check that it works

**Model accuracy** (`ff-research`) runs the out-of-time backtest, the walk-forward backtest, and a check that the floor-to-ceiling ranges catch the right share of real outcomes.

**The market test** (`ff-rebuild`, `ff-benchmark`, `ff-pooled`):

1. `ff-rebuild 2022` rebuilds the 2022 board using only data that existed before the 2022 draft. It refuses to build if anything from later leaks in.
2. `ff-benchmark` scores that board against the real 2022 ADP and what players actually scored. That was done for all six seasons from 2020 to 2025, and the scored seasons are saved in `output/`.
3. `ff-pooled` stacks all six (1,047 player-seasons) and runs a regression: among players the market ranked the same, did the ones my model liked more score more points?

Board rank added to market rank with t ≈ 5.4, with standard errors clustered by player so someone who shows up six times doesn't count as six independent data points. Adding the board raised R² from 0.264 to 0.292.

**Tests.** `pytest` runs 324 Python tests. Two Node suites check that the war room's JavaScript gives the same answers as the Python and that the board's numbers stay in order. A browser test clicks through the page at desktop, tablet, and phone sizes. CI is set up to run all of it on every push, and it also re-runs the market test to make sure the result still holds.