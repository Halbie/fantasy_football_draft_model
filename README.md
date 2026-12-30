# Fantasy Football Draft Model

A fantasy football draft tool built on a projection model. It predicts each player's fantasy points using 25 years of NFL data, blends those predictions with where players are generally drafted, and then treats each pick as a question of which player will add the most over the best substitute at their position available at your next pick.

![The war room, the draft-day screen](web/shot-desktop-light.png)

**[Open the war room](https://halbie.github.io/fantasy_football_draft_model/)**

I built the model and then used Claude to build a web page for a smooth draft day user interface.

## The result

I tested the model against average draft position (ADP) over six seasons, 2020 to 2025 (1,047 player-seasons).

- On its own, it lost to the market in five of the six seasons.
- However, it is still useful. Among players the market priced the same, the ones my board liked more scored more (t ≈ 5.4, standard errors clustered by player).
- In the final version I used it as a correction to ADP. Blended at 40% board and 60% market, it beat ADP alone in five of six seasons.

Full results write-up: [results.md](docs/results.md)

## The docs

- **[Using the War Room](docs/using-the-warroom.md)**: how to use the draft-day screen
- **[How I Built It](docs/how-i-built-it.md)**: how I built the project
- **[How It Works](docs/how-it-works.md)**: how the pipeline works

## Running it

Needs Python 3.11 or newer.

```bash
pip install -e ".[dev]"

ff-build                  # once per data refresh, downloads the NFL data and precomputes the slow parts
ff-board                  # builds the draft board (the first run can take 30 minutes)
ff-draft --slot 5         # terminal draft assistant
ff-payload && ff-warroom  # builds warroom.html, the draft-day web page

ff-pooled                 # runs the six-season market test from the saved results
python -m pytest          # 324 tests
```

## Data

Player stats, play-by-play, injury reports and draft history came from [nflverse](https://github.com/nflverse). The offensive scheme labels came from Pro Football Reference. ADP came from Fantasy Football Calculator (2020 to 2023), CBS (2024), DraftKings best-ball (2025) and ESPN (2026).

## Copyright

Copyright © 2026 Adin Halbfinger. All rights reserved. You're welcome to view the code and use it personally, but not to sell or republish it. See [LICENSE](LICENSE) for the details.
