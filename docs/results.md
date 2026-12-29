# Results: My Board Against the Market, 2020 to 2025

The main results here come from running `ff-pooled` on the scored seasons saved in `output/`, which takes a few seconds. The scored seasons themselves come from `ff-rebuild` and `ff-benchmark`, which take about 20 minutes each.

## 1. The question

Head to head, my board lost to average draft position (ADP) in five of six seasons. But, I wanted to know if it still helped when added on top of ADP.

## 2. The regression

```
rank(realized VOR) ~ market rank + board rank + season fixed effects
```

- **Percentile ranks within each season.** The seasons have anywhere from 140 to 240 players, so raw ranks wouldn't be comparable. If this worked, every season dummy should come out at 0.00, and they all do.
- **Standard errors clustered by player.** The 1,047 player-seasons come from 414 different players. I clustered by player so someone who shows up six times wouldn't count as six independent data points.
- **Value over replacement (VOR) instead of raw points.** 300 points from a QB isn't worth as much as 300 from an RB. The replacement level comes from that specific season.

## 3. Result

```
                coef      SE(clustered)      t        p
const         +0.2116        0.0261       +8.11    0.0000
market rank   +0.3371        0.0416       +8.11    0.0000
board rank    +0.2423        0.0452       +5.36    0.0000
d_2021        -0.0000        0.0276       -0.00    0.9991
d_2022        +0.0002        0.0282       +0.01    0.9936
d_2023        -0.0001        0.0272       -0.00    0.9985
d_2024        +0.0000        0.0272       +0.00    0.9991
d_2025        -0.0004        0.0250       -0.02    0.9873

R²   market + season FE = 0.264   ->   + board rank = 0.292   (+0.027)
```

In all three ranks 1 is the best, so a positive coefficient means players who were ranked higher finished better.

### Per season

| season | n | market ρ | board ρ | edge | blend50 | t (OLS) | t (robust) |
|---|---|---|---|---|---|---|---|
| 2020 | 165 | .454 | .446 | −.008 | .497 | +2.73 | +3.05 |
| 2021 | 169 | .505 | .401 | −.104 | .482 | +1.18 | +1.13 |
| 2022 | 140 | .494 | .537 | +.043 | .558 | +3.69 | +3.42 |
| 2023 | 172 | .503 | .485 | −.018 | .521 | +2.28 | +2.07 |
| 2024 | 161 | .495 | .484 | −.011 | .524 | +2.58 | +2.38 |
| 2025 | 240 | .595 | .558 | −.037 | .612 | +3.05 | +2.81 |

ρ is the rank correlation with how players actually finished, and blend50 is a 50/50 blend of my board and ADP. I included two *t* columns because they differ slightly. The robust one didn't assume the errors were the same size for every player.

### Did it get worse over time?

I also checked whether my board helped less in the recent seasons, in case the model was aging out due to changes in the game:

```
board rank            +0.2245   SE 0.0508   t +4.42
board x post2023      +0.0343   SE 0.0503   t +0.68   p 0.50
```

The difference is not distinguishable from zero, so I found no sign of it falling apart yet.

## 4. Picking the blend weight

This is the rank correlation for each season at different weights on my board, where 0.0 is pure ADP and 1.0 is pure board:

```
        0.0   0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8   0.9   1.0
2020  0.454 0.464 0.481 0.490 0.493 0.496 0.495 0.489 0.477 0.461 0.446
2021  0.505 0.506 0.508 0.505 0.498 0.482 0.469 0.456 0.442 0.422 0.401
2022  0.494 0.512 0.526 0.540 0.552 0.559 0.557 0.555 0.551 0.545 0.537
2023  0.503 0.512 0.514 0.517 0.517 0.521 0.517 0.510 0.501 0.493 0.485
2024  0.495 0.507 0.517 0.520 0.525 0.524 0.520 0.514 0.504 0.494 0.484
2025  0.595 0.601 0.611 0.615 0.613 0.612 0.607 0.596 0.585 0.574 0.558
```

I picked the weight by fitting on five seasons and testing on the sixth, rotating through all six. The blend beat pure ADP in five of six seasons, and beat my board alone in all six. 2021 was the exception, where blending cost 0.023 of ρ.

The final blend I landed on is `0.4 * board_rank + 0.6 * market_rank`.

## 5. Which positions it helped at

This table shows whether players my board ranked higher than the market did ended up with more value, controlling for their market rank. It covers all six seasons and is bootstrapped by player:

| scope | n | partial ρ | 95% CI | P(>0) |
|---|---|---|---|---|
| ALL | 1047 | +0.182 | [+0.110, +0.253] | 1.000 |
| QB | 138 | −0.047 | [−0.231, +0.144] | 0.308 |
| RB | 363 | +0.102 | [−0.018, +0.212] | 0.952 |
| WR | 424 | +0.156 | [+0.050, +0.257] | 1.000 |
| TE | 122 | +0.041 | [−0.197, +0.251] | 0.612 |

WR is the only position that's distinguishable from zero on its own. QB and TE both had wide ranges that include zero, so this table can't say much about either one.

### When my board and the market disagreed

For every pair of players my board ordered differently from the market, how often was my board right?

```
pooled disagreeing pairs : 21,172
board's call was right   : 47.7%
player-level bootstrap   : [44.2%, 51.5%]   P(>50%) = 0.125
```

Treating all 21,172 pairs as independent would make the range about a fifth as wide and give p = 2e-11. But, the same players show up in lots of pairs, so I bootstrapped by player instead.

## 6. Players who missed last season

Players who missed last season have no stats to project from, so my board couldn't see them at all. In 2021 it was missing Christian McCaffrey (ADP 1.2) and Saquon Barkley (ADP 12.0), and in 2022 it was missing Cam Akers, Travis Etienne, and J.K. Dobbins. By season, these players made up 3.9 / 5.0 / 2.7 / 2.6 / 2.0 / 1.6% of the points scored.

My first instinct was to trust the market ADP on them. The data said otherwise. Over six seasons, those 48 players did 37.4 points of VOR worse than players drafted around them, 95% CI [−54.5, −19.4], t = −4.17, p = 0.0001. They're now added at market rank and pushed 60 spots down.

QBs are exempt from this rule. They only did 18.9 points worse, compared to 52.5 for RBs and 51.2 for WRs, and the four biggest positive surprises were all QBs: Jordan Love +121, Rodgers +79, Newton +48, and Roethlisberger +43. Pushing QBs down too scored slightly better overall (.5427 vs .5410), but it did worse in 2020 and 2023. I chose to exempt them.

### What each adjustment added

| configuration | mean ρ, six seasons |
|---|---|
| market alone | .5089 |
| blend, without the missing players | .5329 |
| + add them at market rank | .5336 |
| + push them 60 spots down, except QBs | .5416 |
| + cut the model's effect on QBs in half | .5438 |

Together the adjustments added 0.0109 of ρ and helped in four of six seasons (paired t = +1.37). Most of that came from pushing the missing players down, which added 0.0080 and helped in five of six. Halving the model's effect on QBs added 0.0022 and helped in three of six. Adding the missing players without pushing them down did almost nothing, and cost 0.025 in its worst season.

## 7. The worst season

2021 was the worst season by far. My board ranked Deshaun Watson 15th, 150 spots higher than the market did, but due to off the field issues, he didn't play a single snap. My board's rank correlation at QB was .190 that year, against the market's .697.

## 8. Running it yourself

```bash
ff-rebuild 2022                                     # rebuilds the 2022 board, ~20 min
ff-benchmark 2022 data_cache/adp_2022_ffc_ppr.tsv \
             output/draft_board_2022_current_code.csv ffc
ff-pooled                                           # runs the test on every scored season
```

ADP came from Fantasy Football Calculator (2020 to 2023), CBS (2024), and DraftKings best-ball (2025), all saved in `data_cache/`. `ff-benchmark --check` rescores a season and compares it to the saved file.