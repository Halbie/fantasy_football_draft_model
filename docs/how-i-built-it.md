# How I Built It

This is how I built the project, roughly in the order I made it.

## 1. Starting the code

My first version was one Python script with the idea to take a player's stats from last season and use them to predict his fantasy points per game this season. I pulled season stats from nflverse, a free public archive of NFL data, built a table where each row was a player-season, and fit a Ridge regression for each position.

It produced a ranked list which looked reasonable. At this point though, I had no way to test whether it was actually any good.

## 2. Testing the output

Most of the early work wasn't actually improving the model yet. Instead I spent a lot of time figuring out how to measure its success.

I originally thought to randomly select years to use purely as test years. But, if you shuffle all the seasons and split them randomly, the model would be trained on some years occurring after the years it was tested on. Since all of the data is chronological, I thought this would be inaccurate, since it would mean I would be doing tests that were never possible in real life. Additionally, the game of football has progressed a lot in the past 25 years, so to test our model on a season 2 decades ago, using a model trained on data from last year wouldn't work so well.

Instead I instituted an out-of-time backtest. The model trains only on seasons before a specific cutoff year and tests only on seasons after it.

Next, the ridge model has a penalty setting, which I set by testing different values on held-out pieces of the data. The issue is, to start I had put every feature on the same scale using the averages from all of the data, which included those held-out chunks. So the model already had a little information about the data it was being tested on.

To fix this, I added cross-validation that only ever trains on earlier years, with the scaler inside a scikit-learn `Pipeline` so it gets fit anew inside every fold.

Now I had R² values for each position, telling me how accurate my model was. The issue is, I had no clue how to read it. I had no idea what R² values I was targeting, or whether I should be pleased with my results.

I decided to create a dumb baseline to beat, following the logic that next season's points per game would equal this season's. Every backtest now scored the model and this baseline on the same rows. I was pleased to find that the model beat it at every position. For example, WR R² was 0.655 against 0.578.

I wanted to make sure though that my model was not decaying, and getting worse by the year. I figured that a model trained once through 2019 and tested on 2020 to 2025 could eventually fall out of use.

So I added a walk-forward backtest that retrains every year and predicts the next season using the new model. Now I could catch if the model was falling apart over time.

## 3. Cleaning up the inputs

A lot of players don't play a full season. Some players come in off the bench for a couple of games, or get injured early in the year, but put up incredible stats in the few games they play. My model had no way to account for these one-hit wonders, meaning a backup who played 4 games with great efficiency would get unfairly projected like a star.

First, I reweighted rows by how much of a season they covered. Second, I made it such that rate stats get shrunk toward the position average based on how many games are behind them, using a method called Empirical Bayes shrinkage. I started with one shrinkage strength for everything, but realized stats normalize at different rates. For instance, yards per game becomes reliable much faster than EPA per carry does. So I made the model estimate the strength of shrinkage per stat, again using only training seasons so the test data can't influence it.

Similarly, I found that despite having a minimum-games filter, a handful of backup QBs who came into games in garbage time found their way into the model. Their seasons were just noise, and contributed nothing of value to the model, so I had to remove them, instituting a separate playing time minimum for QBs.

Some stats didn't exist for every player or every year. To make sure the model still ran smoothly, I flagged all of these with a "this was missing" flag, and filled the gap with the position median as of that season. The median only uses seasons up to that point.

## 4. Improving the model and adding a floor and ceiling

I decided to test a fancier gradient-boosting model (GBM). A GBM makes its predictions by adding up lots of small decision trees, each one correcting the mistakes of the ones before it. This allows it to pick up on patterns that the ridge model's simple weighted sum misses. For instance, age tends to matter more for players who get a lot of carries. In the GBM the weight of age for these players would rise, whereas in the ridge model it would stay constant per position. I also tested a stacked blend of the two models. I didn't want to automatically assume the fancier model won, since with a smaller sample size, it's possible for the model to pick up on meaningless noise, so each position uses whichever of the original Ridge, boosting, or the blend has the lowest error on held-out seasons.

I also wanted a floor and ceiling for every player, because two players with the same projection can have different risk levels. I tried quantile regression, a per-player model of a bad (20th percentile) and good (80th percentile) season, and compared it against a simple fixed range per position.

I was surprised to find that the per-player version wasn't always better. At QB it was very badly calibrated, covering only 51% of real outcomes when it was supposed to cover 60%.

So, like the ridge vs. GBM model decision, each position uses whichever version scored better on held-out data. The per-player range only won at RB. I think it won at RB because running back roles are clearly defined and identifiable by the stats. Furthermore, floor/ceiling numbers are very clearly related to the running back's role in the offense, meaning the model could easily generate an accurate and unique floor/ceiling for each player at the position.

## 5. Translating points per game to draft value

There is more to a fantasy football draft decision than straight points per game, so the model projecting fantasy ppg was not enough.

First I wanted to estimate games played. Older and more injury prone players are often discounted in drafts, because there is a legit risk that they won't play all 17 games. Most notably, Christian McCaffrey often falls in draft boards because while he is undeniably a top fantasy running back when he's on the field, he has failed to stay healthy for his whole career. At first I projected games with a simple table of median games by age.

But, when I compared it to just predicting every player's position median, the age table was barely better.

I set up several candidate models and scored them all the same way. My model which used age plus the player's last two years of playing time won at every position. I expected injury-report features to help too, but they lost everywhere. Last year's playing time already captured everything that the injury report could have helped with. Additionally, the injury report was not detailed in injury type, just location, meaning it was impossible to judge how serious the injury was based on the report.

In fantasy, quarterbacks almost always score the most points. And yet, they are rarely drafted in the first round, because 300 points from a QB isn't worth as much as 300 from an RB. What matters is not raw projected points, but rather projected points over replacement. I simulated every team in the league filling its lineup, and the best player left over at each position set the replacement level. A player's value for the draft was his projection minus that replacement level.

I then added draft tiers. Certain players are head and shoulders above the next guy available, and I wanted to make it clear when this was the case vs. when 2 players were neck and neck, with my model making a call between the two that could really go either way.

## 6. Rookies

My next problem was the absence of rookies. The model needs last season's stats, so rookies were completely invisible.

I created a separate rookie model trained on each past rookie's first season. The core input is draft capital, since where a player gets picked is the best pre-season signal to that player's success. Draft value drops off steeply after the top picks, so I entered pick number as a curve instead of a straight line.

I tried to add more to the model, and kept getting stuck.

- **College production.** I pulled college stats from the CollegeFootballData API. It only allows 1,000 requests a month, so I wrote a script that pulled everything once into a local cache. When I finally had my data, and added it to the model, it beat the original draft capital version in a whopping 0 of 20 tests. The college usage data doesn't exist before 2013, so the majority of our training seasons were useless.
- **Combine numbers.** I then tried using combine results. This version won 2 of 20 tests, both barely. About half of players skip combine drills, often top prospects who don't want to risk tanking their stock, so the combine measurements were far from a success.
- **The drafting team's offense.** This one looked like it worked, with a big improvement for QBs. When I looked into it though, it turned out to be a leak. Each rookie's row had his own rookie season's team stats, which was being used in training. When I rebuilt it with the previous season's team data, it lost in 18 of 20 tests.

I deleted all three trials since none of them helped.

## 7. Team context

I wanted each player's offense in the model. The model should know how fast the team plays, how much it passes compared to other teams, and how often it uses certain formations. These stats came from nflverse play-by-play.

Each of these stats began being tracked at different points. Pace goes back to 1999, pass rate over expected only to 2006, and personnel data only to 2016.

I included each feature only for the seasons it really exists for. Missing years get flagged instead of filled in with made-up zeros.

At this point each run became painfully slow. The play-by-play is about 480 MB compressed, and every run was reading and aggregating all of it just to produce the same 860-row table, and then refitting every model on top of that.

I created a cache for anything derived. Each saved table or model is labeled with exactly what went into it. If anything changes the label doesn't match and it gets rebuilt. If nothing changed it will load instantly.

## 8. Offensive scheme data

On top of the stats regarding the team's offense, I wanted to know when teams changed offensive systems, or when an individual player moved into a very different one.

I found that Pro Football Reference lists an "Offensive Scheme" field on every team-season page back to 1999, so I collected it from there.

Unfortunately, not everything came through correctly. Some team-seasons came back wrong or didn't come back at all, so I went through the results, corrected the bad entries by hand, and added the team-seasons that were missing.

## 9. Turning the model into a draft strategy

Even with value over replacement, "take the best player available" is the wrong way to draft. The real question at each pick is which position will lose the most value before your next pick.

I built a backtest that replayed full snake drafts for past seasons, with one team drafting off my board and the rest drafting off of average draft position (ADP).

I set the draft up as a Markov decision process. The state is which roster spots you've filled, the choice is which position to take. Between your picks other players come off the board based on where the market expects them to go. For each option, it looks at the value of the rest of the draft if you then keep taking the best available, and it picks the best total.

This had two bugs that I found.

- I originally used a formula to estimate how good your later picks would be, and it lost to just taking the best player available at every draft slot. Say you took a star RB at pick 3 and wanted your RB2 at pick 27. The formula assumed you'd have to skip the best RB left at 27, since you already had one. But your RB1 would have been long gone by then anyway, so it made you skip out on a good RB2. I switched then to an approach where I played out the entire rest of the draft for each option, comparing the final teams before making a recommendation. This removed the bug.
- I first centered each player's availability on his raw ADP rank. But if every team still needed running backs, you wouldn't take a QB even if he had the highest ADP available. I recentered around a mock draft instead, which fixed the 2023 test board from beating best available at 0 of 12 draft slots to beating it at 11 of 12.

To make sure the policy really works, a test built random boards and compared it to both "best available" and the true best draft found by checking every possibility. It never lost to best available and closed about 68% of the gap to perfect.

## 10. Splitting up the scripts

At this point, one script built the board and ran every backtest. Getting a board took 15 to 20 minutes.

So, I instituted separate commands for separate jobs. One builds the slow cached tables, one builds the board, one runs the research, and one is a terminal draft assistant that shows you your recommendation, the cost of waiting at each position, and how many points each alternative would cost you.

## 11. Testing against the market

My draft backtest gave encouraging averages, but when I looked closer, it didn't actually tell me anything.

The confidence interval contained zero for every strategy. The same rule scored +110 in one season and −125 the next. I only had six seasons of testing, which means six data points, and six data points of something that noisy can't really prove anything.

For each of the six seasons from 2020 to 2025, I rebuilt the board using only data that existed before that draft. Then I scored it against that season's real ADP and what players actually did. That gave 1,047 player-seasons instead of 6 seasons. Then I ran a regression: among players the market ranked the same, did the ones my model liked more score more points?

Head to head, my board actually lost to ADP in five of six seasons. But, I realized that added on top of ADP, it still helped. The effect was positive in all six seasons, and pooled it came out at t ≈ 5.4. I clustered standard errors by player, so that each independent season for each player didn't count on its own.

I resorted not to replacing the market with my model, but instead using them together. The board blends 40% my ranking with 60% ADP. I picked 40% by fitting on five seasons and testing on the sixth, rotating through all six, so the weight wasn't tuned on the data it's judged on.

2021 was the worst season by far. One of the biggest misses was Deshaun Watson, who my model ranked 15th, but due to off the field issues, he didn't play a single snap.

## 12. Adjustments to the blended model

Players who missed last season have no stats to project from. My first instinct was to trust the market ADP on them. The data said otherwise. Over six seasons they did about 37 points worse than players drafted around them. They're now added at market rank and pushed 60 spots down. QBs are exempt from this rule, since the biggest positive surprises in that group were backup QBs who finally got a chance to start.

## 13. Players on the wrong team

I noticed that the board listed Kenneth Gainwell on Pittsburgh when he'd signed with the Tampa Bay Buccaneers before the season. The stats table stores last season's team, and on the 2026 board that was wrong for 110 of 579 players.

I relabeled the board using nflverse's roster file and checked it against the market's team list. They agreed on all 183 players they share. I had to normalize team abbreviations (`JAX`/`JAC`, `GNB`/`GB`, etc.).

I now had to adjust the features script to make sure that players were being projected using the stats regarding their new offenses. I tried rebuilding the team features around the new team twice. Both helped players who moved but hurt the 73% who didn't, so overall they did nothing.

I made a small second model trained and executed only on players who switched teams. It's only used at QB and WR, where it showed improvement. RB and TE remained untouched on that front, likely since their usage and stats aren't as directly affected by numbers like pace and pass rate.

## 14. Problems with ADP

For this year I used ESPN's ADP. ESPN lists every undrafted player at 170, and hundreds of players aren't listed at all. For all of those, my availability model had been falling back to my own model's rank as their expected draft spot. Players only my board liked looked like they'd get taken early, so the model wanted to reach for them, even though they weren't even listed in ESPN's ADP ranking. The correlation between how much my board liked a player and how much that fallback moved him up was 0.79. But if nobody else wants a player, you can wait on him as long as possible.

I changed availability now to only use market data. Players with a real ADP use it. Players ESPN still ranks past 170 use a line fit from rank to pick. Everyone unranked gets one shared spot past the end of the list.

Separately, the availability math charged every pick between now and your next pick, including your own. Say for instance, you are looking ahead, not to your upcoming pick, but the pick after. The model would calculate the odds of a player surviving until that pick counting your pick as an opportunity for that player to be selected, at the probability calculated using the ADP data.

I adjusted this so that only other teams' picks count.

The games model ignores injury reports for good reason, but a player on IR on draft day isn't going to have a normal season, and their draft stock should be adjusted accordingly. I added an override to take games off for IR, Out and Doubtful before ranking. It only lowers the model's half of the blend, since ADP should already reflect the injury news.

## 15. The war room

The terminal tool worked, but I wanted something anyone could use on draft day, with one clear recommendation and the reasoning available if you want it. For this I enlisted the help of Claude, to build a draft day war room utilizing my model.

On top of the model, I used Claude to add scouting notes, a short line or two per player for the things a stats model can't know, like depth charts, quarterback changes and injuries. Notes never affect the rankings, which are built purely by my model.