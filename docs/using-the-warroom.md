# Using the War Room

The war room is the draft-day screen for this project. It's one HTML file, `warroom.html`, that you open in a browser and use during the draft. You log every pick as it happens, yours or your opponents', and the war room tells you who to take and why.

It doesn't need a server or an internet connection.

## Building the page

Run these from the repo folder before your draft:

```bash
ff-board      # builds the draft board, blended with ESPN's ADP for optimal results
ff-payload    # turn the draft board into a data file the page reads
ff-warroom    # put everything together into warroom.html
```

Then open `warroom.html` in any browser.

If ADP has moved and you want a fresher market, copy ESPN's Live Draft Results table into a text file first. Then run `python -m fantasy_football_draft_model.espn_adp paste.txt` and the three commands above again.

## Setting up your league

The first time you open the page it asks for your league settings:

- **Teams in the league.** Input your league size.
- **Your draft position.** The page shows which picks that gives you, like "#4, #29, #36…".
- **Rounds.** How many picks you make in total.
- **Starting lineup.** How many QB, RB, WR, TE, FLEX, K, and D/ST you start each week.

You can change any of this mid-draft with the settings button in the top bar, and your picks are kept.

## What's on the screen

**The top bar** shows the current pick and round, whose turn it is, and how far away your next pick is. The strip of ticks is the next couple dozen picks, with yours raised, so you can see how long the wait is. The bar turns red when it's your pick.

**The board** is the big list on the left. It's every player in draft order.

**The Call** is the dark box on the right. It names the one player our model says you should take.

**Cost of Waiting** sits under The Call. It shows how much each position loses if you pass on it now, waiting until your next pick.

**Your Team** shows your roster by slot, your bench, and the total board value of your picks.

On a phone the three right-hand sections move into tabs at the bottom: Board, The Call, and My Team, plus an Undo button.

## Logging picks

Log everyone's picks into the draft. The page can only tell who's still available if it knows who's been selected already.

- **Someone else's pick.** Tap the player on the board and hit **Someone else took him**, or hit **Gone** if he's the recommended player in The Call.
- **Your pick.** Tap the player and hit **Draft to my team**, or hit **Draft him** in The Call.
- **Mistakes.** Every pick pops up a message with an Undo button. **Undo last pick** in Your Team works too, and so does opening a drafted player and hitting **Put him back on the board**.
- **Starting over.** **Start over** clears every pick after asking you to confirm. Your league settings stay.

You can also use keyboard shortcuts:

| key | does |
|---|---|
| `/` | jump to search |
| `Enter` | mark the top search result as taken by someone else |
| `Shift+Enter` | draft the top search result to your team |
| `Ctrl+Z` / `Cmd+Z` | undo |

Your draft saves in the browser as you go, so refreshing the page or rebuilding it keeps your picks. A private or incognito window won't save anything.

## Reading the board

Each row shows:

- **Rank.** Where he sits on the whole board.
- **Position badge.** The color is the position and the number is his rank at that position, like RB7.
- **Name and details.** His team, his tier within his position, and flags for a new team or injuries.
- **Projected points** for the season (PPR).
- **Still there?** The chance he will still be available at your next pick. Under 25% turns red.
- **Value.** Season points above a player you could likely grab off waivers at the same position.

### Filtering and sorting

- **Position buttons** (All, QB, RB, WR, TE) show only that position, with a count of how many are left.
- **The team menu** shows only one NFL team. It works together with the position filter.
- **Search** matches player names, or a team abbreviation, like `KC`.
- **The sort menu** changes the order:
  - *Board order* is the default and contains the project's final draft ranking
  - *By projected points* sorts by raw projection, but does not factor in positions.
  - *By where he usually goes* sorts by ESPN's ADP.
  - *By who the room takes latest* sorts by which players last the longest in drafts, based on data collected from ESPN.
- **Hide drafted** removes drafted players instead of graying them out.
- **Show 60 more** loads further down the board.

### Tiers

Filter to a single position, stay in board order, and clear any search or team filter, and the list splits into tiers. A tier is a group of players who are worth about the same.

Each tier header says how many players in it are left and how many should still be there at your next pick. When lots will still be there, you can wait and spend this pick somewhere else. When only one or two will be, the tier is about to close, so take one now.

A header marked cliff means a big drop in value from the tier above. The last player before a cliff might be worth reaching for.

## The player panel

Tap any player to open his panel. The numbers across the top are:

- his position rank and overall rank
- projected points
- floor to ceiling, which is a realistic bad and good season for him
- board value
- where he usually goes in drafts
- the chance he's still there at your next pick

Two players with the same value can have very different ranges. The wider one is higher upside, and the narrower one is the safer starter.

Under the numbers is a short readout. Depending on the player it covers:

- **Late or early.** "40 picks late" means real drafts take him 40 picks after the model would. "40 picks early" means the room overvalues him. Under 12 picks, it just says the two agree.
- **Tier timing.** Whether to take someone in his tier now or wait.
- **Injury.** If he's out, doubtful, or on IR, his projection is marked down for the games he'll miss.
- **New team.** If he moved this offseason, his projection is corrected for team fit.

Some players also have a note about the player, usually an interesting fact or statistic on the player. 

## The Call

The Call names the one player the model recommends drafting, because you will miss out on the most by waiting until your next pick to draft their position.

Underneath, **If you'd rather** lists the best player at each other position and how many points picking him instead would cost you. **level** means it's essentially a tie, and you can take whoever you like.

Once your starting lineup is full, The Call switches to **Best player left** and just names the most valuable player remaining.

The Call only plans your QB, RB, WR, TE, and FLEX spots. It ignores kickers and defenses.

## Cost of Waiting

One bar per position shows how much value that position loses between your current pick and the next one. The tallest bar is the position that hurts most to wait for.

## Kickers, defenses, and missing players

The model doesn't project kickers or defenses. When you draft one, hit **Add a kicker, defense, or someone missing** above the board, type the name, and pick the position. It goes straight onto your team so your roster count stays right. The same button works for anyone else that is missing.

## Good to know

- Projections are for PPR leagues.
- For the most part, the board is a combination of 40% our model and 60% ESPN's ADP. After a lot of testing, I found this combination to be the most effective ranking. Only QBs are weighted differently.