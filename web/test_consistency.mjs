/* The invariants the board's internal consistency rests on. Each one of these
   was false in the first build. */
import { readFileSync } from "fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { recommend, scarcityCurve, needsSlot, slotsFilled, remainingStarterPicks,
         myPickNumbers, useLogPhiTable } from "./draftview.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const PAYLOAD = JSON.parse(readFileSync(
  process.env.FF_PAYLOAD || join(HERE, "..", "output", "warroom_payload.json"), "utf8"));
useLogPhiTable(PAYLOAD.meta.logphi);
const P = PAYLOAD.players, META = PAYLOAD.meta;
const POS = ["QB", "RB", "WR", "TE"];
const starters = { QB: 1, RB: 2, WR: 2, TE: 1, FLEX: 1 };
let fail = 0, checked = 0;
const bad = (m) => { fail++; console.log("  FAIL " + m); };

// The payload is the board's order.
for (let i = 1; i < P.length; i++) {
  checked++;
  if (P[i].i !== P[i - 1].i + 1) bad(`board ranks not contiguous at ${P[i].n}`);
}

// 1. Value never rises as you read down the board, within a position.
for (const pos of POS) {
  const s = P.filter((p) => p.p === pos);
  for (let i = 1; i < s.length; i++) {
    checked++;
    if (s[i].v > s[i - 1].v + 1e-9) bad(`${pos} value rises: ${s[i - 1].n} ${s[i - 1].v} -> ${s[i].n} ${s[i].v}`);
  }
}

// 2. Tier never runs backwards down the board, and is contiguous from 1.
for (const pos of POS) {
  const s = P.filter((p) => p.p === pos && p.tr > 0);
  for (let i = 1; i < s.length; i++) {
    checked++;
    if (s[i].tr < s[i - 1].tr) bad(`${pos} tier runs backwards at ${s[i].n}`);
  }
  const ids = [...new Set(s.map((p) => p.tr))].sort((a, b) => a - b);
  checked++;
  if (ids.some((t, i) => t !== i + 1)) bad(`${pos} tier ids not 1..k: ${ids}`);
}

// 3. A tier is a contiguous run of the board -- never interleaved.
for (const pos of POS) {
  const s = P.filter((p) => p.p === pos && p.tr > 0);
  const seen = new Set();
  let cur = null;
  for (const p of s) {
    if (p.tr !== cur) {
      checked++;
      if (seen.has(p.tr)) bad(`${pos} tier ${p.tr} is interleaved, not one run`);
      seen.add(p.tr); cur = p.tr;
    }
  }
}

// 4. Every tier boundary is a real drop in value, and no tier spans more than
//    valuation.MAX_TIER_SPREAD_PPG allows. (A tier is a run you could take in
//    any order -- NOT a flat plateau -- so spread inside one is legal up to
//    that bound; only the boundary has to be a genuine step down.)
for (const pos of POS) {
  const s = P.filter((p) => p.p === pos && p.tr > 0);
  const maxSpread = META.tier_bounds[pos].max_spread;
  for (let i = 1; i < s.length; i++) {
    if (s[i].tr === s[i - 1].tr) continue;
    checked++;
    if (s[i - 1].v - s[i].v <= 1e-9) bad(`${pos}: tier cut with no value drop at ${s[i].n}`);
  }
  const byTier = new Map();
  s.forEach((p) => { (byTier.get(p.tr) ?? byTier.set(p.tr, []).get(p.tr)).push(p.v); });
  for (const [t, vals] of byTier) {
    checked++;
    const span = Math.max(...vals) - Math.min(...vals);
    if (span > maxSpread + 1e-6) bad(`${pos} tier ${t} spans ${span.toFixed(1)} > max ${maxSpread}`);
  }
}

// 4b. RESOLUTION. A draft helper names one player, so the board has to be able
//     to tell players apart. Isotonic pooling gave 17-24 distinct values across
//     a position's top 60 with runs of up to 29 identical -- "it's a wash"
//     dressed up as an answer.
for (const pos of POS) {
  const top = P.filter((p) => p.p === pos).slice(0, 60);
  const distinct = new Set(top.map((p) => p.v.toFixed(4))).size;
  checked++;
  if (distinct < 50) bad(`${pos}: only ${distinct}/60 distinct values in the top 60`);
  let run = 1, worst = 1;
  for (let i = 1; i < top.length; i++) {
    run = top[i].v === top[i - 1].v ? run + 1 : 1;
    worst = Math.max(worst, run);
  }
  checked++;
  if (worst > 3) bad(`${pos}: ${worst} players in the top 60 share one value`);

  // CONCENTRATION, as a SHARE of the position's tiered pool -- the mirror of
  // the gate in warroom/payload.py. See the comment there for the two boards,
  // three days apart, that showed a flat `> 12 players` measures pool size
  // rather than concentration: it failed the less concentrated of the two.
  const sizes = new Map();
  P.filter((p) => p.p === pos && p.tr > 0).forEach((p) => sizes.set(p.tr, (sizes.get(p.tr) ?? 0) + 1));
  checked++;
  const biggest = Math.max(...sizes.values());
  const tiered = [...sizes.values()].reduce((a, b) => a + b, 0);
  if (biggest > Math.max(12, tiered / 3)) {
    bad(`${pos}: largest tier holds ${biggest} of ${tiered} tiered players ` +
        `(${Math.round((100 * biggest) / tiered)}%) -- the cut has degenerated`);
  }
}

// 4c. Every multi-player tier must have a timing answer, not a shrug: the
//     survival probabilities of its members have to actually separate, or the
//     "how many last until your next pick" advice is vacuous.
for (const pos of POS) {
  const sizes = new Map();
  P.filter((p) => p.p === pos && p.tr > 0).forEach((p) => {
    (sizes.get(p.tr) ?? sizes.set(p.tr, []).get(p.tr)).push(p);
  });
  for (const [t, mates] of sizes) {
    if (mates.length < 4) continue;
    checked++;
    // Every player here has an expected pick -- a real ADP, or the board-rank
    // fallback where ESPN's series floors out. Either way the tier has to
    // spread over the draft, or "how many last until your next pick" is
    // vacuous and the tier really would be a shrug.
    const adps = mates.map((m) => m.adp);
    if (Math.max(...adps) - Math.min(...adps) < 3)
      bad(`${pos} tier ${t} (#${mates[0].i}-${mates[mates.length - 1].i}): ` +
          `${mates.length} players spread over only ${(Math.max(...adps) - Math.min(...adps)).toFixed(1)} picks`);
  }
}

// 4d. POSITION RANK is a second number describing the same order, so it has to
//     BE that order: 1..n down the board, no gaps, no ties, no disagreement
//     with the overall rank it sits beside.
for (const pos of POS) {
  const s = P.filter((p) => p.p === pos);
  for (let i = 0; i < s.length; i++) {
    checked++;
    if (s[i].pr !== i + 1) { bad(`${pos}: ${s[i].n} is board #${s[i].i} but carries ${pos}${s[i].pr}`); break; }
  }
}
{
  // and it must agree with the overall rank: fewer men at his position ahead
  // of him than men in total ahead of him.
  for (const p of P) { checked++; if (p.pr > p.i) bad(`${p.n}: ${p.p}${p.pr} but only #${p.i} overall`); }
}

// 4e. AVAILABILITY. A designation that costs a man games has to show up as
//     fewer games AND fewer points, and questionable must cost nothing -- a
//     discount applied to a fifth of the board on a coin-flip signal is the
//     one failure mode this feature has.
// The comparison is against `pjr`, his OWN projection -- `pj` is the board's
// curve at his slot, which is a different object and can legitimately sit
// above his own number once he has fallen past better men.
for (const p of P) {
  if (p.gl) {
    checked++;
    if (!(p.pjr < p.pj0 - 1e-9 && p.gp < p.gp0 - 1e-9))
      bad(`${p.n} (${p.inj}) marked discounted but keeps ${p.pjr}/${p.pj0} pts, ${p.gp}/${p.gp0} games`);
    checked++;
    if (Math.abs((p.gp0 - p.gp) - Math.min(p.gl, p.gp0 - 1)) > 0.051)
      bad(`${p.n}: deducted ${(p.gp0 - p.gp).toFixed(1)} games, claims ${p.gl}`);
  }
  checked++;
  if (p.inj === "Q" && p.gl) bad(`${p.n}: questionable must not be discounted`);
  checked++;
  if (!p.inj && p.gl) bad(`${p.n}: discounted with no designation`);
}
{
  const hit = P.filter((p) => p.gl);
  checked++;
  if (hit.length !== (META.n_discounted ?? 0))
    bad(`meta says ${META.n_discounted} discounted, payload carries ${hit.length}`);
  console.log(`  availability: ${hit.length} discounted — ` +
    hit.map((p) => `${p.n} (${p.inj}, ${p.pj0}→${p.pjr})`).join("; "));
}

// 4f. THE PROJECTION IS ON THE SAME CURVE AS THE VALUE, AND THE BAND IS NOT.
//     Projection and value are the position's own numbers rearranged onto the
//     board's order by ONE permutation, so both fall as you read down. Raw
//     proj_points does neither -- it rises 19-46 times down a position on this
//     board, which is the whole reason the column is fitted.
//
//     The band is deliberately outside that. The board is ordered by expected
//     value, so what the order is BUILT from must be shown in the order;
//     uncertainty is not, and a floor and ceiling taken off the slot carried
//     no information about the man standing in it. His band is re-anchored on
//     his slot's projection by ratio, so it still brackets that projection --
//     but its WIDTH varies player to player, which is the whole point and is
//     asserted below.
const widthRises = [];
for (const pos of POS) {
  const s = P.filter((p) => p.p === pos);
  for (let i = 1; i < s.length; i++) {
    checked++;
    if (s[i].pj > s[i - 1].pj + 1e-6) { bad(`${pos} projection rises: ${s[i - 1].n} ${s[i - 1].pj} -> ${s[i].n} ${s[i].pj}`); break; }
  }
  // one permutation ⇒ projection and value differ by the position's constant
  // replacement level, everywhere. If this drifts, the two columns have come
  // to describe different players.
  const deltas = new Set(s.filter((p) => p.pj != null && p.v != null).map((p) => (p.pj - p.v).toFixed(1)));
  checked++;
  if (deltas.size !== 1) bad(`${pos}: projection minus value takes ${deltas.size} values, not 1: ${[...deltas].slice(0, 5)}`);
  for (const p of s) {
    if (p.fl == null) continue;
    checked++;
    if (p.fl > p.pj + 0.6 || p.ce < p.pj - 0.6) bad(`${pos} ${p.n}: band ${p.fl}–${p.ce} does not bracket ${p.pj}`);
    checked++;
    if (p.fl < 0) bad(`${pos} ${p.n}: floor ${p.fl} is below zero points`);
  }
  // THE BAND CARRIES INFORMATION THE PROJECTION DOESN'T. Its PROVENANCE -- that
  // these are his own floor/projection and ceiling/projection ratios and not
  // the slot's -- is asserted exactly in warroom/payload.py, which is the only
  // place that still has the model's raw floor and ceiling to compare against;
  // the payload deliberately doesn't carry them (one range per player). What
  // is checkable here is that the band did not collapse into a function of the
  // projection: if every player at a position wore the same relative width,
  // the column would be the value curve again in different units and would be
  // telling the reader nothing.
  {
    const rel = s.slice(0, 60).filter((p) => p.fl != null && p.pj > 0)
                 .map((p) => (p.ce - p.fl) / p.pj);
    if (rel.length > 10) {
      const lo = Math.min(...rel), hi = Math.max(...rel);
      checked++;
      if (hi - lo < 0.05)
        bad(`${pos}: relative band width spans only ${lo.toFixed(2)}–${hi.toFixed(2)} over the top 60 — the band is not player-specific`);
      widthRises.push(`${pos} ${lo.toFixed(2)}–${hi.toFixed(2)}`);
    }
  }
}
// 8. THE POLICY HORIZON IS MEASURED IN SLOTS, NOT IN PICKS SPENT.
//
// The page carries K and D/ST as roster slots the model has no numbers for,
// so they are excluded from the policy's roster before anything reaches
// `recommend`. The horizon used to be `slots - picks I have made`, which
// charged it for those picks anyway: one kicker shortened it by a pick, a
// kicker and a defense drove it to zero with two skill slots still open --
// and an empty horizon is what The Call renders as "your starting lineup is
// full". Every case below is a roster the old arithmetic got wrong.
const pol = { QB: 1, RB: 2, WR: 2, TE: 1, FLEX: 1 };
const HORIZON = Object.values(pol).reduce((a, b) => a + b, 0);
const horizonCases = [
  { counts: {},                                          filled: 0 },
  { counts: { RB: 1, WR: 1 },                            filled: 2 },
  { counts: { RB: 1, WR: 1, K: 1 },                      filled: 2 },  // the kicker fills no policy slot
  { counts: { RB: 2, WR: 2, TE: 1, K: 1, DST: 1 },       filled: 5 },  // ...nor does the defense
  { counts: { RB: 3, WR: 2, TE: 1 },                     filled: 6 },  // 3rd RB takes FLEX
  { counts: { RB: 4, WR: 2, TE: 1 },                     filled: 6 },  // 4th RB is bench, fills nothing
  { counts: { QB: 3, RB: 2, WR: 2, TE: 1 },              filled: 6 },  // 2 backup QBs fill nothing
  { counts: { QB: 1, RB: 3, WR: 2, TE: 1 },              filled: 7 },  // full
];
const myPicks = myPickNumbers(12, 5, 15);
for (const c of horizonCases) {
  checked++;
  const got = slotsFilled(c.counts, pol);
  if (got !== c.filled) bad(`slotsFilled ${JSON.stringify(c.counts)} = ${got}, expected ${c.filled}`);

  // The horizon must be exactly long enough to fill what is still open.
  const rem = remainingStarterPicks(myPicks, c.counts, pol);
  checked++;
  if (rem.length !== HORIZON - c.filled) {
    bad(`horizon for ${JSON.stringify(c.counts)} is ${rem.length} picks, ` +
        `${HORIZON - c.filled} slots still open`);
  }
  // ...and it may only run out when nothing is open. An empty horizon with a
  // slot still needing a player is the state that printed "starters set".
  const open = POS.filter((p) => needsSlot(c.counts, pol, p));
  checked++;
  if (!rem.length && open.length) {
    bad(`empty horizon at ${JSON.stringify(c.counts)} while ${open} still need a starter`);
  }
}

// 9. THE AVAILABILITY KERNEL IS THE MARKET'S, NOT OURS.
//
// It models what the other eleven teams do, and they cannot see this board.
// Every player the market could not price used to take OUR board rank as his
// expected draft position, which put forty of them inside a 12x15 draft's 180
// picks while ESPN had them undrafted -- and told the policy that a man only
// we rate is about to be taken. The truth is the inverse: a player only we
// like is a player only we will bid for, so he is the one we can wait on.
{
  const priced = P.filter((p) => p.ar);
  const deepestPriced = Math.max(...priced.map((p) => p.adp));
  checked++;
  if (priced.length < 100) bad(`only ${priced.length} players carry a real ADP`);

  for (const p of P) {
    if (p.ar) continue;
    checked++;
    if (p.adp < deepestPriced - 1e-9) {
      bad(`${p.n} has no real ADP but is expected at #${p.adp.toFixed(0)}, ` +
          `in front of players the market actually priced (#${deepestPriced.toFixed(0)})`);
    }
  }

  // The market ranks more players than a 12x15 draft consumes, so anyone it
  // leaves out genuinely goes undrafted and must be placed past the draft.
  const PICKS = 12 * 15;
  for (const p of P) {
    if (p.hm) continue;
    checked++;
    if (p.adp <= PICKS) bad(`${p.n} is unranked by the market but expected at #${p.adp.toFixed(0)}`);
  }

  // Everyone the market ranks but cannot price keeps ITS ordering of him --
  // that ranking is the only information about him there is.
  const byRank = P.filter((p) => p.hm && !p.ar && p.mk != null)
                  .sort((a, b) => a.mk - b.mk);
  for (let i = 1; i < byRank.length; i++) {
    checked++;
    if (byRank[i].adp < byRank[i - 1].adp - 1e-9) {
      bad(`market rank ${byRank[i].mk} placed before rank ${byRank[i - 1].mk}`);
    }
  }
  // ...and is not collapsed onto one value, which is what discarding the rank
  // and handing them all "undrafted" would look like.
  checked++;
  if (byRank.length > 5 && new Set(byRank.map((p) => p.adp.toFixed(3))).size < byRank.length / 2) {
    bad("the market's unpriced tail was flattened to a single expected pick");
  }
}

console.log(`  relative band width across each position's top 60: ${widthRises.join(", ")}`);

// 4g. Every player carries a team, or the team filter silently hides him.
{
  const teamless = P.filter((p) => !p.t);
  checked++;
  if (teamless.length) bad(`${teamless.length} players have no team: ${teamless.slice(0, 4).map((p) => p.n)}`);
  console.log(`  teams: ${new Set(P.map((p) => p.t)).size} on the board`);
}

// 5. THE BIG ONE. For any board state, the policy's named player at a position
//    is the top AVAILABLE player of that position in board order -- so The Call
//    can never point at someone the board has ranked below a teammate.
let states = 0;
for (let gone = 0; gone <= 150; gone += 5) {
  const drafted = new Set(P.slice(0, gone).map((p) => p.n));
  const pool = P.filter((p) => !drafted.has(p.n));
  for (const counts of [{}, { RB: 1 }, { RB: 2, WR: 1 }, { QB: 1, RB: 2, WR: 2 }]) {
    const taken = Object.values(counts).reduce((a, b) => a + b, 0);
    const remaining = [gone + 1, gone + 13, gone + 25, gone + 37, gone + 49, gone + 61, gone + 73]
      .slice(0, 7 - taken);
    if (!remaining.length) continue;
    const rec = recommend(pool, { positions: POS, starters, counts, remainingPicks: remaining });
    states++;
    for (const r of rec) {
      const topOfBoard = pool.find((p) => p.p === r.position);
      checked++;
      if (r.player.n !== topOfBoard.n) {
        bad(`gone=${gone} ${JSON.stringify(counts)} ${r.position}: policy says ${r.player.n} ` +
            `(board #${r.player.i}) but the board's top ${r.position} is ${topOfBoard.n} (#${topOfBoard.i})`);
      }
    }
    // 6. Cost of waiting quotes the same "best now" the board shows on top.
    const curve = scarcityCurve(pool, POS, remaining[0], remaining[1] ?? remaining[0] + 12);
    for (const [pos, c] of Object.entries(curve)) {
      checked++;
      if (c.best.n !== pool.find((p) => p.p === pos).n) bad(`scarcity "best now" for ${pos} is not the board's top`);
    }
  }
}

// 7. Filtering by position preserves board order (it is a filter, not a sort).
for (const pos of POS) {
  const filtered = P.filter((p) => p.p === pos).map((p) => p.i);
  checked++;
  if (filtered.some((v, i) => i && v < filtered[i - 1])) bad(`${pos} filter does not preserve board order`);
}

// 8. EVERY SHIPPED LEAGUE SIZE, not just the configured one.
//
// The size selector swaps between boards Python precomputed, so a size that
// ships is a board the page will actually draw -- and an invariant that holds
// at 16 teams and fails at 8 is a bug nobody sees until the one person in an
// 8-team league opens it. Python gates all seven on its side; this is the
// same battery from the app's side of the seam, over the arrays the app
// really reads.
const VAR = META.variants || {};
const SIZES = META.league_sizes || [];
for (const size of SIZES) {
  const v = VAR[String(size)];
  checked++;
  if (!v) { bad(`league_sizes advertises ${size} but meta.variants has no board for it`); continue; }
  for (const f of ["i", "pr", "v", "vraw", "tr"]) {
    checked++;
    if (!Array.isArray(v[f]) || v[f].length !== P.length)
      bad(`${size} teams: variant.${f} is not ${P.length} long`);
  }
  // Apply it the way the app does -- by index, no name matching -- and re-run
  // the ordering invariants on the result.
  const view = P.map((p, j) => ({ n: p.n, p: p.p, i: v.i[j], pr: v.pr[j], v: v.v[j], tr: v.tr[j] }))
                .sort((a, b) => a.i - b.i);
  checked++;
  if (view.some((p, k) => p.i !== k + 1)) bad(`${size} teams: board ranks are not 1..n`);
  for (const pos of POS) {
    const s = view.filter((p) => p.p === pos);
    checked++;
    if (s.some((p, k) => k && p.v > s[k - 1].v + 1e-9)) bad(`${size} teams: ${pos} value rises down the board`);
    checked++;
    if (s.some((p, k) => p.pr !== k + 1)) bad(`${size} teams: ${pos} pos_rank is not 1..n down the board`);
    const t = s.filter((p) => p.tr > 0);
    checked++;
    if (t.some((p, k) => k && p.tr < t[k - 1].tr)) bad(`${size} teams: ${pos} tier runs backwards`);
    const ids = [...new Set(t.map((p) => p.tr))].sort((a, b) => a - b);
    checked++;
    if (ids.some((x, k) => x !== k + 1)) bad(`${size} teams: ${pos} tier ids not 1..k`);
  }
}
// A selector that offers two sizes which produce the same board is a selector
// that does nothing. Replacement level moves unevenly across positions, so a
// real revaluation always reorders somebody.
if (SIZES.length > 1) {
  const a = VAR[String(SIZES[0])], b = VAR[String(SIZES[SIZES.length - 1])];
  checked++;
  if (a && b && a.i.every((x, j) => x === b.i[j]))
    bad(`${SIZES[0]} and ${SIZES[SIZES.length - 1]} teams produce an identical board order`);
}

console.log(`\n${checked} assertions over ${states} board states, ${fail} failures`);
process.exit(fail ? 1 : 0);
