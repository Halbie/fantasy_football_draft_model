// ---------------------------------------------------------------------------
// draftview.js -- the war room's VIEW layer.
//
// This file holds no model. It carries no distribution, no fitted parameter,
// no random number generator and no estimation algorithm; every probability it
// uses is read out of a table `fantasy_football_draft_model` computed with scipy and shipped
// in the payload, and every decision rule it evaluates is the closed form
// proved in `fantasy_football_draft_model/exact_policy.py`. What is left here is arithmetic
// on those numbers plus integer roster bookkeeping.
//
// The predecessor (`draftmath.js`) was a transcription of `draft_mdp.py` --
// Chebyshev coefficients for erfc, Acklam's inverse normal CDF, a seeded RNG,
// and a 400-path Monte Carlo rollout, all running in the browser. It was
// checked against the Python, but a transcription of a model IS a model: it
// could drift, it had to be re-verified after every change to the Python, and
// its recommendation was a sampled estimate, so the page could answer the same
// question two different ways on two different days.
//
// `test_parity.mjs` pins this file against fixtures the Python generates. It
// asserts EXACT agreement (1e-9), which is only possible because the policy is
// now a closed form rather than a simulation -- the old suite could only check
// the rollout statistically.
//
// See docs/how-it-works.md (step 14) for where the seam is drawn and why.
// ---------------------------------------------------------------------------

// --- the normal CDF, as a table --------------------------------------------
// LOGPHI is log Phi(z) evaluated by scipy.special.log_ndtr on a uniform grid,
// shipped in the payload as {z0, dz, v: [...]}. Nothing here computes it; this
// is a lookup with linear interpolation between grid points, whose error on
// the real board is 1.2e-5 in the log -- 2.5e-5 relative on a probability, and
// measured rather than assumed (`ff-payload` prints it and gates on it).
//
// In log form, not probability form, because the ratio below divides two
// numbers that can both be astronomically small while their quotient is
// perfectly well conditioned. Interpolating Phi itself would lose the tail
// entirely, and the tail is where the interesting picks are.
let LOGPHI = null;

export function useLogPhiTable(table) {
  if (!table || !table.v || !table.v.length) throw new Error("no logPhi table in payload");
  LOGPHI = { z0: table.z0, dz: table.dz, v: table.v, zMax: table.z0 + table.dz * (table.v.length - 1) };
  return LOGPHI;
}

export function logPhi(z) {
  if (!LOGPHI) throw new Error("useLogPhiTable() must run before any survival query");
  if (z >= LOGPHI.zMax) return 0;               // Phi(z) = 1 to machine precision
  const x = (z - LOGPHI.z0) / LOGPHI.dz;
  const i = Math.floor(x);
  const f = x - i;
  return LOGPHI.v[i] * (1 - f) + LOGPHI.v[i + 1] * f;
}

// draft_mdp.survival_prob. `givenAvailableAt` is not optional in practice --
// see the Python docstring: the unconditional form answers a question nobody
// asked and stampedes the policy into taking any player who has slid.
//
// Below the table's floor the survival probability is returned as 0 rather
// than clamped to the edge value. That is not a fudge: the payload gate
// verifies that every (player, pick) pair falling off the bottom of the grid
// has a true conditional survival of exactly 0 in double precision, so the
// branch is the right answer and not merely a safe one. Clamping z instead
// would report those players as CERTAIN to last, which is the opposite of the
// truth and the aggressive direction of the error.
export function survivalProb(mu, sd, targetPick, givenAvailableAt) {
  if (!(sd > 0)) return mu >= targetPick ? 1 : 0;
  const zT = (mu - targetPick) / sd;
  if (zT < LOGPHI.z0) return 0;
  if (givenAvailableAt == null) return Math.min(1, Math.max(0, Math.exp(logPhi(zT))));
  const zN = (mu - givenAvailableAt) / sd;
  const out = Math.exp(Math.min(logPhi(zT) - logPhi(zN < LOGPHI.z0 ? LOGPHI.z0 : zN), 0));
  return Math.min(1, Math.max(0, out));
}

// draft_mdp.expected_kth_best. Poisson-binomial forward recursion, truncated
// at k terms. No terminal case: falling through to replacement level is worth
// exactly 0, which is what VOR measures against.
export function expectedKthBest(vorDesc, survDesc, k) {
  const n = vorDesc.length;
  if (n === 0 || k < 1) return 0;
  const f = new Array(k).fill(0);
  f[0] = 1;
  let total = 0;
  for (let i = 0; i < n; i++) {
    const p = survDesc[i];
    total += vorDesc[i] * p * f[k - 1];
    for (let m = k - 1; m > 0; m--) f[m] = f[m] * (1 - p) + f[m - 1] * p;
    f[0] = f[0] * (1 - p);
  }
  return total;
}

// draft_mdp.field_pick_index -- `pick`, re-expressed on an axis with MY picks
// taken off it: how deep into the FIELD's picks the draft is at that point.
//
// survivalProb is a hazard over overall pick numbers, so "survives from a to
// b" means "not taken at any of a .. b-1" -- and some of those picks are mine.
// The field cannot take a player at a pick I am making, and the policy has
// already spent that pick by taking someone, so charging the hazard for it too
// is a double count.
//
// Away from the turn it is one pick in twelve. AT THE TURN IT IS EVERYTHING:
// slot 1 picks at 24 and then at 25, so the window holds one pick, it is mine,
// and the field makes none. Every position's cost of waiting there is exactly
// zero. Uncorrected, this board priced that wait at 60 points for running
// backs and 39 for receivers and gave an ADP-2.5 player a 14% chance of
// surviving a pick nobody but me could make -- and The Call read it out as
// urgency, at the most consequential moment a snake draft has.
//
// BOTH ENDS OF A WINDOW MUST BE MAPPED. Shifting only the target drifts the
// two ends apart by the picks already made; the python side's randomized-board
// dominance test caught exactly that. One reindexing of the axis composes.
export function fieldPickIndex(pick, myPicks) {
  if (!myPicks || !myPicks.length) return pick;
  let before = 0;
  for (const p of myPicks) if (p < pick) before++;
  return pick - before;
}

// draft_mdp.DraftMDP.scarcity_curve -- best VOR available now vs. the expected
// best available at `targetPick`, per position. The gap is the cost of waiting,
// and it is a cost only the FIELD can charge -- hence myPicks.
export function scarcityCurve(available, positions, currentPick, targetPick,
                              myPicks = null, maxCandidates = 120) {
  const now = fieldPickIndex(currentPick, myPicks);
  const target = fieldPickIndex(targetPick, myPicks);
  const out = {};
  for (const pos of positions) {
    const ids = available.filter((p) => p.p === pos)
      .sort((a, b) => b.v - a.v)
      .slice(0, maxCandidates);
    if (!ids.length) continue;
    const vor = ids.map((p) => p.v);
    const surv = ids.map((p) => survivalProb(p.adp, p.sd, target, now));
    out[pos] = { now: vor[0], later: expectedKthBest(vor, surv, 1), best: ids[0] };
  }
  return out;
}

// draft_mdp.my_pick_numbers -- overall pick numbers belonging to `slot`.
export function myPickNumbers(teams, slot, rounds) {
  const out = [];
  for (let r = 1; r <= rounds; r++) {
    const s = r % 2 === 1 ? slot : teams - slot + 1;
    out.push((r - 1) * teams + s);
  }
  return out;
}

// draft_mdp.slot_usage / needs_slot. A player fills his dedicated slot if one
// is open, otherwise a FLEX slot.
export const FLEX_ELIGIBLE = ["RB", "WR", "TE"];

export function flexUsed(counts, starters, flexEligible = FLEX_ELIGIBLE) {
  let used = 0;
  for (const [pos, n] of Object.entries(counts)) {
    const cap = starters[pos] || 0;
    if (flexEligible.includes(pos)) used += Math.max(0, n - cap);
  }
  return used;
}

export function needsSlot(counts, starters, pos, flexEligible = FLEX_ELIGIBLE) {
  if ((counts[pos] || 0) < (starters[pos] || 0)) return true;
  if (flexEligible.includes(pos)) return flexUsed(counts, starters, flexEligible) < (starters.FLEX || 0);
  return false;
}

// draft_mdp.slots_filled -- how many STARTING SLOTS these take-counts occupy.
// NOT the same number as "how many picks I have spent", and the whole horizon
// depends on the difference. Two ways they diverge in a real draft: a pick
// that fills no slot in `starters` at all (a kicker or a defense -- they have
// roster slots on the page but no projection, so they are excluded from the
// policy's roster before anything reaches recommend), and a pick past a
// position's capacity once FLEX is spent.
export function slotsFilled(counts, starters, flexEligible = FLEX_ELIGIBLE) {
  let dedicated = 0;
  for (const [pos, n] of Object.entries(counts)) {
    dedicated += Math.min(n, starters[pos] || 0);
  }
  return dedicated + Math.min(flexUsed(counts, starters, flexEligible), starters.FLEX || 0);
}

// draft_mdp.remaining_starter_picks -- the next few of my picks the policy
// plans over: exactly as many as there are starting slots still unfilled.
//
// Counting picks spent instead of slots filled hands the policy a horizon
// SHORTER than the number of slots it still has to fill, and that is not a
// conservative error -- it plans over fewer future picks than exist,
// undervalues every continuation, and biases the call toward taking a need
// immediately. Drafting a kicker and a defense drove it to zero with two
// starting slots still open, which the page then reported as "your starting
// lineup is full".
export function remainingStarterPicks(upcoming, counts, starters, flexEligible = FLEX_ELIGIBLE) {
  const horizon = Object.values(starters).reduce((a, b) => a + b, 0);
  const left = horizon - slotsFilled(counts, starters, flexEligible);
  return upcoming.slice(0, Math.max(left, 0));
}

// draft_mdp.DraftMDP._board -- undrafted pool as VOR-descending arrays, capped
// per position (computational only; the cap exceeds any draft's pick count).
export function boardArrays(available, positions, maxCandidates = 120) {
  const posIndex = {};
  positions.forEach((p, i) => { posIndex[p] = i; });
  let ids = [];
  for (const pos of positions) {
    ids = ids.concat(
      available.filter((p) => p.p === pos).sort((a, b) => b.v - a.v).slice(0, maxCandidates)
    );
  }
  ids.sort((a, b) => b.v - a.v); // stable in modern JS engines
  return {
    ids,
    vor: Float64Array.from(ids, (p) => p.v),
    pidx: Int32Array.from(ids, (p) => posIndex[p.p]),
    mu: Float64Array.from(ids, (p) => p.adp),
    sd: Float64Array.from(ids, (p) => p.sd),
  };
}

// --- the continuation value, in closed form --------------------------------
// exact_policy.StateGraph. Every roster state reachable within the horizon,
// with its legal positions and its successors. Built once per recommendation
// and shared across the actions, because rebuilding `needsSlot` inside the
// board walk is what made the first version of this eight times slower than
// the simulation it replaces.
export function stateGraph(counts0, positions, starters, nPicks, flexEligible = FLEX_ELIGIBLE) {
  const nPos = positions.length;
  const key = (c) => c.join(",");
  const start = positions.map((p) => counts0[p] || 0);
  const base = start.reduce((a, b) => a + b, 0);
  const index = new Map([[key(start), 0]]);
  const states = [start];
  const legalOf = (c) => {
    const counts = {};
    positions.forEach((p, i) => { counts[p] = c[i]; });
    return positions.map((p) => needsSlot(counts, starters, p, flexEligible));
  };
  for (let si = 0; si < states.length; si++) {
    const s = states[si];
    if (s.reduce((a, b) => a + b, 0) - base >= nPicks) continue;
    const legal = legalOf(s);
    for (let p = 0; p < nPos; p++) {
      if (!legal[p]) continue;
      const t = s.slice(); t[p] += 1;
      if (!index.has(key(t))) { index.set(key(t), states.length); states.push(t); }
    }
  }
  const n = states.length;
  const spent = Int32Array.from(states, (s) => s.reduce((a, b) => a + b, 0) - base);
  const legal = [], succ = [];
  for (let si = 0; si < n; si++) {
    const open = spent[si] < nPicks ? legalOf(states[si]) : new Array(nPos).fill(false);
    legal.push(open);
    succ.push(open.map((ok, p) => {
      if (!ok) return -1;
      const t = states[si].slice(); t[p] += 1;
      return index.get(key(t));
    }));
  }
  return { states, spent, legal, succ, nPos };
}

// exact_policy.continuation_value -- E[sum of VOR taken at my remaining picks]
// under the greedy base policy. See that module's docstring for the proof that
// one VOR-ordered pass over the board is exact: availability is nested in the
// pick index, and a position that has closed never reopens, so the best legal
// available player at pick m+1 is always the first one this walk has not yet
// disposed of.
//
// `surv[j][i]` is P(player i survives to my (j+1)-th remaining pick).
const MASS_TOLERANCE = 1e-12;

export function continuationValue(vor, pidx, surv, counts0, graph) {
  const nPicks = surv.length;
  const n = vor.length;
  if (!nPicks || !n) return 0;
  const w = new Float64Array(graph.states.length);
  const flow = new Float64Array(graph.states.length);
  w[0] = 1;
  let total = 0;
  for (let i = 0; i < n; i++) {
    const p = pidx[i];
    let liveMass = 0;
    for (let s = 0; s < w.length; s++) if (graph.spent[s] < nPicks) liveMass += w[s];
    if (liveMass <= MASS_TOLERANCE) break;
    // Every state's move for THIS player is computed against the distribution
    // as it stands before he is considered, then applied. Updating w in place
    // inside the scan would let the mass this player moves into a deeper state
    // meet him again when the scan reaches that state -- one player taken
    // twice on the same path, silently, and only in the states above him in
    // the state ordering. It showed up as a 34-point disagreement with the
    // Python on one board in ten, which is exactly the kind of thing the
    // parity fixture exists to catch.
    let moved = false;
    for (let s = 0; s < w.length; s++) {
      if (w[s] <= 0 || !graph.legal[s][p]) { flow[s] = 0; continue; }
      const q = surv[graph.spent[s]][i];
      flow[s] = q > 0 ? w[s] * q : 0;
      if (flow[s] > 0) moved = true;
    }
    if (!moved) continue;
    for (let s = 0; s < w.length; s++) {
      if (flow[s] <= 0) continue;
      total += vor[i] * flow[s];
      w[s] -= flow[s];
      w[graph.succ[s][p]] += flow[s];
    }
  }
  return total;
}

// exact_policy.recommend_exact -- ranked legal actions at the pick being made
// now. The current pick's reward is the REALIZED best available (the board is
// visible); only the continuation is computed. `stdError` is 0 because nothing
// is estimated -- callers that used to size a tie against the rollout's noise
// should compare against an absolute tolerance instead.
export function recommend(available, opts) {
  const { positions, starters, counts, remainingPicks, myPicks = null,
          maxCandidates = 120 } = opts;
  if (!remainingPicks.length) return [];
  const eligible = positions.filter((p) => needsSlot(counts, starters, p));
  if (!eligible.length) return [];

  const { ids, vor, pidx, mu, sd } = boardArrays(available, positions, maxCandidates);
  if (!ids.length) return [];
  const posIndex = {}; positions.forEach((p, i) => { posIndex[p] = i; });

  const bestAt = {};
  for (const p of eligible) {
    const i = ids.findIndex((r) => r.p === p);
    if (i >= 0) bestAt[p] = i;
  }
  if (!Object.keys(bestAt).length) return [];

  // Both ends of every window live on the field's pick axis (see
  // fieldPickIndex). At a turn this collapses two consecutive picks onto the
  // same threshold, which is the truth: nobody picks between them, so the
  // board I face at the second is the board I faced at the first minus
  // whoever I just took.
  const current = fieldPickIndex(remainingPicks[0], myPicks);
  const future = remainingPicks.slice(1).map((t) => fieldPickIndex(t, myPicks));

  let rows;
  if (!future.length) {
    // Last pick of the horizon: exactly greedy, and it always was.
    rows = Object.entries(bestAt).map(([p, i]) => ({
      position: p, player: ids[i], immediate: vor[i],
      continuation: 0, total: vor[i], regret: 0, stdError: 0,
    }));
  } else {
    const surv = future.map((t) => {
      const row = new Float64Array(ids.length);
      for (let i = 0; i < ids.length; i++) row[i] = survivalProb(mu[i], sd[i], t, current);
      return row;
    });
    rows = Object.entries(bestAt).map(([p, i]) => {
      const c0 = {}; positions.forEach((q) => { c0[q] = counts[q] || 0; });
      c0[p] = (c0[p] || 0) + 1;
      const graph = stateGraph(c0, positions, starters, future.length);
      // The board this action's continuation runs over excludes the player it
      // commits to -- he is already on the roster, not still available.
      const keepV = [], keepP = [], keepIdx = [];
      for (let j = 0; j < ids.length; j++) if (j !== i) { keepV.push(vor[j]); keepP.push(pidx[j]); keepIdx.push(j); }
      const keepSurv = surv.map((row) => Float64Array.from(keepIdx, (j) => row[j]));
      const cont = continuationValue(keepV, keepP, keepSurv, c0, graph);
      return { position: p, player: ids[i], immediate: vor[i],
               continuation: cont, total: vor[i] + cont, regret: 0, stdError: 0 };
    });
  }
  rows.sort((a, b) => b.total - a.total);
  const best = rows[0].total;
  rows.forEach((r) => { r.regret = r.total - best; });
  return rows;
}
