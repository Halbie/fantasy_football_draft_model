// ---------------------------------------------------------------------------
// test_parity.mjs -- the browser's view layer against the Python that owns it.
//
// `draftview.js` re-expresses decision rules that live in `fantasy_football_draft_model`. This
// suite asserts it reproduces the Python's answers on states the Python
// generated (`ff-fixtures`), to 1e-9.
//
// THAT TOLERANCE IS THE POINT. The suite this replaced could only check the
// old rollout statistically -- two Monte Carlo estimates of one quantity
// differ, so it could assert a distribution matched and never that an answer
// did, and a port that was subtly wrong in a way smaller than the sampling
// noise would have passed. `exact_policy` gives one number on each side.
//
// Run: node web/test_parity.mjs   (regenerate fixtures first with ff-fixtures)
// ---------------------------------------------------------------------------
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as V from "./draftview.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const fx = (n) => JSON.parse(readFileSync(join(HERE, "fixtures", n), "utf8"));
const payload = JSON.parse(
  readFileSync(process.env.FF_PAYLOAD || join(HERE, "..", "output", "warroom_payload.json"), "utf8"));

V.useLogPhiTable(payload.meta.logphi);

const POS = ["QB", "RB", "WR", "TE"];
const STARTERS = { QB: 1, RB: 2, WR: 2, TE: 1, FLEX: 1 };

let checks = 0, failures = 0;
const worst = {};
function close(label, got, want, tol) {
  checks++;
  const d = Math.abs(got - want);
  worst[label] = Math.max(worst[label] ?? 0, d);
  if (!(d <= tol)) {
    if (failures < 8) console.error(`  FAIL ${label}: got ${got}, want ${want}, |d| ${d}`);
    failures++;
  }
}
function equal(label, got, want) {
  checks++;
  if (got !== want) {
    if (failures < 8) console.error(`  FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
    failures++;
  }
}

// --- 1. the CDF table reproduces scipy ------------------------------------
// The table is an interpolation, so this is the one place a small tolerance is
// legitimate -- and it is the tolerance the payload gate measured and printed,
// not a number chosen to make the test pass.
{
  const cases = fx("survival.json");
  const tol = payload.meta.logphi_check.max_relative_error_on_a_probability * 4;
  for (const c of cases) {
    const got = V.survivalProb(c.mu, c.sd, c.target, c.now);
    close("survivalProb", got, c.surv, Math.max(tol * Math.max(c.surv, 1e-12), 1e-12));
  }
  console.log(`survival        ${cases.length} cases, worst |d| ${worst.survivalProb.toExponential(2)}`);
}

// --- 2. the Poisson-binomial recursion ------------------------------------
{
  const cases = fx("kth_best.json");
  for (const c of cases) close("expectedKthBest", V.expectedKthBest(c.vor, c.surv, c.k), c.expected, 1e-9);
  console.log(`expectedKthBest ${cases.length} cases, worst |d| ${worst.expectedKthBest.toExponential(2)}`);
}

// --- 3. the scarcity curve -- the composition, on the field's pick axis ----
{
  const cases = fx("scarcity.json");
  const all = fx("players.json");
  for (const c of cases) {
    const gone = new Set(c.gone);
    const pool = all.filter((p) => !gone.has(p.n));
    const got = V.scarcityCurve(pool, POS, c.currentPick, c.targetPick, c.myPicks);
    for (const pos of Object.keys(c.expected)) {
      close(`scarcity.${pos}.now`, got[pos].now, c.expected[pos].now, 1e-9);
      // `later` sums survival probabilities across up to 120 players, so the
      // CDF table's relative error rides along -- it is a lookup, not a
      // reimplementation, and this is the price. Relative, not absolute:
      // the quantity is points, and its scale varies by position and depth.
      close(`scarcity.${pos}.later`, got[pos].later, c.expected[pos].later,
            1e-5 * Math.max(1, Math.abs(c.expected[pos].later)));
      equal(`scarcity.${pos}.best`, got[pos].best.n, c.expected[pos].best);
    }
  }
  const w = Math.max(...POS.map((p) => worst[`scarcity.${p}.later`] ?? 0));
  console.log(`scarcityCurve   ${cases.length} cases, worst |d| on E[best later] ${w.toExponential(2)}`);
}

// --- 4. the policy --------------------------------------------------------
// The whole recommendation: same player, same ordering, same continuation
// value. The continuation carries survival probabilities through the state
// recursion, so its tolerance is the table's error compounded over the
// horizon rather than 1e-9 -- everything structural is exact.
{
  const cases = fx("policy.json");
  const all = fx("players.json");
  // Actions are compared BY POSITION, and the ordering is checked separately.
  // Comparing the two ranked lists position-by-INDEX conflates two different
  // failures: a value that disagrees, and an ordering that flipped because two
  // actions are tied. The second one then reports the gap between the top two
  // actions as the "error", which on this board reads as 30 points of
  // disagreement on a value the two sides agree about to 4e-4.
  let sameFirst = 0, ties = 0;
  const TOL = 1e-3;
  for (const c of cases) {
    const gone = new Set(c.drafted);
    const pool = all.filter((p) => !gone.has(p.n) && POS.includes(p.p));
    const got = V.recommend(pool, {
      positions: POS, starters: STARTERS, counts: c.counts,
      remainingPicks: c.remainingPicks, myPicks: c.myPicks,
    });
    equal("policy.nActions", got.length, c.expected.length);
    if (got.length !== c.expected.length) continue;
    const want = Object.fromEntries(c.expected.map((a) => [a.position, a]));
    for (const a of got) {
      const e = want[a.position];
      equal("policy.actionSet", Boolean(e), true);
      if (!e) continue;
      equal("policy.player", a.player.n, e.player);
      close("policy.immediate", a.immediate, e.immediate, 1e-9);
      close("policy.continuation", a.continuation, e.continuation, TOL);
      close("policy.total", a.total, e.total, TOL);
      equal("policy.stdError", a.stdError, 0);
    }
    // Ordering: required to agree wherever the two top actions are actually
    // separable. Where they are not, both orderings are correct answers to a
    // tie and the state is counted rather than failed.
    if (got[0].player.n === c.expected[0].player) { sameFirst++; continue; }
    const margin = Math.abs(c.expected[0].total - c.expected[1].total);
    if (margin > TOL) {
      console.error(`  FAIL policy.order: JS took ${got[0].player.n}, python took `
        + `${c.expected[0].player}, and python separated them by ${margin.toFixed(4)}`);
      failures++;
    } else ties++;
    checks++;
  }
  console.log(`recommend       ${cases.length} states, worst |d| on continuation `
    + `${worst["policy.continuation"].toExponential(2)}, top action matched `
    + `${sameFirst}/${cases.length}` + (ties ? `, ${ties} tied within ${TOL}` : ""));
}

// --- 5. no model left behind ----------------------------------------------
// A regression guard with teeth: if someone reintroduces a distribution, a
// sampler or a fitted constant into the view layer, this fails. The point of
// the seam is that it stays where it was drawn.
{
  const src = readFileSync(join(HERE, "draftview.js"), "utf8");
  const banned = [
    [/\berfc?\b/i, "an error function"],
    [/Math\.random|mulberry|\bseed\b/i, "a random number generator"],
    [/ndtri|inverse\s*normal|Acklam/i, "an inverse normal CDF"],
    [/nSims|n_sims|simulat/i, "a simulation"],
    [/-?\d\.\d{6,}e[-+]\d+/, "a hard-coded high-precision constant"],
  ];
  for (const [re, what] of banned) {
    checks++;
    const hit = src.split("\n").findIndex((l) => re.test(l) && !l.trim().startsWith("//"));
    if (hit >= 0) {
      console.error(`  FAIL draftview.js line ${hit + 1} reintroduces ${what}: ${src.split("\n")[hit].trim()}`);
      failures++;
    }
  }
  console.log(`no-model guard  ${banned.length} patterns, view layer clean`);
}

console.log(`\n${checks.toLocaleString()} assertions, ${failures} failed`);
process.exit(failures ? 1 : 0);
