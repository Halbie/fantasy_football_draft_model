/* ===================================================================
   The War Room -- draft console over fantasy_football_draft_model's 2026 blended board.

   Every number this page shows was computed by the Python. `draftview`
   holds no model: probabilities come from a log-Phi table scipy wrote into
   the payload, and the policy is the closed form in exact_policy.py rather
   than a rollout, so the page cannot answer the same question two ways.
   web/test_parity.mjs pins it against Python-generated fixtures.
   =================================================================== */
const M = DraftView;
const DATA = BOARD_DATA;
// The normal CDF travels with the board. Nothing that asks for a survival
// probability works until this runs, and that is deliberate -- a page that
// silently fell back to some other CDF would be a model in the browser again.
M.useLogPhiTable(DATA.meta.logphi);
const POS = ["QB", "RB", "WR", "TE"];           // positions the model projects
const EXTRA = ["K", "DST"];                      // roster-only, no projections
const KEY = "warroom.2026.v1";

/* ---- one-time derived fields ---- */
const ALL = DATA.players.slice();
{
  // The model's own rank, off RAW VOR. The market-gap line is "where the
  // model has him vs where the room takes him", so it must not use the board
  // value, which already has the market folded in -- and not the fitted
  // projection either, which is the board's curve, not this man's number.
  const byVor = ALL.slice().sort((a, b) => (b.vraw ?? -1e9) - (a.vraw ?? -1e9));
  byVor.forEach((p, i) => { p.vr = i + 1; });
  ALL.forEach((p) => {
    // Gap between where the room takes him and where the model has him.
    // Positive = the room drafts him later than the model ranks him.
    p.gap = p.mk == null ? null : p.mk - p.vr;
  });
}
const BY_NAME = new Map(ALL.map((p) => [p.n, p]));

/* ------------------- league size: swap, never compute ------------------- */
// Changing league size changes the BOARD, not just the pick spacing. VOR is a
// gap to replacement level, replacement moves with teams x starters, and it
// moves by a different amount at each position -- so the order changes, the
// tiers re-cut, and the fitted curve is laid onto a different sequence.
//
// None of that is computed here. Python built every shipped size through the
// same gates and put the answers in `meta.variants`, keyed by team count, as
// arrays indexed against `players`. This walks the two together. The page
// still holds no model; it holds more of Python's results.
const VARIANTS = DATA.meta.variants || {};
const SIZES = (DATA.meta.league_sizes || []).slice();
const VFIELDS = ["i", "pr", "v", "vraw", "pj", "fl", "ce", "tr"];

// The nearest size we actually shipped. The setting is a dropdown of these, so
// this only fires for a stored config from an older payload.
function nearestSize(teams) {
  if (!SIZES.length) return null;
  return SIZES.reduce((a, b) => (Math.abs(b - teams) < Math.abs(a - teams) ? b : a));
}

let appliedSize = null;
function applyLeagueSize(teams) {
  const size = SIZES.includes(teams) ? teams : nearestSize(teams);
  if (size == null || size === appliedSize) return size;
  const v = VARIANTS[String(size)];
  if (!v) return appliedSize;
  ALL.forEach((p, j) => { VFIELDS.forEach((f) => { p[f] = v[f][j]; }); });
  // `vr` and `gap` are derived from vraw, which just moved, so they are
  // re-derived rather than left describing the previous league.
  const byVor = ALL.slice().sort((a, b) => (b.vraw ?? -1e9) - (a.vraw ?? -1e9));
  byVor.forEach((p, i) => { p.vr = i + 1; });
  ALL.forEach((p) => { p.gap = p.mk == null ? null : p.mk - p.vr; });
  ALL.sort((a, b) => a.i - b.i);
  DATA.meta.tiers = v.tiers;
  DATA.meta.tier_pool = v.tier_pool;
  DATA.meta.tier_teams = size;
  appliedSize = size;
  return size;
}

/* ============================ state ============================== */
// THE LEAGUE COMES WITH THE BOARD.
//
// These were literals -- teams 12, rounds 15 -- which made this the third
// copy of a setting Python already held twice, and the only copy the reader
// could see. That is worse than it sounds: league size sets replacement
// level, replacement level sets every VOR on the board, and the board is
// built in Python. A reader who changed `teams` to 16 here got 16-team pick
// spacing over 12-team values and no warning that half the answer had moved
// and half had not. The Python league is now carried in the payload and this
// is a fallback for a payload built before it existed.
const LEAGUE = DATA.meta.league || {};
const DEFAULT_CFG = {
  teams: LEAGUE.teams ?? 12,
  slot: 1,
  // Roster spots, not a fixed 15: rounds is how many picks you actually make.
  rounds: LEAGUE.roster_spots ?? 15,
  // K and DST are not in the projection model (see the README's limitations)
  // and are entered by hand, so they are appended to whatever Python starts.
  starters: { ...(LEAGUE.starters || { QB: 1, RB: 2, WR: 2, TE: 1, FLEX: 1 }), K: 1, DST: 1 },
};
let S = {
  cfg: structuredClone(DEFAULT_CFG),
  log: [],                 // [{n, by}] in pick order
  custom: [],              // kickers, defenses, anyone the model doesn't carry
  configured: false,
};
let UI = { q: "", pos: "ALL", team: "ALL", sort: "board", hideGone: false, limit: 60, open: null, tab: "board" };
const TEAMS = [...new Set(ALL.map((p) => p.t).filter(Boolean))].sort();
let lastToast = null;

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* private mode */ }
}
function load() {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return;
    const v = JSON.parse(raw);
    if (v && v.cfg && Array.isArray(v.log)) S = Object.assign(S, v);
  } catch (e) { /* corrupt or blocked -- start fresh */ }
}

/* ---- custom players get a real record so the roster maths still works ---- */
function customRecord(name, pos) {
  return { n: name, p: pos, t: null, v: 0, pj: null, fl: null, ce: null, tr: null,
           adp: 999, sd: 1, mk: null, vr: null, gap: null, hm: false, pr: null,
           custom: true };
}
function lookup(n) { return BY_NAME.get(n) || S.custom.find((c) => c.n === n); }

/* ========================= derived state ========================= */
function derive() {
  const drafted = new Map(S.log.map((e) => [e.n, e.by]));
  const pool = ALL.filter((p) => !drafted.has(p.n));
  const currentPick = S.log.length + 1;
  const myPicks = M.myPickNumbers(S.cfg.teams, S.cfg.slot, S.cfg.rounds);
  const myNext = myPicks.find((p) => p >= currentPick) ?? currentPick;
  const onClock = ((currentPick - 1) % S.cfg.teams);
  const round = Math.floor((currentPick - 1) / S.cfg.teams) + 1;
  const teamOnClock = round % 2 === 1 ? onClock + 1 : S.cfg.teams - onClock;

  const mine = S.log.filter((e) => e.by === "me").map((e) => lookup(e.n)).filter(Boolean);
  const counts = {};
  mine.forEach((p) => { counts[p.p] = (counts[p.p] || 0) + 1; });

  // Policy starters: only the positions the board actually projects. K and
  // D/ST are tracked on the roster but never enter the decision -- the model
  // has no numbers for them, so pretending it does would be a lie with a
  // number attached.
  const polStarters = { FLEX: S.cfg.starters.FLEX || 0 };
  POS.forEach((p) => { polStarters[p] = S.cfg.starters[p] || 0; });
  const upcoming = myPicks.filter((p) => p >= currentPick);
  // The horizon is as many picks as there are STARTING SLOTS still open --
  // not as many as I have picks left over from a count of picks spent. A
  // kicker and a defense have roster slots on this page but no projection,
  // so they are not in `polStarters`; charging the policy's horizon for them
  // shortened it by one pick each and, with both drafted, drove it to zero
  // while two skill slots were still open. The page read that as "starters
  // set" and fell back to best-available.
  const remaining = M.remainingStarterPicks(upcoming, counts, polStarters);
  const startersFull = !POS.some((p) => M.needsSlot(counts, polStarters, p));

  // Survival is only worth asking about across a WAIT. When she is on the
  // clock, "will he last until this very pick?" is trivially yes, so the
  // honest target is the pick after this one -- the same horizon the cost-
  // of-waiting card plans over.
  const isMyPick = myNext === currentPick;
  const survTarget = isMyPick ? (myPicks.find((p) => p > currentPick) ?? currentPick) : myNext;
  // The same two picks on the FIELD's axis. A survival probability is a
  // statement about what the other eleven teams do, and they do nothing at a
  // pick of mine -- so both ends of the window get my own picks taken off them
  // before they reach the kernel (M.fieldPickIndex). At a turn the two collapse
  // onto each other and the column reads 100%, which is the correct answer:
  // nobody picks between your two.
  const survT = M.fieldPickIndex(survTarget, myPicks);
  const now = M.fieldPickIndex(currentPick, myPicks);

  return { drafted, pool, currentPick, myPicks, myNext, teamOnClock, round, survTarget,
           survT, now, mine, counts, polStarters, remaining, startersFull, isMyPick };
}

/* ========================== formatting =========================== */
const sgn = (x, d = 0) => (x >= 0 ? "+" : "-") + Math.abs(x).toFixed(d);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function ordinal(n) { const s = ["th","st","nd","rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); }

// Hue is passed as a custom property, never as a hard-coded background, so
// every hued element in the app inherits from the same four frozen tokens.
function posColor(p) { return `var(--pos-${p})`; }
function hue(p) { return `--hue:${posColor(p)}`; }
function chip(p) { return `<span class="chip" style="${hue(p)}">${p}</span>`; }

// Position rank belongs to the same fact as the position, so it is rendered
// as one token: the hue says WHICH position, the numeral says which one of
// them. Both are read off the board's single order.
function posTag(p) {
  return `<span class="ptag">${chip(p.p)}${p.pr ? `<span class="prk">${p.pr}</span>` : ""}</span>`;
}
function posRankLabel(p) { return p.pr ? `${p.p}${p.pr}` : p.p; }

/* ======================== board sorting ========================== */
function sortedPool(pool) {
  const a = pool.slice();
  switch (UI.sort) {
    case "proj":  return a.sort((x, y) => (y.pj ?? -1e9) - (x.pj ?? -1e9));
    case "adp":   return a.sort((x, y) => x.adp - y.adp);
    case "steal": return a.sort((x, y) => (y.gap ?? -1e9) - (x.gap ?? -1e9));
    default:      return a.sort((x, y) => x.i - y.i);
  }
}

/* ============================ render ============================= */
let raf = 0;
function render() { if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw(); }); }

function draw() {
  // Before anything is derived: the board itself depends on league size, so the
  // right variant has to be in place before `derive` reads a single value off
  // it. Cheap and idempotent -- it returns immediately unless the size moved.
  applyLeagueSize(S.cfg.teams);
  const D = derive();
  drawTicker(D);
  drawBoard(D);
  drawCall(D);
  drawWait(D);
  drawRoster(D);
  save();
}

/* ---------------------------- ticker ----------------------------- */
function drawTicker(D) {
  $("#tkPick").textContent = D.currentPick;
  $("#tkRound").textContent = D.round;
  const clock = $("#tkClock");
  clock.classList.toggle("is-mine", D.isMyPick);
  // The band's red edge is the page's only ambient state, and it means one
  // thing: the pick is hers.
  $("#band").classList.toggle("is-live", D.isMyPick);
  $("#tkClockText").textContent = D.isMyPick ? "You're up" : `Team ${D.teamOnClock}`;

  $("#tkNext").textContent = "#" + D.myNext;
  const away = D.myNext - D.currentPick;
  $("#tkWait").textContent = away === 0 ? "now" : away === 1 ? "1 pick away" : `${away} picks away`;

  // Snake rail: 26 upcoming picks, hers raised. Shows the shape of the wait.
  const rail = $("#rail");
  const start = Math.max(1, D.currentPick - 2);
  let h = "";
  for (let p = start; p < start + 26; p++) {
    const mine = D.myPicks.includes(p);
    const cls = p < D.currentPick ? "past" : p === D.currentPick ? "now" : mine ? "mine" : "";
    const ht = p === D.currentPick ? 20 : mine ? 15 : 8;
    h += `<i class="${cls}" style="--h:${ht}px"></i>`;
  }
  rail.innerHTML = h;

  // Roster pips: one per starting slot, filled as she takes them.
  const order = [];
  ["QB", "RB", "WR", "TE"].forEach((p) => { for (let k = 0; k < (S.cfg.starters[p] || 0); k++) order.push(p); });
  for (let k = 0; k < (S.cfg.starters.FLEX || 0); k++) order.push("FLEX");
  EXTRA.forEach((p) => { for (let k = 0; k < (S.cfg.starters[p] || 0); k++) order.push(p); });
  const filled = assignSlots(D.mine);
  $("#pips").innerHTML = order.map((slot, ix) => {
    const key = slot + ":" + order.slice(0, ix).filter((s) => s === slot).length;
    const who = filled.get(key);
    const label = slot === "FLEX" ? "FLX" : slot === "DST" ? "DEF" : slot;
    return who
      ? `<span class="pip filled" style="${hue(who.p)}" title="${esc(who.n)}">${label}</span>`
      : `<span class="pip" title="${label} slot open">${label}</span>`;
  }).join("");
}

// draft_mdp.slot_usage precedence: a player fills his dedicated slot if one
// is open, otherwise FLEX, otherwise bench.
function assignSlots(mine) {
  const map = new Map();
  const used = {};
  const bench = [];
  const cap = (p) => S.cfg.starters[p] || 0;
  const sorted = mine.slice().sort((a, b) => b.v - a.v);
  for (const pl of sorted) {
    const n = used[pl.p] || 0;
    if (n < cap(pl.p)) { map.set(pl.p + ":" + n, pl); used[pl.p] = n + 1; continue; }
    if (M.FLEX_ELIGIBLE.includes(pl.p)) {
      const f = used.FLEX || 0;
      if (f < cap("FLEX")) { map.set("FLEX:" + f, pl); used.FLEX = f + 1; continue; }
    }
    bench.push(pl);
  }
  map.set("__bench", bench);
  return map;
}

/* ----------------------------- board ----------------------------- */
function drawBoard(D) {
  // position filter chips, with live counts of who is left
  const counts = { ALL: D.pool.length };
  POS.forEach((p) => { counts[p] = D.pool.filter((x) => x.p === p).length; });
  $("#posFilter").innerHTML = ["ALL", ...POS].map((p) =>
    `<button data-pos="${p}" aria-pressed="${UI.pos === p}">${p === "ALL" ? "All" : p}<span class="cnt">${counts[p]}</span></button>`
  ).join("");

  // Team filter. Like the position filter it FILTERS and never re-sorts, and
  // its counts are of who is still on the board, so a team empties out as the
  // draft runs. Composes with position and search rather than replacing them.
  const teamCounts = {};
  TEAMS.forEach((t) => { teamCounts[t] = 0; });
  D.pool.forEach((p) => { if (p.t && (UI.pos === "ALL" || p.p === UI.pos)) teamCounts[p.t]++; });
  const teamSel = $("#team");
  if (teamSel.dataset.pos !== UI.pos || teamSel.dataset.n !== String(D.pool.length)) {
    teamSel.dataset.pos = UI.pos;
    teamSel.dataset.n = String(D.pool.length);
    teamSel.innerHTML = `<option value="ALL">All teams</option>` +
      TEAMS.map((t) => `<option value="${t}">${t} · ${teamCounts[t]} left</option>`).join("");
    teamSel.value = UI.team;
  }

  const q = UI.q.trim().toLowerCase();
  let list = UI.hideGone ? D.pool : ALL;
  if (UI.pos !== "ALL") list = list.filter((p) => p.p === UI.pos);
  if (UI.team !== "ALL") list = list.filter((p) => p.t === UI.team);
  if (q) list = list.filter((p) => p.n.toLowerCase().includes(q) || (p.t || "").toLowerCase() === q);
  list = sortedPool(list);

  // Tier headers need only the board's own order: `v` is fitted non-increasing
  // down it, per position, so a position filter is a FILTER and never a
  // re-sort. Sorting the same players two ways depending on the view was the
  // inconsistency this replaced.
  //
  // They are suppressed under a team filter, though: a tier header counts the
  // whole tier and reports how many of THEM last to your next pick, and eight
  // of those men playing elsewhere is not a fact about the four rows on screen.
  const showTiers = UI.pos !== "ALL" && UI.team === "ALL" && UI.sort === "board" && !q;

  const shown = list.slice(0, UI.limit);
  $("#boardEmpty").hidden = shown.length > 0;
  if (!shown.length) {
    const narrowed = [UI.pos !== "ALL" ? UI.pos : null, UI.team !== "ALL" ? UI.team : null]
      .filter(Boolean).join(" · ");
    $("#boardEmpty").textContent = narrowed
      ? `Nobody left matching ${narrowed}${q ? ` and “${UI.q.trim()}”` : ""}.`
      : "Nobody matches that. Try a shorter search.";
  }
  $("#btnMore").hidden = list.length <= UI.limit;
  $("#btnMore").textContent = `Show ${Math.min(60, list.length - UI.limit)} more of ${list.length}`;

  let html = `<div class="bhead eyebrow"><span>#</span><span>Pos</span><span>Player</span>
    <span class="col-proj">Proj</span><span class="col-surv">There at #${D.survTarget}</span><span>Value</span></div>`;
  let lastTier = null;
  shown.forEach((p, ix) => {
    if (showTiers && p.tr !== lastTier) {
      const left = D.pool.filter((x) => x.p === p.p && x.tr === p.tr).length;
      const prev = ix > 0 ? shown[ix - 1] : null;
      const drop = prev ? prev.v - p.v : 0;
      const cliff = drop >= 10;
      const o = tierOutlook(D.pool, p, D.survTarget, D.currentPick, D.myPicks);
      // Same phrasing rule as the detail panel -- see survivorShort. A header
      // reading "~2 still here" over a two-man tier both of whom are near
      // certain to last is the stilted version of "both still here", and the
      // two lines disagreeing about the same number is worse than either.
      const surviving = o ? survivorShort(o.expected, o.n) : null;
      const label = p.tr === 0 ? "Past the draftable pool" : `${p.p} tier ${p.tr}`;
      html += `<div class="tier-hd ${cliff ? "cliff" : ""}">${label}` +
        (left ? ` · ${left} left` : "") +
        (surviving !== null ? ` · ${surviving} at #${D.survTarget}` : "") +
        (cliff ? ` · ${drop.toFixed(0)} pt drop from the tier above` : "") + `</div>`;
      lastTier = p.tr;
    }
    html += rowHTML(p, D);
    if (UI.open === p.n) html += detailHTML(p, D);
  });
  $("#board").innerHTML = html;

  const f = DATA.meta;
  $("#foot").innerHTML =
    `Board: fantasy_football_draft_model ${f.season}, ${f.n_total} players, blended ${Math.round(f.blend_w * 100)}% ` +
    `into ${esc(f.market)} for the ${f.n_market} players the market ranks. ` +
    `Overall rank, position rank, projected points, value and tiers are all read off this one ` +
    `order — the projection column is the position's own curve laid onto it, so it falls as you ` +
    `read down exactly as the value does, and filtering by position or team never reshuffles ` +
    `anything; tiers stop at the top ${f.tier_pool}. <b>Floor and ceiling are the exception, ` +
    `deliberately</b>: the board is ordered by what a player is expected to be worth, not by how ` +
    `sure it is, so each man keeps his own risk and upside, rescaled to the projection beside it. ` +
    `Two players of equal value can carry very different ranges — that is the point of showing one. ` +
    `Projections are PPR. ` +
    (f.n_discounted
      ? `<b>${f.n_discounted} players carrying an out or reserve designation were marked down for ` +
        `the season they'll actually play before they were ranked</b>; questionable moves nothing. `
      : "") +
    `<b>Kickers and defenses aren't modelled</b> — add them by hand in the last rounds. ` +
    (f.n_blurbs
      ? `Opening a player shows a <b>hand-written note</b> under the model's read — ` +
        `${f.n_blurbs_in_scope} of the top ${f.blurb_scope} have one. Those are the only ` +
        `words on this page the model did not produce, and they are edited in ` +
        `<code>data_cache/blurbs.md</code>, not computed.`
      : "");
}

function rowHTML(p, D) {
  const by = D.drafted.get(p.n);
  const surv = by ? null : M.survivalProb(p.adp, p.sd, D.survT, D.now);
  const cls = ["row", by ? "gone" : "", by === "me" ? "mine" : ""].join(" ");
  const meta = [];
  if (p.t) meta.push(esc(p.t));
  if (p.tr != null && p.tr > 0) meta.push(`tier ${p.tr}`);
  if (p.ct && p.pt) meta.push(`<span class="flag move">new team</span>`);
  if (p.inj === "O" || p.inj === "IR" || p.inj === "D") meta.push(`<span class="flag inj">${injWord(p.inj)}</span>`);
  else if (p.inj === "Q") meta.push(`<span class="flag q">quest.</span>`);
  if (by) meta.push(by === "me" ? "<b>on your team</b>" : "gone");

  return `<button class="${cls}" data-name="${esc(p.n)}" aria-expanded="${UI.open === p.n}">
    <span class="rk num">${p.i}</span>
    ${posTag(p)}
    <span>
      <span class="pname">${esc(p.n)}</span>
      <span class="pmeta">${meta.join(" · ")}</span>
    </span>
    <span class="cellnum dim col-proj">${p.pj != null ? p.pj.toFixed(0) : "—"}</span>
    <span class="cellnum col-surv">${surv == null ? "—" : Math.round(surv * 100) + "%"}${
      surv == null ? "" : `<span class="meter ${surv < 0.25 ? "hot" : ""}"><i style="--w:${Math.max(2, Math.round(surv * 100))}%"></i></span>`}</span>
    <span class="cellnum">${p.v != null ? sgn(p.v) : "—"}</span>
  </button>`;
}

const INJ_WORD = { IR: "IR", O: "out", D: "doubtful", Q: "quest." };
const INJ_LONG = { IR: "on injured reserve", O: "out", D: "doubtful", Q: "questionable" };
function injWord(k) { return INJ_WORD[k] || k; }

function detailHTML(p, D) {
  const by = D.drafted.get(p.n);
  const surv = M.survivalProb(p.adp, p.sd, D.survT, D.now);
  const pct = Math.round(surv * 100);
  const stats = [];
  if (p.pr) stats.push([`${p.p} rank`, `${p.p}${p.pr}<span class="sub"> · #${p.i} overall</span>`]);
  // Projection, band and value all come off the board's curve, so every number
  // on this panel is the same slot's. The model's private number for this man
  // is deliberately NOT shown beside them: two projections for one player is a
  // contradiction the reader has no way to adjudicate, and the one place the
  // model and the market actually disagree is already said once, in picks,
  // by the market-gap line below.
  if (p.pj != null) stats.push(["Projected", `${p.pj.toFixed(0)}<span class="sub"> pts</span>`]);
  if (p.fl != null) stats.push(["Floor → ceiling", `${p.fl}–${p.ce}`]);
  if (p.v != null) stats.push(["Board value", sgn(p.v)]);
  if (p.ar) stats.push(["Usually goes", "#" + Math.round(p.adp)]);
  if (!by) stats.push(["Still there at #" + D.survTarget, pct + "%"]);

  // Where the model has him against where the room actually takes him, said
  // as the thing it is -- a gap in picks -- rather than as a verdict.
  let verdict = "";
  if (p.gap != null && Math.abs(p.gap) >= 12) {
    const n = Math.abs(Math.round(p.gap));
    verdict = p.gap > 0
      ? `<span class="gapmark late">${n} picks late</span> — the model has him ${ordinal(p.vr)} overall
         and the room waits until about ${ordinal(Math.round(p.mk))}.`
      : `<span class="gapmark early">${n} picks early</span> — the room takes him around
         ${ordinal(Math.round(p.mk))} and the model only has him ${ordinal(p.vr)}.`;
  } else if (p.gap != null) {
    verdict = `The board and the room agree on him, roughly ${ordinal(p.vr)} overall.`;
  } else if (p.hm === false) {
    verdict = `ESPN doesn't rank him at all, so he sits past the end of its list — which is
               the market saying he goes undrafted, not that nobody can tell.`;
  }
  // How long he lasts is read off the MARKET even here, and saying otherwise
  // was this panel repeating a bug. ESPN's ADP stops resolving around #170
  // while its ranking runs to #246, so a player in that band still has a real
  // market read; it just has to come from the rank rather than the number.
  // Sourcing it from our board instead told the reader a man only we like is
  // about to be taken -- the exact inverse of the truth, and worst for the
  // players this board most disagrees with the room about.
  if (p.hm && !p.ar) {
    verdict += ` ESPN's ADP stops resolving before it reaches him, but it still ranks him
                ${p.mk == null ? "past its usable range" : ordinal(p.mk)} — so when he goes is
                read off that ranking, not off this board.`;
  }

  const outlook = by ? null : tierOutlook(D.pool, p, D.survTarget, D.currentPick, D.myPicks);
  const plateau = tierAdvice(outlook, p.p);

  // His own timing. When the tier line already answered "should I take one of
  // these now", repeating it for him is noise -- unless he is the exception,
  // which is worth saying out loud.
  let waitLine = "";
  if (!by && D.survTarget > D.currentPick) {
    if (outlook && outlook.expected >= 1.8) {
      waitLine = pct < 40 ? ` He himself probably won't be one of the survivors, so if you want
                             <b>him</b> specifically rather than the tier, it's now.` : "";
    } else if (!outlook) {
      waitLine = pct >= 80 ? ` He'll almost certainly last to your pick at #${D.survTarget} — no rush.`
        : pct >= 40 ? ` It's roughly a coin flip whether he lasts to #${D.survTarget}.`
        : pct >= 12 ? ` He probably won't last to #${D.survTarget}.`
        : ` He will not be here at #${D.survTarget}.`;
    }
  }
  // Availability. A designation carried into draft day is a claim about THIS
  // season, so the board marks him down for the time he'll miss BEFORE it
  // ranks him. Said in words, not in a games count and not against a second
  // projection: the discount is already inside the numbers above, and quoting
  // the healthy version beside them would put two forecasts on one man again.
  const inj = p.gl
    ? ` Listed <b>${INJ_LONG[p.inj] || p.inj}</b> on draft day, so the board ranks him on the season
        he is actually going to play rather than the one he'd have had healthy. That markdown is
        already inside the projection and value above, and it is what drops him this far down.`
    : p.inj === "Q"
      ? ` Listed <b>questionable</b>, which moves nothing here: it's a weekly label that usually
          resolves to "plays", and his season-long availability is already in the projection.`
      : "";
  const moved = p.ct && p.pt ? ` Changed teams from <b>${esc(p.pt)}</b>, which the projection corrects for.` : "";

  const acts = by
    ? `<button class="btn wide" data-act="undraft" data-name="${esc(p.n)}">Put him back on the board</button>`
    : `<button class="btn primary wide" data-act="me" data-name="${esc(p.n)}">Draft to my team</button>
       <button class="btn wide" data-act="opp" data-name="${esc(p.n)}">Someone else took him</button>`;

  // The scouting note. It is set apart from the readout above it deliberately:
  // everything in that paragraph is the model talking about its own numbers,
  // and this is a person talking about the player. Running the two together
  // would let a hand-written claim borrow the model's authority, which is
  // exactly the confusion the rest of this file spends its comments avoiding.
  // Labelled, escaped, and **bold** is the only markup that survives.
  const note = p.bl
    ? `<div class="blurb"><span class="eyebrow">Note</span>
       <p class="prose">${mark(p.bl)}</p></div>`
    : "";

  return `<div class="detail">
    <dl class="stats">${stats.map(([k, v]) => `<div class="stat"><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
    <p class="prose readout">${verdict}${plateau}${waitLine}${inj}${moved}</p>
    ${note}
    <div class="acts">${acts}</div>
  </div>`;
}

/* The blurbs are hand-written Markdown, so they are escaped FIRST and then a
   single inline form is put back. Order matters and is the whole point: after
   `esc`, the text holds no `<` at all, so the tags this adds are the only tags
   in it -- a blurb cannot inject markup into the page however it is written.
   Bold is the only form supported because it is the only one the surrounding
   prose uses; anything else would be a second typographic vocabulary on one
   panel. See fantasy_football_draft_model/blurbs.py for the file this comes from. */
function mark(s) {
  return esc(s).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
}

/* ---------------------------- the call --------------------------- */
function drawCall(D) {
  const el = $("#call");
  const hint = $("#callHint");

  // Two different reasons the policy has nothing to plan, and they must not
  // be told as the same one. Starters full is the ordinary end of the
  // horizon. Out of picks is the end of the DRAFT, and saying "your starting
  // lineup is full" there would be a claim about the roster that is false
  // exactly when it matters most -- the rounds where a slot is still open.
  if (D.startersFull || !D.remaining.length) {
    const open = POS.filter((p) => M.needsSlot(D.counts, D.polStarters, p));
    const best = (open.length ? D.pool.filter((p) => open.includes(p.p)) : D.pool)
      .slice().sort((a, b) => b.v - a.v)[0];
    hint.textContent = open.length ? "no picks left in the horizon" : "starters set";
    const why = open.length
      ? `You have no picks left before the draft ends, but ${listPos(open)} ${open.length > 1 ? "are" : "is"}
         still open in your starting lineup — so this is the best player who can fill one.`
      : `Your starting lineup is full, so there's no scarcity left to plan around —
         from here it's simply best player available, and bench depth at running back and receiver
         is worth more than a backup quarterback.`;
    el.innerHTML = best ? `
      <div class="call-eyebrow">Best player left</div>
      <div class="call-name">${esc(best.n)}</div>
      <div class="call-sub">${posRankLabel(best)} · ${esc(best.t || "")} · ${sgn(best.v)} board value</div>
      <div class="acts spaced">
        <button class="btn on-band primary wide" data-act="me" data-name="${esc(best.n)}">Draft ${esc(best.n.split(" ").slice(-1)[0])}</button>
      </div>
      <p class="call-why">${why}</p>` : `<p class="call-why">The board is empty.</p>`;
    markCall(best ? best.n : null);
    return;
  }

  const rec = M.recommend(D.pool, {
    positions: POS, starters: D.polStarters, counts: D.counts, remainingPicks: D.remaining,
    myPicks: D.myPicks,
  });
  if (!rec.length) { el.innerHTML = `<p class="call-why">No legal move left for the policy.</p>`; return; }

  const top = rec[0];
  const nextPick = D.remaining[1];
  hint.textContent = D.remaining.length > 1 ? `for #${D.remaining[0]}, then #${nextPick}` : "last starting slot";

  // Cost of waiting drives the explanation -- it is the only reason the
  // policy ever deviates from best-available.
  let why = "";
  if (nextPick) {
    const curve = M.scarcityCurve(D.pool, POS, D.remaining[0], nextPick, D.myPicks);
    const decays = Object.entries(curve).map(([p, c]) => [p, c.now - c.later]).sort((a, b) => b[1] - a[1]);
    const [wp, wd] = decays[0];
    const cheap = decays.filter(([, d]) => d < 2).map(([p]) => p);
    why = `<b>${esc(top.player.n)}</b> is worth ${sgn(top.player.v)} over a replacement ${longPos(top.position)}. ` +
      (wd >= 2
        ? `Waiting until #${nextPick} costs ${longPos(wp)} about <b>${wd.toFixed(0)} points</b> — more than any other spot.`
        : `Nothing on the board decays much before #${nextPick}, so this is about value, not urgency.`) +
      (cheap.length ? ` ${listPos(cheap)} ${cheap.length > 1 ? "lose" : "loses"} nothing by waiting.` : "");
  } else {
    why = `<b>${esc(top.player.n)}</b> is the best fit for your last open starting slot at ${sgn(top.player.v)} board value.`;
  }
  // If he has company at his value, the choice among them is a timing call and
  // the reader deserves it in the same breath as the name.
  why += tierAdvice(tierOutlook(D.pool, top.player, nextPick ?? D.survTarget,
                               D.remaining[0], D.myPicks), top.position);

  // Two actions inside a point of each other is a tie, and saying so is more
  // useful than a false ranking.
  const alts = rec.slice(1).map((r) => {
    // The threshold is now purely about what is worth acting on. It used to
    // be max(2 x the rollout's standard error, 1 point) -- a noise term and a
    // floor under it, because deep in the board the sampled futures collapsed
    // onto one path, the SE went to zero, and a pure noise test started
    // ranking 0.05-point gaps as real. The closed-form policy has no sampling
    // error to guard against, so the floor is the whole rule.
    const tie = Math.abs(r.regret) < 1;
    return `<div class="alt">${posTag(r.player)}
      <span class="alt-name">${esc(r.player.n)}</span>
      <span class="regret ${tie ? "tie" : ""}">${tie ? "level" : r.regret.toFixed(0)}</span></div>`;
  }).join("");

  el.innerHTML = `
    <div class="call-eyebrow">Take him</div>
    <div class="call-name">${esc(top.player.n)}</div>
    <div class="call-sub">${posRankLabel(top.player)} · ${esc(top.player.t || "")}${top.player.tr ? ` · tier ${top.player.tr}` : ""}</div>
    <div class="acts spaced">
      <button class="btn on-band primary wide" data-act="me" data-name="${esc(top.player.n)}">Draft him</button>
      <button class="btn on-band" data-act="opp" data-name="${esc(top.player.n)}">Gone</button>
    </div>
    <p class="call-why">${why}</p>
    <div class="alts">
      <div class="alt alt-head">
        <span></span><span class="eyebrow">If you'd rather</span><span class="eyebrow r">Costs</span>
      </div>
      ${alts}
    </div>`;
  markCall(top.player.n);
}

// One animation, on one element, and only when the answer actually changes.
// Everything else on this page appears without ceremony -- a fade-up on every
// node is how you end up unable to see which number moved.
let lastCalled = null;
function markCall(name) {
  if (name && name !== lastCalled && lastCalled !== null) {
    const el = $(".call-name");
    if (el) { el.classList.remove("flip"); void el.offsetWidth; el.classList.add("flip"); }
  }
  lastCalled = name;
}

// A tier is a run of players close enough in value that the choice among them
// isn't about value. That does NOT make it a wash -- it makes the decision a
// timing one, and the sum of their survival probabilities is the answer:
// how many of these will still be sitting there when you pick again. Large and
// you should spend this pick elsewhere; small and the tier is about to close.
function tierOutlook(pool, player, target, now, myPicks) {
  if (!player || player.tr <= 0) return null;
  const mates = pool.filter((x) => x.p === player.p && x.tr === player.tr);
  if (mates.length < 2 || target <= now) return null;
  const t = M.fieldPickIndex(target, myPicks);
  const n = M.fieldPickIndex(now, myPicks);
  const expected = mates.reduce((a, x) => a + M.survivalProb(x.adp, x.sd, t, n), 0);
  return { n: mates.length, expected, target };
}

// HOW MANY OF A GROUP OF n SURVIVE, SAID THE WAY A PERSON SAYS IT.
//
// `Math.round(expected)` on its own produced two kinds of bad sentence. It
// turned 1.96 out of 2 into "about 2 of them", which is stilted AND weaker
// than the truth -- at 1.96 the answer is "both", and hedging it invites the
// reader to discount a number that deserves to be acted on. And it turned 1.4
// into "about 1", which is a coin flip wearing the clothes of a fact.
//
// So the phrase tracks how sure the number actually is, not just its nearest
// integer. Every branch completes the sentence "... still be there at #N",
// which is what keeps the tense and the hedging consistent across them.
// A pair gets its own branch. "both" and "neither" are the words English uses
// for two, and the proportional bands that read correctly for a tier of six
// are far too generous at n = 2: 1.4 of 2 is 70% each, which is not "probably
// both" by any reading a drafter would accept.
function survivorPhrase(e, n) {
  if (e >= n - 0.25) return n === 2 ? "both of them should" : `all ${n} should`;
  if (n === 2) {
    if (e >= 1.6) return "probably both should";
    if (e >= 1.2) return "at least one, likely both, should";
    if (e >= 0.8) return "one of the two should";
    if (e >= 0.35) return "maybe one of the two will";
    if (e >= 0.15) return "probably neither will";
    return "neither of them will";
  }
  if (e >= n - 0.75) return "most of them should";
  // Ahead of the rounding branch on purpose: Math.round(1.5) is 2, and "about
  // 2 of them" off an expectation of 1.5 claims a precision the number does
  // not have.
  if (e >= 1.25 && e < 1.75) return "at least one, likely two, should";
  const k = Math.round(e);
  if (k >= 2) return `about ${k} of them should`;
  if (e >= 0.8) return "about one of them should";
  if (e >= 0.35) return "maybe one of them will";
  if (e >= 0.15) return "probably none of them will";
  return "none of them will";
}

// The same reading, compressed for a tier header or a chip. It has to agree
// with survivorPhrase band for band -- a header saying "none left" over a
// panel saying "maybe one of them will still be there" is the same number
// contradicting itself two inches apart.
function survivorShort(e, n) {
  if (e >= n - 0.25) return n === 2 ? "both still here" : `all ${n} still here`;
  if (n === 2) {
    if (e >= 1.6) return "likely both still here";
    if (e >= 1.2) return "1 or 2 still here";
    if (e >= 0.8) return "1 still here";
    if (e >= 0.35) return "maybe 1 still here";
    return e >= 0.15 ? "likely neither left" : "neither left";
  }
  if (e >= n - 0.75) return "most still here";
  if (e >= 1.25 && e < 1.75) return "1 or 2 still here";
  const k = Math.round(e);
  if (k >= 2) return `~${k} still here`;
  if (e >= 0.8) return "1 still here";
  if (e >= 0.35) return "maybe 1 still here";
  return e >= 0.15 ? "likely none left" : "none left";
}

// Plain-language reading of that number, always ending in an instruction.
//
// THE PLAYER IS IN HIS OWN TIER. `tierOutlook` builds `mates` by filtering the
// pool on his position and his tier, so he is one of them and o.n of 2 means
// him plus one other man. The old lead-in -- "2 receivers sit level with him"
// -- names a group of two that EXCLUDES him, and then the rest of the same
// sentence counted him back in ("about 2 of them should still be there"). One
// sentence, two different groups, off by one, and the reader has no way to
// tell which. He is one of the N, and the survival count is over the N.
function tierAdvice(o, pos, { short = false } = {}) {
  if (!o) return "";
  const group = `${o.n} ${longPos(pos)}s`;
  const survive = `${survivorPhrase(o.expected, o.n)} still be there at #${o.target}`;
  if (short) return `1 of ${group} at this value · ${survivorShort(o.expected, o.n)} at #${o.target}`;

  const lead = ` He is one of ${group} at this value, and ${survive}`;
  if (o.expected >= 1.8) {
    return `${lead} — this pick is better spent somewhere the board is thinner.`;
  }
  if (o.expected >= 0.8) {
    return `${lead} — take one here or plan on getting the last of them.`;
  }
  return `${lead} — if you want this group at all, it has to be now.`;
}

const LONG = { QB: "quarterback", RB: "running back", WR: "receiver", TE: "tight end" };
function longPos(p) { return LONG[p] || p; }
function listPos(ps) {
  const w = ps.map((p) => longPos(p).replace(/^./, (c) => c.toUpperCase()));
  return w.length === 1 ? w[0] : w.slice(0, -1).join(", ") + " and " + w.slice(-1);
}

/* ------------------------ cost of waiting ------------------------ */
function drawWait(D) {
  const el = $("#wait");
  // The same two picks The Call plans between -- her next pick and the one
  // after it. Pointing this card at a different pair than the recommendation
  // is how you get "costs 115" beside a bar reading 31.
  const from = D.remaining[0] ?? D.myNext;
  const target = D.remaining[1] ?? D.myPicks.find((p) => p > from);
  if (!target) { el.innerHTML = `<p class="prose">This is your last pick of the starting lineup — nothing left to wait for.</p>`; $("#waitHint").textContent = ""; return; }
  $("#waitHint").textContent = `#${from} → #${target}`;

  const curve = M.scarcityCurve(D.pool, POS, from, target, D.myPicks);
  const rows = Object.entries(curve)
    .map(([p, c]) => ({ p, decay: Math.max(0, c.now - c.later), now: c.now, best: c.best }))
    .sort((a, b) => b.decay - a.decay);
  const max = Math.max(1, ...rows.map((r) => r.decay));

  // A TURN: two of my picks back to back, so no other team picks in between
  // and nothing can be taken from me. Every bar is zero, correctly -- but four
  // empty bars under "tallest bar is the one that punishes waiting" reads as a
  // glitch rather than as the fact it is, and the fact is one of the most
  // useful on the page. Say it.
  const fieldPicks = M.fieldPickIndex(target, D.myPicks) - M.fieldPickIndex(from, D.myPicks);
  const note = fieldPicks < 1
    ? `Your picks at #${from} and #${target} are back to back — no other team picks in
       between, so nobody can be taken from you. Take the best two players on the board.`
    : `Points each position bleeds between your pick at #${D.myNext} and your next one
       at #${target}, over the ${fieldPicks} pick${fieldPicks === 1 ? "" : "s"} the rest of
       the league makes in between. Tallest bar is the one that punishes waiting.`;

  el.innerHTML =
    `<p class="prose wait-note">${note}</p>` +
    rows.map((r) => `
      <div class="waitrow">
        ${chip(r.p)}
        <span class="waitbar"><i style="--w:${Math.max(2, (r.decay / max) * 100)}%;${hue(r.p)}"></i></span>
        <span class="waitval">${r.decay.toFixed(0)}</span>
      </div>
      <div class="waitbest">best now: ${esc(r.best.n)} (${sgn(r.now)})</div>`).join("");
}

/* ----------------------------- roster ---------------------------- */
function slotRight(p) {
  const bits = [];
  if (p.pr) bits.push(posRankLabel(p));
  if (p.v) bits.push(sgn(p.v));
  return bits.join(" · ");
}
function drawRoster(D) {
  const filled = assignSlots(D.mine);
  const order = [];
  POS.forEach((p) => { for (let k = 0; k < (S.cfg.starters[p] || 0); k++) order.push(p); });
  for (let k = 0; k < (S.cfg.starters.FLEX || 0); k++) order.push("FLEX");
  EXTRA.forEach((p) => { for (let k = 0; k < (S.cfg.starters[p] || 0); k++) order.push(p); });

  let html = "", seen = {};
  for (const slot of order) {
    const ix = seen[slot] = (seen[slot] || 0);
    seen[slot] = ix + 1;
    const who = filled.get(slot + ":" + ix);
    const label = slot === "FLEX" ? "FLEX" : slot === "DST" ? "D/ST" : slot;
    // The rank lives OUTSIDE .slot-name: that element is read as the player's
    // name, here and in the smoke test, and a name is not a place to hang
    // another fact.
    html += who
      ? `<div class="slot"><span class="slot-tag hued" style="${hue(who.p)}">${label}</span>
         <span class="slot-name">${esc(who.n)}</span>
         <span class="slot-v">${slotRight(who)}</span></div>`
      : `<div class="slot empty"><span class="slot-tag">${label}</span>
         <span class="slot-name">open</span><span class="slot-v"></span></div>`;
  }
  const bench = filled.get("__bench") || [];
  bench.forEach((b) => {
    html += `<div class="slot"><span class="slot-tag">BN</span>
      <span class="slot-name">${esc(b.n)}</span>
      <span class="slot-v">${slotRight(b)}</span></div>`;
  });
  if (!D.mine.length) {
    html += `<p class="prose roster-hint">Tap any player on the board, then
      <b>Draft to my team</b> — or just take whoever The Call names.</p>`;
  }
  $("#slots").innerHTML = html;
  $("#rosterHint").textContent = `${D.mine.length} of ${S.cfg.rounds} picks used`;
  $("#portVor").textContent = sgn(D.mine.reduce((a, b) => a + (b.v || 0), 0));
}

/* ============================ actions ============================ */
function pick(name, by) {
  const p = lookup(name);
  if (!p) return;
  if (S.log.some((e) => e.n === name)) return;
  S.log.push({ n: name, by });
  UI.open = null;
  toast(`${by === "me" ? "You drafted" : "Off the board:"} ${name}`);
  render();
}
function undraft(name) {
  S.log = S.log.filter((e) => e.n !== name);
  render();
}
function undo() {
  const last = S.log.pop();
  if (last) toast(`Undid ${last.n}`, false);
  render();
}
function toast(text, undoable = true) {
  $("#toastText").textContent = text;
  $("#toastUndo").hidden = !undoable;
  const t = $("#toast");
  t.hidden = false;
  clearTimeout(lastToast);
  lastToast = setTimeout(() => { t.hidden = true; }, 3600);
}

/* ============================= wiring ============================ */
function $(s, r = document) { return r.querySelector(s); }
function $$(s, r = document) { return Array.from(r.querySelectorAll(s)); }

document.addEventListener("click", (e) => {
  const act = e.target.closest("[data-act]");
  if (act) {
    e.stopPropagation();
    const n = act.dataset.name;
    if (act.dataset.act === "me") pick(n, "me");
    else if (act.dataset.act === "opp") pick(n, "opp");
    else undraft(n);
    return;
  }
  const row = e.target.closest(".row");
  if (row) { UI.open = UI.open === row.dataset.name ? null : row.dataset.name; render(); return; }
  const pf = e.target.closest("[data-pos]");
  if (pf) { UI.pos = pf.dataset.pos; UI.limit = 60; render(); return; }
  const tab = e.target.closest("[data-tab]");
  if (tab) {
    UI.tab = tab.dataset.tab;
    document.body.className = "tab-" + UI.tab;
    $$("#tabs button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.tab === UI.tab));
    window.scrollTo({ top: 0 });
  }
});

$("#q").addEventListener("input", (e) => { UI.q = e.target.value; UI.limit = 60; render(); });
$("#sort").addEventListener("change", (e) => { UI.sort = e.target.value; UI.limit = 60; render(); });
$("#team").addEventListener("change", (e) => { UI.team = e.target.value; UI.limit = 60; UI.open = null; render(); });
$("#btnMore").addEventListener("click", () => { UI.limit += 60; render(); });
$("#btnHideGone").addEventListener("click", (e) => {
  UI.hideGone = !UI.hideGone;
  e.target.setAttribute("aria-pressed", UI.hideGone);
  e.target.textContent = UI.hideGone ? "Show drafted" : "Hide drafted";
  render();
});
$("#btnUndo").addEventListener("click", undo);
$("#toastUndo").addEventListener("click", () => { undo(); $("#toast").hidden = true; });
/* ---------------------------- confirm ---------------------------- */
// `window.confirm` is not available to a sandboxed page: the call is blocked
// and returns false, so the old "Start over" ran its guard, was told no, and
// quietly did nothing every time. Destructive steps go through a real dialog
// on the page, which also lets it say what it is about to throw away.
let confirmAction = null;
function askConfirm({ title, body, ok, action }) {
  $("#confirmTitle").textContent = title;
  $("#confirmBody").innerHTML = body;
  $("#confirmOk").textContent = ok;
  confirmAction = action;
  $("#confirmScrim").hidden = false;
  $("#confirmCancel").focus();
}
function closeConfirm() { $("#confirmScrim").hidden = true; confirmAction = null; }
$("#confirmCancel").addEventListener("click", closeConfirm);
$("#confirmScrim").addEventListener("click", (e) => { if (e.target === $("#confirmScrim")) closeConfirm(); });
$("#confirmOk").addEventListener("click", () => {
  const run = confirmAction;
  closeConfirm();
  if (run) run();
});

$("#btnReset").addEventListener("click", () => {
  const n = S.log.length;
  const mine = S.log.filter((e) => e.by === "me").length;
  askConfirm({
    title: "Start over",
    body: n
      ? `This clears all <b>${n}</b> pick${n === 1 ? "" : "s"} on the board, including the
         <b>${mine}</b> on your team, and puts you back at pick 1. Your league settings are kept.`
      : "Nothing has been drafted yet, so there is nothing to clear.",
    ok: n ? "Clear the draft" : "Back to the board",
    action: () => {
      S.log = [];
      S.custom = [];
      UI.open = null;
      UI.q = ""; $("#q").value = "";
      UI.limit = 60;
      lastCalled = null;
      $("#toast").hidden = true;
      render();
      toast("Draft cleared — back to pick 1", false);
    },
  });
});

/* keyboard: / to search, Enter = gone, Shift+Enter = mine */
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== $("#q")) { e.preventDefault(); $("#q").focus(); $("#q").select(); return; }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
  if (e.key === "Enter" && document.activeElement === $("#q")) {
    const first = $("#board .row:not(.gone)");
    if (first) { pick(first.dataset.name, e.shiftKey ? "me" : "opp"); $("#q").value = ""; UI.q = ""; render(); }
  }
  if (e.key === "Escape") { $$(".scrim").forEach((s) => { s.hidden = true; }); confirmAction = null; }
});

/* ------------------------- setup dialog -------------------------- */
const SLOT_FIELDS = [["QB", "QB"], ["RB", "RB"], ["WR", "WR"], ["TE", "TE"], ["FLEX", "FLEX"], ["K", "K"], ["DST", "D/ST"]];
function openSetup(first) {
  // The size field lists what Python built. A free number box could ask for a
  // league whose board does not exist, and the honest answer to that is not to
  // silently value it at some other size.
  const teamSel = $("#fTeams");
  if (SIZES.length && teamSel.tagName === "SELECT") {
    teamSel.innerHTML = SIZES.map((t) => `<option value="${t}">${t} teams</option>`).join("");
  }
  teamSel.value = S.cfg.teams;
  $("#fSlot").value = S.cfg.slot;
  $("#fRounds").value = S.cfg.rounds;
  $("#setupIntro").textContent = first
    ? "Two minutes now and the board does the rest. Everything here can be changed mid-draft."
    : "Change anything — your picks are kept.";
  $("#setupCancel").hidden = !!first;
  $("#starterGrid").innerHTML = SLOT_FIELDS.map(([k, label]) => `
    <div class="field">
      <label for="fs_${k}">${label}</label>
      <input id="fs_${k}" type="number" min="0" max="4" step="1" value="${S.cfg.starters[k] ?? 0}">
    </div>`).join("");
  updateSlotNote();
  $("#setupScrim").hidden = false;
  $("#fTeams").focus();
}
function updateSlotNote() {
  const t = +$("#fTeams").value || DEFAULT_CFG.teams, s = +$("#fSlot").value || 1;
  const picks = M.myPickNumbers(t, Math.min(s, t), 3);
  $("#slotNote").textContent = `You'd pick ${picks.map((p) => "#" + p).join(", ")}…`;
}
$("#fTeams").addEventListener("input", updateSlotNote);
$("#fTeams").addEventListener("change", updateSlotNote);
$("#fSlot").addEventListener("input", updateSlotNote);
$("#btnSetup").addEventListener("click", () => openSetup(false));
$("#setupCancel").addEventListener("click", () => { $("#setupScrim").hidden = true; });
$("#setupSave").addEventListener("click", () => {
  // Only sizes Python actually built. The field is a dropdown of them, so this
  // is a guard rather than a UI behaviour -- but it is the guard that keeps the
  // pick spacing and the valuation describing the same league.
  const asked = +$("#fTeams").value || DEFAULT_CFG.teams;
  const teams = SIZES.length ? (SIZES.includes(asked) ? asked : nearestSize(asked)) : asked;
  S.cfg.teams = teams;
  S.cfg.slot = Math.max(1, Math.min(teams, +$("#fSlot").value || 1));
  S.cfg.rounds = Math.max(1, Math.min(30, +$("#fRounds").value || DEFAULT_CFG.rounds));
  SLOT_FIELDS.forEach(([k]) => { S.cfg.starters[k] = Math.max(0, Math.min(4, +$(`#fs_${k}`).value || 0)); });
  S.configured = true;
  $("#setupScrim").hidden = true;
  render();
});

/* --------------------------- help / custom ------------------------ */
$("#btnHelp").addEventListener("click", () => { $("#helpScrim").hidden = false; });
$("#helpClose").addEventListener("click", () => { $("#helpScrim").hidden = true; });
$("#btnCustom").addEventListener("click", () => { $("#cName").value = ""; $("#customScrim").hidden = false; $("#cName").focus(); });
$("#customCancel").addEventListener("click", () => { $("#customScrim").hidden = true; });
$("#customSave").addEventListener("click", () => {
  const name = $("#cName").value.trim();
  if (!name) return;
  if (!lookup(name)) S.custom.push(customRecord(name, $("#cPos").value));
  $("#customScrim").hidden = true;
  pick(name, "me");
});
["#helpScrim", "#customScrim"].forEach((id) => $(id).addEventListener("click", (e) => { if (e.target === $(id)) $(id).hidden = true; }));

/* ============================== boot ============================= */
load();
// A config saved before this payload existed can name a size we do not ship.
// Snap it, once, so the stored value and the board on screen agree -- a config
// claiming 13 teams over a 12-team board is the mismatch this whole mechanism
// exists to remove.
{
  const snapped = applyLeagueSize(S.cfg.teams);
  if (snapped != null && snapped !== S.cfg.teams) S.cfg.teams = snapped;
}
render();
if (!S.configured) openSetup(true);
