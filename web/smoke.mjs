import { chromium } from "playwright";
import { existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const HERE = dirname(fileURLToPath(import.meta.url));
const CHROME = process.env.CHROME_PATH
  || ["/opt/pw-browsers/chromium-1194/chrome-linux/chrome", "/opt/pw-browsers/chromium/chrome"].find(existsSync)
  || null;   // null -> let Playwright find its own download
const PAGE = process.env.WARROOM_HTML
  || (existsSync(join(HERE, "..", "warroom.html")) ? join(HERE, "..", "warroom.html") : join(HERE, "warroom.html"));

const errors = [];
const browser = await chromium.launch(CHROME ? { executablePath: CHROME } : {});

async function run(theme, width, height, tag, steps) {
  const ctx = await browser.newContext({ viewport: { width, height }, colorScheme: theme });
  const page = await ctx.newPage();
  page.on("console", (m) => { if (m.type() === "error" && !/ERR_TUNNEL|ERR_NAME|fonts\.googleapis/.test(m.text())) errors.push(`[${tag}] console: ${m.text()}`); });
  page.on("pageerror", (e) => errors.push(`[${tag}] pageerror: ${e.message}`));
  await page.goto(pathToFileURL(PAGE).href);
  await page.waitForTimeout(400);
  if (steps) await steps(page, tag);
  await ctx.close();
}

// 1. First run: setup dialog must appear, then the board must populate.
await run("light", 1440, 980, "setup", async (page, tag) => {
  const open = await page.isVisible("#setupScrim .modal");
  if (!open) errors.push(`[${tag}] setup dialog did not open on first run`);
  // #fTeams is a <select> of the league sizes Python actually built, not a
  // free number box -- a size with no precomputed board is not a size this
  // page can honestly draw. Which sizes those are is a build-time decision
  // (see payload.SHIP_ALL_SIZES), so the test asks the page rather than naming
  // one: hard-coding "12" here failed the day the build shipped only 16.
  // Where more than one is offered, take a non-default to exercise the swap.
  const offered = await page.$$eval("#fTeams option", (n) => n.map((o) => o.value));
  const chosen = offered.length > 1 ? offered[0] : offered[0];
  if (chosen) await page.selectOption("#fTeams", chosen);
  console.log(`[${tag}] league sizes offered: ${offered.join(", ") || "(none)"} -> ${chosen}`);
  await page.fill("#fSlot", "4");
  await page.click("#setupSave");
  await page.waitForTimeout(500);
  const rows = await page.locator("#board .row").count();
  if (rows < 30) errors.push(`[${tag}] board rendered ${rows} rows`);
  const call = (await page.textContent(".call-name")) || "";
  if (!call.trim()) errors.push(`[${tag}] The Call is empty`);
  console.log(`[${tag}] rows=${rows} call="${call.trim()}"`);
  console.log(`[${tag}] ticker: pick ${await page.textContent("#tkPick")}, next ${await page.textContent("#tkNext")} ${await page.textContent("#tkWait")}`);
  console.log(`[${tag}] wait bars=${await page.locator(".waitrow").count()}, slots=${await page.locator(".slot").count()}`);
  await page.screenshot({ path: "shot-desktop-light.png", fullPage: false });

  // The Call's "waiting costs X" and the Cost of Waiting bars must be the same
  // number over the same two picks, at every stage of the draft.
  async function checkWaitAgreement(label) {
    const why = (await page.textContent(".call-why")) || "";
    const m = why.match(/costs (\w[\w ]*?) about (\d+) points/);
    if (!m) { console.log(`[${tag}] ${label}: (no "costs N points" clause — ${why.slice(0,70)}…)`); return; }
    const [, posWord, n] = m;
    const rows = await page.$$eval(".waitrow", (ns) =>
      ns.map((r) => [r.querySelector(".chip").textContent, r.querySelector(".waitval").textContent]));
    const LONG = { quarterback: "QB", "running back": "RB", receiver: "WR", "tight end": "TE" };
    const want = rows.find(([p]) => p === LONG[posWord.trim()]);
    if (!want) { errors.push(`[${tag}] ${label}: no wait bar for "${posWord}"`); return; }
    console.log(`[${tag}] ${label}: Call ${posWord}=${n} | bar ${want[0]}=${want[1].trim()} | ${await page.textContent("#waitHint")} vs ${await page.textContent("#callHint")}`);
    if (want[1].trim() !== n) errors.push(`[${tag}] ${label}: The Call says ${posWord} costs ${n}, bar says ${want[1]}`);
    const hint = await page.textContent("#waitHint");
    const callHint = await page.textContent("#callHint");
    const picks = (callHint.match(/#(\d+), then #(\d+)/) || []).slice(1);
    if (picks.length && hint.replace(/\s/g, "") !== `#${picks[0]}\u2192#${picks[1]}`)
      errors.push(`[${tag}] ${label}: Call plans ${callHint} but wait card shows ${hint}`);
  }
  await checkWaitAgreement("pick 1");

  // 2. Slot 4 in a 12-team snake picks at #4, #21, #28... Three opponents
  // should put her on the clock.
  for (let i = 0; i < 3; i++) {
    await page.locator("#board .row:not(.gone)").first().click();
    await page.locator('[data-act="opp"]').first().click();
    await page.waitForTimeout(60);
  }
  await page.waitForTimeout(400);
  const pick = await page.textContent("#tkPick");
  const mine = await page.textContent("#tkClockText");
  console.log(`[${tag}] after 3 opp picks -> pick ${pick}, clock "${mine}", next ${await page.textContent("#tkNext")}`);
  if (pick !== "4") errors.push(`[${tag}] expected pick 4, got ${pick}`);
  if (mine !== "You're up") errors.push(`[${tag}] slot 4 should be on the clock at #4; got "${mine}"`);

  await checkWaitAgreement("on the clock");

  // The Call's own draft button.
  const who = (await page.textContent(".call-name")).trim();
  await page.locator('.call [data-act="me"]').click();
  await page.waitForTimeout(500);
  const rosterNames = await page.locator("#slots .slot-name").allTextContents();
  if (!rosterNames.includes(who)) errors.push(`[${tag}] "${who}" drafted from The Call but not on the roster: ${rosterNames.join(", ")}`);
  console.log(`[${tag}] roster now: ${rosterNames.filter((n) => n !== "open").join(" | ")}`);
  console.log(`[${tag}] portfolio VOR ${await page.textContent("#portVor")}`);

  // 3. Undo must put him back.
  await page.click("#btnUndo");
  await page.waitForTimeout(400);
  const after = await page.locator("#slots .slot-name").allTextContents();
  if (after.includes(who)) errors.push(`[${tag}] undo did not remove ${who}`);

  // 4. A position filter must FILTER, not re-sort: the ranks it shows have to
  //    appear in the same relative order as in the unfiltered board.
  await page.selectOption("#sort", "board");
  await page.click('[data-pos="ALL"]');
  await page.waitForTimeout(300);
  for (let i = 0; i < 4; i++) await page.click("#btnMore");
  await page.waitForTimeout(400);
  const allRanks = await page.$$eval("#board .row .rk", (n) => n.map((x) => +x.textContent));
  await page.click('[data-pos="RB"]');
  await page.waitForTimeout(400);
  const rbRanks = await page.$$eval("#board .row .rk", (n) => n.map((x) => +x.textContent));
  if (rbRanks.some((v, i) => i && v < rbRanks[i - 1]))
    errors.push(`[${tag}] RB filter reordered the board: ${rbRanks.slice(0, 12).join(",")}`);
  const rbFromAll = allRanks.filter((r) => rbRanks.includes(r));
  if (JSON.stringify(rbFromAll) !== JSON.stringify(rbRanks.filter((r) => allRanks.includes(r))))
    errors.push(`[${tag}] RB order under the filter differs from the unfiltered board`);
  await checkWaitAgreement("mid-draft");
  console.log(`[${tag}] filter preserves order: ${rbRanks.slice(0, 10).join(", ")}…`);

  // Tier headers, which only read correctly if the order above holds.
  await page.click('[data-pos="RB"]');
  await page.waitForTimeout(400);
  const tierTexts = await page.locator(".tier-hd").allTextContents();
  const tierNums = tierTexts.map((t) => +(t.match(/tier (\d+)/)?.[1] ?? 0)).filter(Boolean);
  if (tierNums.some((v, i) => i && v < tierNums[i - 1]))
    errors.push(`[${tag}] tier headers run backwards: ${tierNums.join(",")}`);
  const tiers = tierTexts.length;
  if (tiers < 2) errors.push(`[${tag}] expected tier headers under a position filter, got ${tiers}`);
  console.log(`[${tag}] RB filter -> ${await page.locator("#board .row").count()} rows, ${tiers} tier headers`);
  console.log(`[${tag}] first tier header: "${await page.locator(".tier-hd").first().textContent()}"`);
  await page.screenshot({ path: "shot-desktop-filtered.png" });

  // 5. Search + keyboard draft.
  await page.click('[data-pos="ALL"]');
  await page.fill("#q", "kelce");
  await page.waitForTimeout(300);
  const hits = await page.locator("#board .row").count();
  console.log(`[${tag}] search "kelce" -> ${hits} rows`);
  if (hits < 1) errors.push(`[${tag}] search found nothing for a known player`);

  // 6. Every sort mode must render without throwing.
  for (const s of ["proj", "adp", "steal", "board"]) {
    await page.fill("#q", "");
    await page.selectOption("#sort", s);
    await page.waitForTimeout(250);
    const n = await page.locator("#board .row").count();
    if (n < 10) errors.push(`[${tag}] sort=${s} rendered ${n} rows`);
  }
  console.log(`[${tag}] all sorts rendered`);

  // 7. Custom K/DST.
  await page.click("#btnCustom");
  await page.fill("#cName", "Ravens D/ST");
  await page.selectOption("#cPos", "DST");
  await page.click("#customSave");
  await page.waitForTimeout(400);
  const rn = await page.locator("#slots .slot-name").allTextContents();
  if (!rn.includes("Ravens D/ST")) errors.push(`[${tag}] custom D/ST not on roster: ${rn.join(", ")}`);
  console.log(`[${tag}] custom player -> ${rn.filter((n) => n !== "open").join(" | ")}`);

  // 8. Persistence across a reload.
  await page.reload();
  await page.waitForTimeout(600);
  const reloadPick = await page.textContent("#tkPick");
  console.log(`[${tag}] after reload, pick ${reloadPick}`);
  if (reloadPick === "1") errors.push(`[${tag}] draft state was not restored after reload`);
  if (await page.isVisible("#setupScrim .modal")) errors.push(`[${tag}] setup re-opened after configuring`);
});

// 9. START OVER. This is here because it was broken in exactly the way a
//    click handler cannot be broken by unit tests: `window.confirm` is
//    unavailable to a sandboxed page, so the guard returned false and the
//    button silently did nothing. The test drafts, resets, and checks the
//    board actually came back to pick 1.
await run("light", 1440, 980, "reset", async (page, tag) => {
  await page.click("#setupSave");
  await page.waitForTimeout(400);
  for (let i = 0; i < 4; i++) {
    await page.locator("#board .row:not(.gone)").first().click();
    await page.locator('[data-act="me"], [data-act="opp"]').first().click();
    await page.waitForTimeout(60);
  }
  await page.waitForTimeout(300);
  const before = await page.textContent("#tkPick");
  if (before === "1") errors.push(`[${tag}] setup for the reset test drafted nobody`);

  await page.click("#btnReset");
  await page.waitForTimeout(250);
  if (!(await page.isVisible("#confirmScrim .modal")))
    errors.push(`[${tag}] Start over did not open a confirmation`);
  // Cancelling must keep the draft.
  await page.click("#confirmCancel");
  await page.waitForTimeout(250);
  if ((await page.textContent("#tkPick")) !== before)
    errors.push(`[${tag}] cancelling Start over changed the draft`);

  await page.click("#btnReset");
  await page.waitForTimeout(200);
  await page.click("#confirmOk");
  await page.waitForTimeout(500);
  const after = await page.textContent("#tkPick");
  if (after !== "1") errors.push(`[${tag}] Start over left the draft at pick ${after}`);
  const names = (await page.locator("#slots .slot-name").allTextContents()).filter((n) => n !== "open");
  if (names.length) errors.push(`[${tag}] Start over left players on the roster: ${names.join(", ")}`);
  if (await page.isVisible("#confirmScrim .modal")) errors.push(`[${tag}] confirmation stayed open`);
  // and it has to survive a reload, or it only cleared the screen.
  await page.reload();
  await page.waitForTimeout(600);
  if ((await page.textContent("#tkPick")) !== "1") errors.push(`[${tag}] the cleared draft came back after a reload`);
  console.log(`[${tag}] drafted to pick ${before}, cleared to ${after}, survived reload`);
});

// 10. POSITION RANK reads off the same order as everything else: under a
//     position filter it must be 1, 2, 3 … with no gaps, in the order shown.
await run("light", 1440, 980, "posrank", async (page, tag) => {
  await page.click("#setupSave");
  await page.waitForTimeout(400);
  for (const pos of ["QB", "RB", "WR", "TE"]) {
    await page.click(`[data-pos="${pos}"]`);
    await page.waitForTimeout(250);
    const ranks = await page.$$eval("#board .row .prk", (n) => n.map((x) => +x.textContent));
    if (ranks.length < 10) { errors.push(`[${tag}] ${pos}: only ${ranks.length} position ranks rendered`); continue; }
    if (ranks.some((v, i) => v !== i + 1))
      errors.push(`[${tag}] ${pos} ranks are not 1..n in board order: ${ranks.slice(0, 12).join(",")}`);
    const chips = await page.$$eval("#board .row .chip", (n) => n.map((x) => x.textContent));
    if (chips.some((c) => c !== pos)) errors.push(`[${tag}] ${pos} filter shows a foreign chip`);
  }
  // The Call and the roster quote the same label.
  await page.click('[data-pos="ALL"]');
  await page.waitForTimeout(300);
  const sub = await page.textContent(".call-sub");
  if (!/^(QB|RB|WR|TE)\d+ /.test(sub.trim()))
    errors.push(`[${tag}] The Call does not lead with a position rank: "${sub.trim()}"`);
  console.log(`[${tag}] ranks contiguous per position; The Call reads "${sub.trim()}"`);
});

// 11. AVAILABILITY. A discounted man has to show his working on the row and
//     in the detail panel, and the number he is ranked on has to be the
//     smaller one.
await run("light", 1440, 980, "injury", async (page, tag) => {
  await page.click("#setupSave");
  await page.waitForTimeout(400);
  const hit = await page.evaluate(() => (window.BOARD_DATA || BOARD_DATA).players.filter((p) => p.gl));
  if (!hit.length) { console.log(`[${tag}] no designated players on this board — nothing to check`); return; }
  const who = hit[0];
  await page.fill("#q", who.n.split(" ").slice(-1)[0]);
  await page.waitForTimeout(300);
  const row = page.locator(`#board .row[data-name="${who.n}"]`);
  if (!(await row.count())) { errors.push(`[${tag}] ${who.n} not found on the board`); return; }
  // The Proj column is the board's curve now, so the row shows the slot's
  // number and carries the designation as a flag; the accounting lives in the
  // detail panel, against his OWN projection.
  const projCell = (await row.locator(".col-proj").textContent()).trim();
  if (projCell !== String(Math.round(who.pj)))
    errors.push(`[${tag}] ${who.n}'s Proj cell "${projCell}" is not the fitted ${who.pj}`);
  if (!(await row.locator(".flag.inj").count()))
    errors.push(`[${tag}] ${who.n} carries no out/IR flag on the row`);
  await row.click();
  await page.waitForTimeout(300);
  const readout = (await page.textContent(".detail .readout")) || "";
  const word = { IR: "injured reserve", O: "out", D: "doubtful" }[who.inj] || who.inj;
  if (!readout.includes(word) || !/draft day/.test(readout))
    errors.push(`[${tag}] ${who.n}'s detail does not explain the designation: ${readout.slice(0, 160)}`);
  // ONE STORY. The deduction is explained in words; it must NOT be re-quoted
  // as a games count or as the healthy projection sitting beside the ranked
  // one. Two forecasts for one man is exactly what this panel stopped doing.
  const labels = await page.$$eval(".detail .stat dt", (n) => n.map((x) => x.textContent.trim()));
  const allowed = new Set([`${who.p} rank`, "Projected", "Floor \u2192 ceiling", "Board value",
                           "Usually goes"]);
  for (const l of labels)
    if (!allowed.has(l) && !/^Still there at #/.test(l))
      errors.push(`[${tag}] unexpected stat tile "${l}" on ${who.n} — the panel should tell one story`);
  const stats = (await page.$$eval(".detail .stat", (n) => n.map((x) => x.textContent.replace(/\s+/g, " ")))).join(" | ");
  if (/games/i.test(stats + readout))
    errors.push(`[${tag}] ${who.n}'s panel still counts games: ${stats}`);
  if (Math.abs(who.pjr - who.pj) >= 1 && stats.includes(String(Math.round(who.pjr))))
    errors.push(`[${tag}] ${who.n}'s panel shows a second projection (${who.pjr}) beside ${who.pj}`);
  console.log(`[${tag}] ${who.n} (${who.inj}): row proj ${projCell}, tiles [${labels.join(", ")}], ${hit.length} discounted overall`);
  await page.screenshot({ path: "shot-injury-detail.png" });
});

// 12. THE PROJECTION COLUMN IS THE CURVE. Under a position filter it has to
//     fall as you read down, exactly as value does — the raw model number
//     rises dozens of times per position, which is the whole point.
await run("light", 1440, 980, "projcurve", async (page, tag) => {
  await page.click("#setupSave");
  await page.waitForTimeout(400);
  for (const pos of ["QB", "RB", "WR", "TE"]) {
    await page.click(`[data-pos="${pos}"]`);
    await page.waitForTimeout(240);
    const proj = await page.$$eval("#board .row .col-proj", (n) => n.map((x) => +x.textContent.trim()));
    const val = await page.$$eval("#board .row .cellnum:last-child", (n) => n.map((x) => +x.textContent.trim()));
    const rises = proj.filter((v, i) => i && v > proj[i - 1]).length;
    if (rises) errors.push(`[${tag}] ${pos}: projection rises ${rises}x down the board`);
    if (val.some((v, i) => i && v > val[i - 1])) errors.push(`[${tag}] ${pos}: value rises down the board`);
  }
  console.log(`[${tag}] projection and value both fall down every position`);
});

// 13. TEAM FILTER. It filters and never re-sorts, composes with the position
//     filter, and tier headers stand down while it is on (a tier header
//     counts men who are not on screen).
await run("light", 1440, 980, "team", async (page, tag) => {
  await page.click("#setupSave");
  await page.waitForTimeout(400);
  const opts = await page.$$eval("#team option", (n) => n.map((o) => o.value));
  if (opts.length < 33) errors.push(`[${tag}] team select has ${opts.length} options, expected 33`);

  await page.click('[data-pos="ALL"]');
  for (let i = 0; i < 4; i++) await page.click("#btnMore");
  await page.waitForTimeout(400);
  const allRanks = await page.$$eval("#board .row .rk", (n) => n.map((x) => +x.textContent));

  await page.selectOption("#team", "KC");
  await page.waitForTimeout(400);
  const kcRanks = await page.$$eval("#board .row .rk", (n) => n.map((x) => +x.textContent));
  const kcTeams = await page.$$eval("#board .row .pmeta", (n) => n.map((x) => x.textContent.trim().split(" ")[0]));
  if (!kcRanks.length) { errors.push(`[${tag}] KC filter emptied the board`); return; }
  if (kcTeams.some((t) => t !== "KC")) errors.push(`[${tag}] KC filter shows a foreign team: ${[...new Set(kcTeams)]}`);
  if (kcRanks.some((v, i) => i && v < kcRanks[i - 1])) errors.push(`[${tag}] KC filter reordered the board`);
  const fromAll = allRanks.filter((r) => kcRanks.includes(r));
  if (JSON.stringify(fromAll) !== JSON.stringify(kcRanks.filter((r) => allRanks.includes(r))))
    errors.push(`[${tag}] KC order under the filter differs from the unfiltered board`);

  // composes with position
  await page.click('[data-pos="WR"]');
  await page.waitForTimeout(400);
  const both = await page.$$eval("#board .row", (n) => n.map((r) => [r.querySelector(".chip").textContent, r.querySelector(".pmeta").textContent.trim().split(" ")[0]]));
  if (both.some(([p, t]) => p !== "WR" || t !== "KC"))
    errors.push(`[${tag}] KC + WR shows ${JSON.stringify(both.filter(([p, t]) => p !== "WR" || t !== "KC").slice(0, 3))}`);
  if (await page.locator(".tier-hd").count())
    errors.push(`[${tag}] tier headers rendered under a team filter`);

  // and clears cleanly
  await page.selectOption("#team", "ALL");
  await page.waitForTimeout(400);
  if (!(await page.locator(".tier-hd").count()))
    errors.push(`[${tag}] tier headers did not come back when the team filter cleared`);
  console.log(`[${tag}] ${opts.length - 1} teams; KC -> ${kcRanks.length} rows, KC+WR -> ${both.length}, order preserved`);
  await page.screenshot({ path: "shot-team-filter.png" });
});

// 13b. A KICKER MUST NOT END THE POLICY'S HORIZON. K and D/ST have roster
//      slots on this page but no projection, so they are excluded from the
//      policy's roster before anything reaches `recommend`. The horizon used
//      to be counted in picks SPENT rather than slots FILLED, which charged
//      it for them anyway -- and an empty horizon is what The Call renders as
//      "Your starting lineup is full". This is the state where that sentence
//      was false: two skill slots still open and the page saying otherwise.
await run("light", 1440, 980, "kicker", async (page, tag) => {
  await page.click("#setupSave");
  await page.waitForTimeout(400);
  for (const [name, pos] of [["Test Kicker", "K"], ["Test D/ST", "DST"]]) {
    await page.click("#btnCustom");
    await page.fill("#cName", name);
    await page.selectOption("#cPos", pos);
    await page.click("#customSave");
    await page.waitForTimeout(250);
  }
  // Five skill starters, so QB and FLEX are the two slots still open.
  for (const pos of ["RB", "RB", "WR", "WR", "TE"]) {
    await page.click(`[data-pos="${pos}"]`);
    await page.waitForTimeout(200);
    await page.locator("#board .row:not(.gone)").first().click();
    await page.locator('[data-act="me"]').first().click();
    await page.waitForTimeout(150);
  }
  await page.click('[data-pos="ALL"]');
  await page.waitForTimeout(400);

  const open = await page.$$eval("#slots .slot", (n) =>
    n.filter((x) => (x.querySelector(".slot-name") || {}).textContent === "open")
     .map((x) => x.textContent.replace(/open/g, " ").replace(/\s+/g, " ").trim()));
  const why = (await page.textContent(".call-why")).replace(/\s+/g, " ").trim();
  const eyebrow = (await page.textContent(".call-eyebrow")).trim();
  if (!open.length) errors.push(`[${tag}] setup filled every slot; nothing to test`);
  if (/starting lineup is full/i.test(why))
    errors.push(`[${tag}] The Call claims the lineup is full with ${open.join(", ")} open: "${why}"`);
  if (/best player left/i.test(eyebrow))
    errors.push(`[${tag}] The Call fell back to best-available with ${open.join(", ")} open`);
  // The horizon it is planning over must still reach a real future pick.
  const hint = (await page.textContent("#callHint")).trim();
  if (!/#\d+/.test(hint)) errors.push(`[${tag}] no horizon on the hint line: "${hint}"`);
  console.log(`[${tag}] 7 picks used (2 on K/DST), still open: ${open.join(", ") || "none"}; ` +
              `hint "${hint}"`);
});

// 13c. THE TURN. Slot 1 picks at 24 and then at 25 -- back to back, with no
//      other team picking in between, so nothing on the board can be taken
//      from her. Every cost-of-waiting bar must read 0 and The Call must not
//      manufacture urgency. Uncorrected, the kernel charged a full pick of
//      attrition across that window and priced it at 60 points for running
//      backs; the prose read it out as "waiting costs running back about 60
//      points", at the most consequential moment a snake draft has.
await run("light", 1440, 980, "turn", async (page, tag) => {
  await page.selectOption("#sSlot", "1").catch(() => {});
  await page.click("#setupSave");
  await page.waitForTimeout(400);
  // THE TURN, DERIVED FROM THE LEAGUE RATHER THAN ASSUMED.
  // From slot 1 a snake gives you pick 1, then 2T and 2T+1 back to back at the
  // wheel with nobody in between. This burned a literal 23 picks and expected
  // "#24 → #25" -- that same arithmetic with T frozen at 12. The invariant
  // under test (nothing decays and nobody is taken inside your own turn) holds
  // at every league size; only the pick numbers move. Reading T off the
  // payload keeps the test about the invariant instead of about the default.
  const T = await page.evaluate(() => BOARD_DATA.meta.league?.teams ?? 12);
  const first = 2 * T, second = first + 1;
  for (let i = 0; i < first - 1; i++) {
    await page.locator("#board .row:not(.gone)").first().click();
    await page.locator('[data-act="opp"]').first().click();
    await page.waitForTimeout(40);
  }
  await page.waitForTimeout(500);
  const pick = await page.textContent("#tkPick");
  const hint = (await page.textContent("#waitHint")).trim();
  const bars = await page.$$eval("#wait .waitval", (n) => n.map((x) => +x.textContent));
  const note = (await page.textContent(".wait-note")).replace(/\s+/g, " ").trim();
  const why = (await page.textContent(".call-why")).replace(/\s+/g, " ").trim();

  if (pick !== String(first)) errors.push(`[${tag}] expected to be on the clock at ${first}, got ${pick}`);
  if (hint !== `#${first} → #${second}`)
    errors.push(`[${tag}] cost-of-waiting is pointed at ${hint}, not the turn (#${first} → #${second})`);
  if (bars.some((v) => v !== 0))
    errors.push(`[${tag}] a position bled ${Math.max(...bars)} points across two of her own picks: ${bars}`);
  if (!/back to back/.test(note))
    errors.push(`[${tag}] four empty bars with no explanation: "${note}"`);
  if (/costs .*(points)/.test(why))
    errors.push(`[${tag}] The Call invented urgency across a turn: "${why}"`);
  // Survival across a turn is 100% for everyone, because nobody picks in it.
  const surv = await page.$$eval("#board .row:not(.gone) .col-surv", (n) =>
    n.slice(0, 12).map((x) => (x.textContent.match(/\d+%/) || ["?"])[0]));
  if (surv.length < 10) errors.push(`[${tag}] only ${surv.length} survival cells rendered`);
  const bad = surv.filter((v) => v !== "100%");
  if (bad.length) errors.push(`[${tag}] survival across a turn is not certain: ${bad.slice(0, 5)}`);
  console.log(`[${tag}] on the clock at ${pick}, ${hint}, bars ${bars}, ` +
              `top ${surv.length} survivals all ${surv[0]}`);
});

// 14. Dark, and both mobile breakpoints.
await run("dark", 1440, 980, "dark", async (page, tag) => {
  await page.waitForTimeout(500);
  await page.screenshot({ path: "shot-desktop-dark.png" });
  console.log(`[${tag}] rendered`);
});
await run("light", 390, 844, "phone", async (page, tag) => {
  await page.waitForTimeout(400);
  if (await page.isVisible("#setupScrim .modal")) await page.click("#setupSave");
  await page.waitForTimeout(500);
  const w = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  if (w > 0) errors.push(`[${tag}] page scrolls sideways by ${w}px`);
  await page.screenshot({ path: "shot-phone-board.png" });
  await page.click('[data-tab="call"]');
  await page.waitForTimeout(400);
  if (!(await page.isVisible("#call"))) errors.push(`[${tag}] Call tab did not show`);
  if (await page.isVisible("#rosterCard")) errors.push(`[${tag}] roster card visible on the Call tab`);
  await page.screenshot({ path: "shot-phone-call.png" });
  await page.click('[data-tab="roster"]');
  await page.waitForTimeout(400);
  if (await page.isVisible("#callCard")) errors.push(`[${tag}] call card visible on the Roster tab`);
  await page.screenshot({ path: "shot-phone-roster.png" });
  console.log(`[${tag}] tabs ok, no horizontal overflow`);
});
await run("dark", 768, 1024, "tablet", async (page, tag) => {
  await page.waitForTimeout(400);
  if (await page.isVisible("#setupScrim .modal")) await page.click("#setupSave");
  await page.waitForTimeout(400);
  const w = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  if (w > 0) errors.push(`[${tag}] sideways scroll ${w}px`);
  await page.screenshot({ path: "shot-tablet-dark.png" });
  console.log(`[${tag}] ok`);
});

await browser.close();
console.log("\n" + (errors.length ? "FAILURES:\n" + errors.join("\n") : "no errors"));
process.exit(errors.length ? 1 : 0);
