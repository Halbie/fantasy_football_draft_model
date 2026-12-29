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
const b = await chromium.launch(CHROME ? { executablePath: CHROME } : {});
const ctx = await b.newContext({ viewport: { width: 1120, height: 950 } });
const page = await ctx.newPage();
await page.goto(pathToFileURL(PAGE).href);
await page.waitForTimeout(400);
await page.fill("#fSlot", "6"); await page.click("#setupSave");
await page.waitForTimeout(400);
for (let i = 0; i < 40; i++) {
  await page.locator("#board .row:not(.gone)").first().click();
  await page.locator('[data-act="opp"]').first().click();
}
await page.waitForTimeout(600);
// hide the drafted so every row and header is live
await page.click("#btnHideGone");
await page.click('[data-pos="WR"]');
await page.waitForTimeout(600);
console.log("TIER HEADERS (available only):");
for (const t of (await page.locator(".tier-hd").allTextContents()).slice(0, 6))
  console.log("  " + t.replace(/\s+/g, " ").trim());

for (const idx of [0, 3, 8]) {
  const name = (await page.locator("#board .row").nth(idx).locator(".pname").textContent()).trim();
  await page.locator("#board .row").nth(idx).click();
  await page.waitForTimeout(350);
  console.log(`\n${name}:`);
  console.log("  " + (await page.textContent(".readout")).replace(/\s+/g, " ").trim());
  await page.locator("#board .row").nth(idx).click();
  await page.waitForTimeout(200);
}
console.log("\nTHE CALL:", (await page.textContent(".call-name")).trim());
console.log("WHY:", (await page.textContent(".call-why")).replace(/\s+/g, " ").trim());
await page.screenshot({ path: join(HERE, "shot-tiers.png"), clip: { x: 0, y: 110, width: 1120, height: 720 } });
await b.close();
