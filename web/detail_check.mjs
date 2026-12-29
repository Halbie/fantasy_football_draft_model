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
const ctx = await b.newContext({ viewport: { width: 1000, height: 900 } });
const page = await ctx.newPage();
await page.goto(pathToFileURL(PAGE).href);
await page.waitForTimeout(400);
await page.click("#setupSave");
await page.waitForTimeout(400);
// Ja'Marr Chase sits on a plateau with Puka Nacua (both +127, WR tier 2)
await page.fill("#q", "Chase");
await page.waitForTimeout(300);
await page.locator("#board .row").first().click();
await page.waitForTimeout(400);
console.log("STATS:", (await page.$$eval(".stat", n => n.map(x => x.textContent.replace(/\s+/g," ").trim()))).join(" | "));
console.log("\nREADOUT:", (await page.textContent(".readout")).replace(/\s+/g, " ").trim());
await page.screenshot({ path: join(HERE, "shot-detail.png"), clip: { x: 0, y: 120, width: 1000, height: 460 } });
await b.close();
