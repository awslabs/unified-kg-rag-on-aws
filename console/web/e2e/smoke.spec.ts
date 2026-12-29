// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
/** One pass through the console against a demo workspace: a question, its
 * provenance trail into the graph, then every page, with no request to
 * another host and no error in the page. Skipped without a browser, except
 * in CI: a CI run without one would pass having tested nothing. */
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { chromium, expect, test } from "@playwright/test";

const browser = process.env.CHROMIUM_PATH ?? chromium.executablePath();
// CI providers set CI=true (or 1); CI=false or an empty CI is a local run.
const inCI = ["true", "1"].includes((process.env.CI ?? "").trim().toLowerCase());
if (inCI && !existsSync(browser)) {
  throw new Error(`no browser at ${browser} in CI (npx playwright install chromium)`);
}
test.skip(!existsSync(browser), `no browser at ${browser} (npx playwright install chromium)`);

test("ask, follow the trail into the graph, visit every page", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  const foreign: string[] = [];
  const errors: string[] = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (url.protocol.startsWith("http") && url.origin !== origin) foreign.push(request.url());
  });
  page.on("pageerror", (error) => errors.push(String(error)));
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));

  // The address run-console printed carries the access token.
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
  await expect(page.getByRole("heading", { level: 1, name: "Ask" })).toBeVisible();
  await page.getByLabel("Question").fill("Who carries the lidar units to Kestrel Depot?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.locator(".answer-meta").first()).toBeVisible({ timeout: 60_000 });
  await expect(page.locator(".answer-text").first()).toContainText("Umbra Freight");
  // The answer's [n] opens the source it cites in the trace.
  const cite = page.locator(".answer-text .cite-link").first();
  await expect(cite).toBeVisible();
  const marker = (await cite.textContent()) ?? "";
  await cite.click();
  await expect(page.locator(".source.open .marker")).toHaveText(marker);
  await expect(page.locator(".citations-list li").first()).toBeVisible();
  await page.locator('.source[data-kind="entity"] > button').first().click();
  await expect(page.getByText("Stated in passages")).toBeVisible();
  await page.getByRole("button", { name: "Show in the graph" }).click();
  await expect(page).toHaveURL(/\/graph\?namespace=default&focus=/);
  await expect(page.locator(".trail-banner")).toContainText("From your question");
  await expect(page.locator(".graph-canvas")).toHaveAttribute("data-traced", "1");
  await expect(page.locator(".graph-canvas canvas").first()).toBeVisible();
  // Back at the answer: the conversation is there, and a follow-up carries it.
  await page.locator(".trail-banner").getByRole("button", { name: "Back to the answer" }).click();
  await expect(page.locator("article.turn")).toHaveCount(1);
  await expect(page.locator(".answer-text").first()).toContainText("Umbra Freight");
  const followUp = page.waitForRequest((request) => request.url().endsWith("/api/ask"));
  await page.locator("#question").fill("And how fast?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  expect(JSON.parse((await followUp).postData() ?? "{}").history).toHaveLength(2);
  await expect(page.locator(".answer-meta")).toHaveCount(2, { timeout: 60_000 });

  for (const [path, title] of <[string, string][]>[
    ["/ingest", "Ingest"],
    ["/evaluate", "Evaluate"],
    ["/dashboard", "Dashboard"],
    ["/settings", "Settings"],
  ]) {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1, name: title })).toBeVisible();
  }
  // Ingest starts from what the namespace holds; building less asks first.
  await page.goto("/ingest");
  await expect(page.getByText(/^The namespace default holds /)).toBeVisible();
  await page.locator("label.source").first().click();
  const graphrag = page.getByRole("checkbox", { name: /^GraphRAG/ });
  await expect(graphrag).toBeChecked();
  await graphrag.uncheck();
  await expect(page.getByText("This run removes methodologies from default")).toBeVisible();
  const start = page.getByRole("button", { name: "Start ingestion" });
  await expect(start).toBeDisabled();
  await page.getByRole("checkbox", { name: /^Remove GraphRAG/ }).check();
  await expect(start).toBeEnabled();
  await graphrag.check();
  await expect(page.getByText("This run removes methodologies from default")).toBeHidden();

  // An evaluation counts its answers, then compares with Holm-adjusted p-values.
  await page.goto("/evaluate");
  await page.getByRole("button", { name: "Start evaluation" }).click();
  await expect(page.locator(".field-help", { hasText: /answers ·/ }).first()).toBeVisible({ timeout: 60_000 });
  await expect(page.locator(".field-help", { hasText: "2 of 2 runs done" })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole("columnheader", { name: "Holm p" })).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("td .badge", { hasText: "primary" }).first()).toBeVisible();
  // Per question: every strategy's score, and the answers side by side.
  await page.getByText("Show each question’s score and answers").click();
  await page.locator(".question-toggle").first().click();
  await expect(page.locator(".answers-side .answer-card")).toHaveCount(3);

  // Settings: an edit made after a review takes the Save button with it.
  await page.goto("/settings");
  await page.getByRole("tab", { name: "YAML" }).click();
  const yaml = page.getByRole("textbox", { name: "YAML" });
  const file = await yaml.inputValue();
  const saveButton = page.getByRole("button", { name: /^Save / });
  await yaml.fill(`${file}# one\n`);
  await page.getByRole("button", { name: "Review changes" }).first().click();
  await expect(saveButton).toBeEnabled();
  await yaml.fill(`${file}# two\n`);
  await expect(saveButton).toBeHidden();

  // The theme: chosen in the shell, kept across a reload, back to the system's.
  const theme = page.getByRole("group", { name: "Theme" });
  await theme.getByRole("button", { name: "Dark" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(theme.getByRole("button", { name: "Dark" })).toHaveAttribute("aria-pressed", "true");
  await theme.getByRole("button", { name: "Light" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await theme.getByRole("button", { name: "System" }).click();
  expect(await page.evaluate(() => window.localStorage.getItem("ukr-console-theme"))).toBeNull();

  // One language picker: the top bar's.
  await expect(page.getByLabel("Language")).toHaveCount(1);
  await page.getByLabel("Language").selectOption("ko");
  await expect(page.locator("html")).toHaveAttribute("lang", "ko");

  expect(foreign).toEqual([]);
  expect(errors).toEqual([]);
});

// Regression (rv7): the top bar overflowed in English at 1200-1365 px and in
// German at every width up to 1440 (a fixed breakpoint). It compacts in
// steps (tagline, field labels) when its row does not fit, and folds into
// its menu only after them, so nothing is cut at any width (rv25: German,
// French and Russian folded at every width, the row being capped at 1440).
for (const locale of ["en", "de", "fr", "ru", "es"]) {
  for (const width of [1280, 1440]) {
    test(`the top bar fits at ${width} px in ${locale}`, async ({ page, baseURL }) => {
      const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
      await page.setViewportSize({ width, height: 900 });
      await page.addInitScript((code) => window.localStorage.setItem("ukr-console-locale", code), locale);
      const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
      const statusRead = page.waitForResponse((response) => response.url().includes("/api/status"));
      await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
      const row = page.locator(".nav-inner");
      await expect(row).toBeVisible();
      // Checked once what changes the row's width has arrived: the status
      // (the namespace chip) and the web fonts.
      await statusRead;
      await page.evaluate(() => document.fonts.ready.then(() => undefined));
      await page.waitForTimeout(100);
      const { overflow, fold } = await row.evaluate((element) => ({
        overflow: element.scrollWidth - element.clientWidth,
        fold: element.closest("header")?.getAttribute("data-fold"),
      }));
      expect(overflow).toBeLessThanOrEqual(0);
      // At the widest content width every language keeps its links inline.
      if (width === 1440) expect(fold).not.toBe("3");
      if (fold === "3") {
        // Folded: the menu opens every page link.
        await page.locator(".nav-menu").click();
        await expect(page.locator(".nav-list .nav-link")).toHaveCount(6);
        await expect(page.locator(".nav-list .nav-link").last()).toBeVisible();
      } else {
        await expect(page.locator(".nav-list .nav-link").last()).toBeInViewport();
      }
    });
  }
}

// Regression (rv26): narrowing the window folded the top bar into its menu,
// skipping the compaction steps (each step was measured as the row's
// scrollWidth, never under its width at load). Loaded wide and narrowed,
// the row takes the step it takes when loaded at that width (rv27: loaded
// folded, Japanese measured every step 8 px wide, the folded row's padding,
// and folded at 1180 px where a narrowed window fits).
for (const locale of ["en", "ko", "de", "ja"]) {
  test(`the top bar compacts as the window narrows in ${locale}`, async ({ browser, baseURL }) => {
    const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
    const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
    const open = async (width: number) => {
      const context = await browser.newContext({ viewport: { width, height: 900 } });
      await context.addInitScript((code) => window.localStorage.setItem("ukr-console-locale", code), locale);
      const page = await context.newPage();
      const statusRead = page.waitForResponse((response) => response.url().includes("/api/status"));
      await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
      await statusRead;
      // A Japanese page imports Pretendard JP's stylesheet once it turns
      // Japanese (lib/scriptFonts.ts), which can be after fonts.ready first
      // resolves: until its faces load, the labels are set in a fallback and
      // the row measures a step too wide.
      if (locale === "ja") {
        await page.waitForFunction(() => [...document.fonts].some((face) => face.family === "Pretendard JP Variable" && face.status === "loaded"));
      }
      await page.evaluate(() => document.fonts.ready.then(() => undefined));
      await page.waitForTimeout(100);
      return { context, page };
    };
    const fold = (page: import("@playwright/test").Page) => page.locator("header.nav").getAttribute("data-fold");
    const wide = await open(1920);
    for (const width of [1280, 1180]) {
      await wide.page.setViewportSize({ width, height: 900 });
      await wide.page.waitForTimeout(200);
      const direct = await open(width);
      expect(await fold(wide.page), `${width} px`).toBe(await fold(direct.page));
      const overflow = await wide.page.locator(".nav-inner").evaluate((row) => row.scrollWidth - row.clientWidth);
      expect(overflow).toBeLessThanOrEqual(0);
      await direct.context.close();
    }
    await wide.context.close();
  });
}

// Regression (rv27): at the compaction step that hides the pickers' field
// labels (1280 px in English and German), the language picker lost its
// accessible name with its label's text. axe-core finds no violation there.
const axeSource = readFileSync(createRequire(import.meta.url).resolve("axe-core/axe.min.js"), "utf8");
for (const locale of ["en", "de"]) {
  test(`no accessibility violation at 1280 px in ${locale}`, async ({ page, baseURL }) => {
    const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.addInitScript((code) => window.localStorage.setItem("ukr-console-locale", code), locale);
    const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
    const statusRead = page.waitForResponse((response) => response.url().includes("/api/status"));
    await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
    await statusRead;
    await page.evaluate(() => document.fonts.ready.then(() => undefined));
    await page.waitForTimeout(100);
    expect(await page.locator("header.nav").getAttribute("data-fold")).toBe("2");
    await expect(page.locator("#locale")).toHaveAccessibleName(locale === "de" ? "Sprache" : "Language");
    // Evaluated, not a script tag: the page's CSP allows no inline script.
    await page.evaluate(axeSource);
    const violations = await page.evaluate(async () => {
      const axe = (window as unknown as { axe: { run: (context: Document) => Promise<{ violations: { id: string; nodes: { target: string[] }[] }[] }> } }).axe;
      const { violations } = await axe.run(document);
      return violations.map((violation) => `${violation.id}: ${violation.nodes.map((node) => node.target.join(" ")).join(", ")}`);
    });
    expect(violations).toEqual([]);
  });
}

// Regression: a source's "Cited by" and "Stated in passages" #n
// links were 13-20 px wide and 20 px high, 6 px apart, under WCAG 2.2's
// 24 px target size (2.5.8). Each is 24 px at least, and axe agrees.
test("a source's passage links are 24 px targets", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
  await page.getByLabel("Question").fill("Who carries the lidar units to Kestrel Depot?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.locator(".answer-meta").first()).toBeVisible({ timeout: 60_000 });
  await page.locator(".answer-text .cite-link").first().click();
  await page.locator('.source[data-kind="entity"] > button').first().click();
  await expect(page.getByText("Stated in passages")).toBeVisible();
  const links = page.locator(".source-trail .rank-link");
  await expect(links.first()).toBeVisible();
  const boxes = await links.evaluateAll((elements) => elements.map((element) => element.getBoundingClientRect()).map(({ width, height }) => ({ width, height })));
  expect(boxes.filter(({ width, height }) => width < 24 || height < 24), JSON.stringify(boxes)).toEqual([]);
  await page.evaluate(axeSource);
  const violations = await page.evaluate(async () => {
    const axe = (window as unknown as { axe: { run: (context: Document, options: object) => Promise<{ violations: { id: string; nodes: { target: string[] }[] }[] }> } }).axe;
    const { violations } = await axe.run(document, { runOnly: { type: "rule", values: ["target-size"] } });
    return violations.map((violation) => `${violation.id}: ${violation.nodes.map((node) => node.target.join(" ")).join(", ")}`);
  });
  expect(violations).toEqual([]);
});

// A long unbroken token (an underscore file name, an id, a URL-like entity
// name) in a citation chip, a source title or excerpt, a question or the
// graph's trail banner widened the page past the viewport: 25 px at
// 390x844 for a 60-character file name, 622 px at 1280x800 for a
// 300-character token. Each is written into the rendered answer
// and banner, which must still fit the window.
const LONG_FILE = "2024_annual_supply_chain_risk_assessment_report_final_v3.txt";
const LONG_TOKEN = "x".repeat(300);
async function pageOverflow(page: import("@playwright/test").Page) {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
}
// The top bar compacts in a ResizeObserver callback (useCompactNav), a frame
// or more after the viewport changes: read straight after a resize, the page
// was as wide as the top bar still laid out for the old width (815 px over
// at 390 px on a loaded CI runner). Wait until its fold and the window's
// width read the same on two animation frames in a row and its row fits.
async function settleNav(page: import("@playwright/test").Page) {
  await page.waitForFunction(
    () => {
      const header = document.querySelector<HTMLElement>("header.nav");
      const row = header?.querySelector<HTMLElement>(".nav-inner");
      if (!header || !row) return true;
      const seen = `${header.dataset.fold}:${window.innerWidth}`;
      const state = window as unknown as { navSeen?: string };
      const settled = state.navSeen === seen && row.scrollWidth <= row.clientWidth;
      state.navSeen = seen;
      return settled;
    },
    undefined,
    { polling: "raf" },
  );
}
async function writeInto(page: import("@playwright/test").Page, selectors: string[], text: string) {
  await page.evaluate(
    ({ selectors, text }) => {
      for (const selector of selectors) {
        for (const element of document.querySelectorAll(selector)) element.textContent = text;
      }
    },
    { selectors, text },
  );
}
test("a long unbroken token wraps instead of widening the Ask and Graph pages", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.setViewportSize({ width: 390, height: 844 });
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
  await page.getByLabel("Question").fill("Who carries the lidar units to Kestrel Depot?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.locator(".answer-meta").first()).toBeVisible({ timeout: 60_000 });
  await page.locator(".answer-text .cite-link").first().click();
  await expect(page.locator(".source.open")).toBeVisible();
  const answerParts = [".question", ".citation-label", ".source-title", ".source.open .source-excerpt"];
  for (const [viewport, text] of <[{ width: number; height: number }, string][]>[
    [{ width: 390, height: 844 }, LONG_FILE],
    [{ width: 390, height: 844 }, LONG_TOKEN],
    [{ width: 1280, height: 800 }, LONG_TOKEN],
  ]) {
    await page.setViewportSize(viewport);
    await settleNav(page);
    await writeInto(page, answerParts, text);
    expect(await pageOverflow(page), `${viewport.width}px, ${text.length} characters`).toBeLessThanOrEqual(0);
  }
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.locator('.source[data-kind="entity"] > button').first().click();
  await page.getByRole("button", { name: "Show in the graph" }).click();
  await expect(page.locator(".trail-banner")).toContainText("From your question");
  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: 800 });
    await settleNav(page);
    await writeInto(page, [".trail-banner > span:not(.dot):not(.seg)"], LONG_TOKEN);
    expect(await pageOverflow(page), `graph at ${width}px`).toBeLessThanOrEqual(0);
  }
});

// On the Graph page a long entity name in the side sheet's lists (the most
// connected entities, the communities) widened the page by 73 px at 390x844
// and 63 px at 1280x800 for a 60-character name, and the canvas legend cut a
// long community label at the canvas edge. Both wrap.
test("a long entity name wraps in the Graph page's lists and legend", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.goto(token ? `/graph?token=${encodeURIComponent(token)}` : "/graph");
  await expect(page.locator(".graph-canvas canvas").first()).toBeVisible({ timeout: 60_000 });
  const names = "ul.list-plain button > span:not(.id)";
  for (const tab of [0, 1]) {
    await page.getByRole("tab").nth(tab).click();
    await expect(page.locator(names).first()).toBeVisible();
    for (const width of [1280, 390]) {
      for (const text of [LONG_FILE, LONG_TOKEN]) {
        await page.setViewportSize({ width, height: 844 });
        await settleNav(page);
        await writeInto(page, [names, ".legend-item"], text);
        const label = `tab ${tab} at ${width}px, ${text.length} characters`;
        expect(await pageOverflow(page), label).toBeLessThanOrEqual(0);
        const cut = await page.locator(".legend-item").evaluateAll((items) =>
          items.map((item) => item.getBoundingClientRect().right - (item.parentElement?.getBoundingClientRect().right ?? 0)),
        );
        expect(cut.length, label).toBeGreaterThan(0);
        expect(cut.filter((overflow) => overflow > 1), label).toEqual([]);
      }
    }
  }
});

// The composer's "Search strategy" and "Options" toggles were 20 px high
// and passed axe's target-size only on their spacing: 24 px targets in
// every locale, at the narrowest width, before and after an answer.
test("the composer's option toggles are 24 px targets", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.setViewportSize({ width: 390, height: 900 });
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  for (const locale of ["en", "de", "fr", "ru", "es", "it", "pt", "ko", "ja", "zh"]) {
    await page.addInitScript((code) => window.localStorage.setItem("ukr-console-locale", code), locale);
    await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
    const toggles = page.locator(".composer-options summary");
    await expect(toggles.first()).toBeVisible();
    const boxes = await toggles.evaluateAll((elements) => elements.map((element) => element.getBoundingClientRect()).map(({ width, height }) => ({ width, height })));
    expect(boxes.length, locale).toBeGreaterThan(1);
    expect(boxes.filter(({ width, height }) => width < 24 || height < 24), `${locale} ${JSON.stringify(boxes)}`).toEqual([]);
  }
});

// Regression (arch E14): the Graph page's Analysis tables (schema
// conformance, evidence) cut off their last column in the side panel at
// 1440 and 1920 px in English and German. Every table there fits its panel.
for (const locale of ["en", "de", "fr", "ru", "es", "it", "pt", "ko", "ja", "zh"]) {
  for (const width of [1440, 1920]) {
    test(`the graph analysis tables fit at ${width} px in ${locale}`, async ({ page, baseURL }) => {
      const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
      await page.setViewportSize({ width, height: 1000 });
      await page.addInitScript((code) => window.localStorage.setItem("ukr-console-locale", code), locale);
      const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
      await page.goto(token ? `/graph?token=${encodeURIComponent(token)}` : "/graph");
      await expect(page.locator(".graph-canvas canvas").first()).toBeVisible({ timeout: 60_000 });
      await page.getByRole("tab").nth(2).click();
      await page.evaluate(() => document.fonts.ready.then(() => undefined));
      const wraps = page.locator('[role="tabpanel"] .table-wrap');
      await expect(wraps.first()).toBeVisible();
      const cut = await wraps.evaluateAll((elements) => elements.map((element) => element.scrollWidth - element.clientWidth));
      expect(cut.length).toBeGreaterThanOrEqual(2);
      expect(cut.every((overflow) => overflow <= 0), JSON.stringify(cut)).toBe(true);
    });
  }
}

// Regression: an opened source's excerpt was a -webkit-box without a clamp,
// which dropped a line break standing alone between two highlighted
// phrases: "destination: Kestrel Depot\nKestrel Depot will add..." read
// "Kestrel DepotKestrel Depot". Each line of the excerpt keeps its own line.
test("an opened source keeps the line break between two highlights", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  // The answer's sources are one fixed entity whose description holds the
  // question's phrase twice, a line break apart: the layout is tested, not
  // what the demo's corpus happens to say.
  const source = {
    rank: 1,
    kind: "entity",
    id: "e2e-kestrel-depot",
    title: "Kestrel Depot",
    score: 1,
    excerpt: "Entity: Kestrel Depot\nType: location\nDescription: destination: Kestrel Depot\nKestrel Depot will add a second storage bay.",
    truncated: false,
    document_ids: [],
    file_name: null,
    chunk_id: null,
    text_unit_ids: [],
    source_kinds: [],
    iri: null,
    provenance: null,
    entity_type: "location",
  };
  await page.route(
    (url) => url.pathname === "/api/ask",
    async (route) => {
      const response = await route.fetch();
      const events = (await response.text()).split("\n\n").map((block) => {
        const data = block.startsWith("data:") ? JSON.parse(block.slice(5)) : null;
        if (data?.kind !== "result") return block;
        return `data: ${JSON.stringify({ ...data, sources: [source], citations: [] })}`;
      });
      await route.fulfill({ status: response.status(), headers: response.headers(), body: events.join("\n\n") });
    },
  );
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
  await page.getByLabel("Question").fill("Where does Kestrel Depot store the units?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.locator(".answer-meta").first()).toBeVisible({ timeout: 60_000 });
  await page.locator('.source[data-kind="entity"] > button').first().click();
  const excerpt = page.locator(".source.open .source-excerpt");
  await expect(excerpt.locator("mark")).toHaveCount(2);
  const tops = await excerpt.evaluate((element) => {
    const nodes = [...element.childNodes];
    const i = nodes.findIndex((node, k) => node.nodeType === Node.TEXT_NODE && node.textContent === "\n" && nodes[k - 1]?.nodeName === "MARK" && nodes[k + 1]?.nodeName === "MARK");
    return i < 0 ? [] : [nodes[i - 1], nodes[i + 1]].map((node) => Math.round((node as Element).getBoundingClientRect().top));
  });
  expect(tops, "the excerpt has two highlights a line break apart").toHaveLength(2);
  expect(tops[1]!).toBeGreaterThan(tops[0]!);
});

// A persistent fault of one step (a k-NN circuit breaker failing every
// vector search) answered each question from the rest of its evidence: the
// dashboard read them all as answered, with no error. The server counts
// partial answers (every strategy row names its count, 0 included), and the
// page shows them apart from the errors, in the strategy rows too, without
// widening the page at 390 px.
test("the dashboard counts partial answers apart from the errors", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  const served: { totals?: Record<string, unknown>; strategies?: Record<string, unknown>[] } = {};
  await page.route(
    (url) => url.pathname === "/api/dashboard",
    async (route) => {
      const response = await route.fetch();
      const body = (await response.json()) as { totals: Record<string, unknown>; strategies: Record<string, unknown>[] };
      served.totals = body.totals;
      served.strategies = body.strategies;
      // Every tile the page can show, so each is at its narrowest.
      body.totals = { ...body.totals, partial: 2, limited: 1, blocked: 1, cancelled: 1, cost_usd: 12345.678 };
      body.strategies = body.strategies.map((row, i) => ({ ...row, partial: i === 0 ? 2 : 0 }));
      await route.fulfill({ response, json: body });
    },
  );
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  // A question first, so the dashboard has a strategy row of its own.
  await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
  await page.getByLabel("Question").fill("Who carries the lidar units to Kestrel Depot?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.locator(".answer-meta").first()).toBeVisible({ timeout: 60_000 });
  await page.goto("/dashboard");
  const header = page.getByRole("columnheader", { name: "Partial answers" });
  await expect(header).toBeVisible({ timeout: 60_000 });
  expect(Object.keys(served.totals ?? {})).toContain("partial");
  expect(served.strategies?.length ?? 0).toBeGreaterThan(0);
  for (const row of served.strategies ?? []) expect(Object.keys(row)).toContain("partial");
  const tile = page.locator(".stat", { hasText: "Partial answers" });
  await expect(tile).toContainText("2");
  // Regression: the cost broke in the middle of its digits in a narrow tile.
  const cost = page.locator(".stat-value", { hasText: "$12,345.68" });
  const [costHeight, height] = [await cost.boundingBox(), await tile.locator(".stat-value").boundingBox()].map((box) => box?.height);
  expect(costHeight).toBeCloseTo(height ?? 0, 0);
  await expect(page.getByText(/Partial answers counts the questions answered or declined after a step failed .*, so without its result/)).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await settleNav(page);
  expect(await pageOverflow(page), "dashboard at 390px").toBeLessThanOrEqual(0);
});

// Regression: a bar chart was laid out as wide as its sheet, not as wide as
// it is drawn, so the last bars were cut off and could not be scrolled to:
// the newest days of a month, and most of a large graph's connection counts.
test("every bar of a chart wider than its sheet can be reached", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  await page.route(
    (url) => url.pathname === "/api/dashboard",
    async (route) => {
      const response = await route.fetch();
      const body = (await response.json()) as { totals: Record<string, unknown>; timeline: Record<string, unknown>[] };
      body.totals = { ...body.totals, queries: 31 };
      body.timeline = Array.from({ length: 31 }, (_, i) => ({ day: `2026-10-${String(i + 1).padStart(2, "0")}`, queries: 2 + (i % 5), errors: 0, latency_p50: 3.25 + (i % 7) }));
      await route.fulfill({ response, json: body });
    },
  );
  await page.route(
    (url) => url.pathname === "/api/graphs/data",
    async (route) => {
      const response = await route.fetch();
      const body = (await response.json()) as { stats: Record<string, unknown> };
      body.stats = { ...body.stats, degree_histogram: Array.from({ length: 30 }, (_, i) => [i, 90 - 3 * i]) };
      await route.fulfill({ response, json: body });
    },
  );
  // Of a chart: whether its box shows the first and the last bar whole,
  // scrolls, stands at its start, and can be focused (so scrolled by key).
  const shown = (label: string) =>
    page.getByRole("img", { name: label }).evaluate((svg) => {
      const box = svg.parentElement!;
      const view = box.getBoundingClientRect();
      const seen = [...svg.querySelectorAll(".bar")].map((bar) => {
        const { left, right } = bar.getBoundingClientRect();
        return left >= view.left - 0.5 && right <= view.right + 0.5;
      });
      return { bars: seen.length, first: seen[0], last: seen.at(-1), scrolls: box.scrollWidth > box.clientWidth, atStart: box.scrollLeft === 0, focusable: box.tabIndex === 0 };
    });
  const scroll = (label: string, to: number) => page.getByRole("img", { name: label }).evaluate((svg, left) => svg.parentElement!.scrollTo({ left, behavior: "instant" }), to);
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
  for (const width of [1280, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/dashboard");
    // The days: opened at the newest, back to the first.
    for (const label of ["Questions per day", "Median time per day"]) {
      await expect(page.getByRole("img", { name: label })).toBeVisible({ timeout: 60_000 });
      const at = `${label} at ${width}px`;
      expect(await shown(label), at).toMatchObject({ bars: 31, last: true, scrolls: true, atStart: false, focusable: true });
      await scroll(label, 0);
      expect(await shown(label), at).toMatchObject({ first: true, atStart: true });
    }
    await settleNav(page);
    expect(await pageOverflow(page), `dashboard at ${width}px`).toBeLessThanOrEqual(0);
    // The connection counts: opened at 0, on to the largest.
    await page.goto("/graph");
    await page.getByRole("tab", { name: "Analysis" }).click();
    const label = "Entities by number of connections";
    await expect(page.getByRole("img", { name: label })).toBeVisible({ timeout: 60_000 });
    expect(await shown(label), `${label} at ${width}px`).toEqual({ bars: 30, first: true, last: false, scrolls: true, atStart: true, focusable: true });
    await scroll(label, 10_000);
    expect(await shown(label), `${label} at ${width}px`).toMatchObject({ last: true });
    await settleNav(page);
    expect(await pageOverflow(page), `graph at ${width}px`).toBeLessThanOrEqual(0);
  }
});

// Regression: the Entity panel's relationship types (RELATED_TO,
// DELIVERS_TO) shrank to one or two letters per line beside a long
// description at 1440 px. Each type now keeps one line.
test("the entity panel's relationship types keep one line at 1440 px", async ({ page, baseURL }) => {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  // Every relationship gets a long description and a type of its own
  // length, so the panel's rows are the ones the bug showed up in whatever
  // the demo's graph says.
  await page.route(
    (url) => url.pathname === "/api/graphs/data",
    async (route) => {
      const response = await route.fetch();
      const body = (await response.json()) as { edges: { type?: string; description?: string | null }[] };
      const types = ["RELATED_TO", "CONTRACTS_WITH", "DELIVERS_TO"];
      body.edges = body.edges.map((edge, i) => ({
        ...edge,
        type: types[i % types.length],
        description: "A relationship stated at length, long enough to fill two lines of the panel beside its type label.",
      }));
      await route.fulfill({ response, json: body });
    },
  );
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.goto(token ? `/graph?token=${encodeURIComponent(token)}` : "/graph");
  await expect(page.locator(".graph-canvas canvas").first()).toBeVisible({ timeout: 60_000 });
  await page.locator('[role="tabpanel"] .list-plain button').first().click();
  const types = page.locator('[role="tabpanel"] .list-plain .neighbour + .id');
  await expect(types.first()).toBeVisible();
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const lines = await types.evaluateAll((elements) =>
    elements.map((element) => {
      // The line boxes the text lays out in, not the element's height.
      const range = document.createRange();
      range.selectNodeContents(element);
      const tops = new Set([...range.getClientRects()].map((rect) => Math.round(rect.top)));
      return { type: element.textContent, lines: tops.size };
    }),
  );
  expect(lines.length).toBeGreaterThanOrEqual(2);
  expect(lines.filter((entry) => entry.lines > 1), JSON.stringify(lines)).toEqual([]);
});

// Regression (arch E1): with a second namespace ingested, the Graph page
// opened that namespace's newer export and an answer's "Show in the graph"
// drew another namespace's graph. Both open the config namespace's.
test("the graph is the namespace's with two namespaces exported", async ({ page, baseURL }) => {
  test.setTimeout(240_000);
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  await page.goto(token ? `/ask?token=${encodeURIComponent(token)}` : "/ask");
  const headers = { "X-Console-Request": "1", ...(token ? { "X-Console-Token": token } : {}) };
  const { corpora } = (await (await page.request.get("/api/corpora", { headers })).json()) as { corpora: { ref: string }[] };
  const started = await page.request.post("/api/jobs/ingest", { headers, data: { corpus: corpora[0]!.ref, namespace: "e2e-other" } });
  expect(started.ok(), await started.text()).toBe(true);
  const { id } = (await started.json()) as { id: string };
  await expect
    .poll(async () => ((await (await page.request.get(`/api/jobs/${id}`, { headers })).json()) as { status: string }).status, { timeout: 180_000, intervals: [1000] })
    .toBe("succeeded");
  // The other namespace's export is the newest one listed.
  const listed = (await (await page.request.get("/api/graphs", { headers })).json()) as { graphs: { ref: string; namespace: string | null }[]; current: { namespace: string; ref: string | null } };
  expect(listed.graphs[0]?.namespace).toBe("e2e-other");
  expect(listed.current.namespace).toBe("default");
  const picked = () => page.locator(".page-head select option:checked");

  await page.goto("/graph");
  await expect(page.locator(".graph-canvas canvas").first()).toBeVisible({ timeout: 60_000 });
  await expect(picked()).toContainText("default");

  await page.goto("/ask");
  await page.getByLabel("Question").fill("Who carries the lidar units to Kestrel Depot?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.locator(".answer-meta").first()).toBeVisible({ timeout: 60_000 });
  await page.locator('.source[data-kind="entity"] > button').first().click();
  await page.getByRole("button", { name: "Show in the graph" }).click();
  await expect(page).toHaveURL(/\/graph\?namespace=default&focus=/);
  await expect(page.locator(".graph-canvas")).toHaveAttribute("data-traced", "1");
  await expect(picked()).toContainText("default");
  await expect(page.getByText("No graph of")).toHaveCount(0);

  // The header's picker (arch E3) switches Graph and Ask to the other
  // namespace, and keeps the choice across a reload.
  const header = page.getByRole("combobox", { name: "Namespace" });
  await page.goto("/graph");
  await expect(header).toHaveValue("default");
  await header.selectOption("e2e-other");
  await expect(picked()).toContainText("e2e-other");
  await expect(page.locator(".graph-canvas canvas").first()).toBeVisible({ timeout: 60_000 });
  await page.reload();
  await expect(header).toHaveValue("e2e-other");
  await page.goto("/ask");
  const asked = page.waitForRequest((request) => request.url().endsWith("/api/ask"));
  await page.getByLabel("Question").fill("Who carries the lidar units to Kestrel Depot?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  expect(JSON.parse((await asked).postData() ?? "{}").namespace).toBe("e2e-other");
  await expect(page.locator(".answer-meta").first()).toBeVisible({ timeout: 60_000 });
  await header.selectOption("default");
});

// Regression (WCAG 2.2 2.4.11 Focus Not Obscured): a
// control keyboard focus reaches sat under a sticky bar. Tabbing forward
// left the suggested questions of an empty Ask page under the docked
// composer at laptop heights (at 1280x600 all three); tabbing backward, or
// at 200 % zoom (640x400 CSS px), it left them under the top bar (two of
// four at 640x400, one with a six-line question at 1280x600). Focus
// scrolls what it reaches clear of both bars, either way, on every page.
const FOCUS_VIEWPORTS = [
  { width: 1280, height: 600 },
  { width: 390, height: 844 },
  { width: 640, height: 400 },
];

/** How the focused element sits against the sticky bars: ``outside`` when
 * it is in the top bar itself (or nothing outside ``body`` is focused),
 * ``fits`` whether it fits between the bars, ``hidden`` the bars that cover
 * any of it, ``covered`` what else is on top at three of its points. */
async function focusPlacement(page: import("@playwright/test").Page) {
  return page.evaluate(() => {
    const element = document.activeElement as HTMLElement | null;
    const header = document.querySelector<HTMLElement>("header.nav");
    if (!element || element === document.body || !header || header.contains(element)) return { outside: true } as const;
    const box = element.getBoundingClientRect();
    const top = header.getBoundingClientRect().bottom;
    // The Ask page is kept, hidden, while another page shows.
    const dock = [...document.querySelectorAll<HTMLElement>(".composer-dock")].find((bar) => bar.checkVisibility());
    const inDock = dock?.contains(element) ?? false;
    const bottom = dock && !inDock ? dock.getBoundingClientRect().top : window.innerHeight;
    // Scroll offsets are whole pixels and the layout is not: a box may
    // land up to a pixel past a bar's edge.
    const slack = 1.5;
    const hidden: string[] = [];
    if (box.top < top - slack) hidden.push(`top bar (${Math.round(box.top)} < ${Math.round(top)})`);
    if (!inDock && box.bottom > bottom + slack) {
      hidden.push(`${dock ? "composer" : "window bottom"} (${Math.round(box.bottom)} > ${Math.round(bottom)})`);
    }
    const points: [number, number][] = [
      [box.left + 10, box.top + 5],
      [box.left + box.width / 2, box.top + box.height / 2],
      [box.right - 10, box.bottom - 5],
    ];
    const covered = points
      .map(([x, y]) => document.elementFromPoint(x, y))
      .filter((over) => !over || !element.contains(over))
      .map((over) => (over ? `${over.tagName}.${over.className}` : "nothing"));
    const name = `${element.tagName.toLowerCase()} "${(element.getAttribute("aria-label") ?? element.textContent ?? "").trim().slice(0, 40)}"`;
    return { outside: false, name, fits: box.height <= bottom - top, visible: box.width > 0 && box.height > 0, hidden, covered } as const;
  });
}

async function openPage(page: import("@playwright/test").Page, baseURL: string | undefined, path: string) {
  const origin = new URL(baseURL ?? "http://127.0.0.1:8501").origin;
  const token = new URL(process.env.CONSOLE_URL ?? origin).searchParams.get("token") ?? process.env.CONSOLE_TOKEN;
  await page.addInitScript(() => window.localStorage.setItem("ukr-console-locale", "en"));
  await page.goto(token ? `${path}?token=${encodeURIComponent(token)}` : path);
  await expect(page.locator("main h1:visible")).toBeVisible();
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
}

for (const viewport of FOCUS_VIEWPORTS) {
  test(`no sticky bar hides a focused suggestion at ${viewport.width}x${viewport.height}`, async ({ page, baseURL }) => {
    await page.setViewportSize(viewport);
    await openPage(page, baseURL, "/ask");
    const samples = page.locator(".sample");
    await expect(samples.first()).toBeVisible();
    const count = await samples.count();
    expect(count).toBeGreaterThan(0);
    const question = page.getByLabel("Question");
    // An empty question, then a six-line one (a taller composer).
    for (const lines of [0, 6]) {
      await question.fill(Array.from({ length: lines }, (_, index) => `line ${index + 1}`).join("\n"));
      for (const backward of [false, true]) {
        const pass = `${lines}-line question, ${backward ? "Shift+Tab" : "Tab"}`;
        // Forward from above the first suggestion, backward from the question.
        await page.evaluate(() => window.scrollTo(0, 0));
        if (backward) await question.focus();
        else await samples.first().focus();
        for (let step = 0; step < count; step += 1) {
          const index = backward ? count - 1 - step : step;
          // Backward, the composer's own controls come first.
          for (let press = 0; press < 20 && (backward || step > 0); press += 1) {
            await page.keyboard.press(backward ? "Shift+Tab" : "Tab");
            if (await samples.nth(index).evaluate((element) => element === document.activeElement)) break;
          }
          await expect(samples.nth(index)).toBeFocused();
          const placement = await focusPlacement(page);
          const where = `${pass}: suggestion ${index + 1} of ${count}`;
          expect(placement.outside, where).toBe(false);
          if (placement.outside) continue;
          expect(placement.hidden, where).toEqual([]);
          expect(placement.covered, where).toEqual([]);
        }
      }
    }
  });

  // Every control of every page, both ways: none ends up under the top bar
  // (or the composer) when it fits between them.
  for (const path of ["/ask", "/ingest", "/evaluate", "/graph", "/dashboard", "/settings"]) {
    test(`no sticky bar hides a focused control on ${path} at ${viewport.width}x${viewport.height}`, async ({ page, baseURL }) => {
      await page.setViewportSize(viewport);
      await openPage(page, baseURL, path);
      // The page settles (its data loaded) before focus walks it.
      await page.waitForLoadState("networkidle");
      const problems: string[] = [];
      let checked = 0;
      for (const backward of [false, true]) {
        await page.evaluate((last) => {
          window.scrollTo(0, last ? document.documentElement.scrollHeight : 0);
          (document.querySelector("main") as HTMLElement).focus({ preventScroll: true });
        }, backward);
        // Backward starts past the page's last control: from the end of main.
        if (backward) {
          await page.evaluate(() => {
            const sentinel = document.createElement("span");
            sentinel.tabIndex = 0;
            sentinel.id = "focus-walk-end";
            document.querySelector("main")?.append(sentinel);
            sentinel.focus();
          });
        }
        const seen = new Set<string>();
        for (let press = 0; press < 120; press += 1) {
          await page.keyboard.press(backward ? "Shift+Tab" : "Tab");
          const placement = await focusPlacement(page);
          if (placement.outside) break;
          if (!placement.visible || !placement.fits) continue;
          checked += 1;
          if (placement.hidden.length) {
            const line = `${backward ? "Shift+Tab" : "Tab"} ${placement.name}: ${placement.hidden.join(", ")}`;
            if (!seen.has(line)) problems.push(line);
            seen.add(line);
          }
        }
        await page.evaluate(() => document.getElementById("focus-walk-end")?.remove());
      }
      expect(checked).toBeGreaterThan(0);
      expect(problems).toEqual([]);
    });
  }
}
