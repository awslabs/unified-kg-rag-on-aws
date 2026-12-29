// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from "vitest";
import source from "./i18n.tsx?raw";
import { catalogOf, initialLocale, interpolate, loadAllCatalogs, LOCALES, makeI18n, translate, type Locale } from "./i18n";

const PLURAL = /_(zero|one|two|few|many|other)$/;
await loadAllCatalogs();
const catalog = (locale: Locale) => catalogOf(locale) ?? {};
const en = catalog("en");

function base(key: string): string {
  return key.replace(PLURAL, "");
}
function placeholders(text: string): string[] {
  return [...text.matchAll(/\{\{\s*(\w+)\s*\}\}/g)].map((m) => m[1] ?? "").sort();
}
const pluralBases = new Set(Object.keys(en).filter((k) => PLURAL.test(k)).map(base));

describe.each(Object.keys(LOCALES) as Locale[])("the %s catalog", (locale) => {
  const messages = catalog(locale);
  const categories = new Intl.PluralRules(LOCALES[locale].tag).resolvedOptions().pluralCategories;

  it("has every key of the English catalog and no other", () => {
    const keys = new Set(Object.keys(messages).map(base));
    const expected = new Set(Object.keys(en).map(base));
    expect([...expected].filter((k) => !keys.has(k))).toEqual([]);
    expect([...keys].filter((k) => !expected.has(k))).toEqual([]);
  });

  it("has exactly the plural forms of its language", () => {
    for (const key of pluralBases) {
      const forms = Object.keys(messages)
        .filter((k) => base(k) === key && PLURAL.test(k))
        .map((k) => k.match(PLURAL)?.[1])
        .sort();
      expect(forms, key).toEqual([...categories].sort());
      expect(messages[key], key).toBeUndefined();
    }
  });

  it("keeps every placeholder of the English message", () => {
    for (const [key, text] of Object.entries(messages)) {
      const source = en[key] ?? en[`${base(key)}_other`];
      expect(source, key).toBeDefined();
      // A plural form may leave the count out ("The gate passed").
      const plural = PLURAL.test(key);
      const strip = (names: string[]) => (plural ? names.filter((n) => n !== "count") : names);
      expect(strip(placeholders(text)), key).toEqual(strip(placeholders(source as string)));
      // A separator may be a space or nothing (common.sentenceSeparator in
      // Japanese and Chinese, whose "。" sets a sentence off).
      if (!key.endsWith("Separator")) expect(text.trim(), key).not.toBe("");
    }
  });

  it("gives each Dashboard tile of one row its own label", () => {
    // "Declined" and "Refused" both read 拒否 / Rechazadas / Refusées (rv48).
    const tiles = ["questions", "latencyP50", "latencyP95", "declineRate", "limited", "errors", "partial", "refused", "blocked", "cancelled", "cost"];
    const labels = tiles.map((tile) => messages[`dashboard.${tile}`]);
    expect(new Set(labels).size, labels.join(" | ")).toBe(tiles.length);
  });
});

describe("the Korean catalog", () => {
  // A particle after a placeholder depends on the value's last syllable;
  // "을(를)" style fallbacks read as machine output. Phrase around them.
  it("has no particle fallbacks", () => {
    const fallbacks = Object.entries(catalog("ko")).filter(([, text]) => /[을를이가은는과와으]\([을를이가은는과와으로]+\)/.test(text));
    expect(fallbacks).toEqual([]);
  });
});

describe("the texts on partial answers", () => {
  // "Without a failed step" reads as "with no failed step", the opposite, in
  // these languages (the hint and the notice of an answer that lacks one).
  it.each<[Locale, RegExp]>([
    ["ko", /실패한[^.]*단계[^.]*없이/],
    ["ja", /失敗した[^。]*ステップ[^。]*なしで/],
    ["de", /ohne (?:einen |einige )?fehlgeschlagene/],
    ["it", /senza (?:un |alcuni )?passaggi?o? non riuscit/],
    ["zh", /缺少(?:一些)?失败/],
  ])("say in %s that a step failed, not that none did", (locale, opposite) => {
    for (const key of ["ask.partialHelp", "dashboard.partialHint"]) expect(catalog(locale)[key], key).not.toMatch(opposite);
  });
});

describe("translate", () => {
  it("picks the plural form of the count and formats it", () => {
    expect(translate("en", "ask.trace.read", { count: 1 })).toBe("The answer read 1 source");
    expect(translate("en", "ask.trace.read", { count: 1200 })).toBe("The answer read 1,200 sources");
  });
  it("falls back to English, then to the key", () => {
    expect(translate("ko", "no.such.key")).toBe("no.such.key");
  });
  it("leaves an unknown placeholder visible", () => {
    expect(interpolate("a {{b}} {{c}}", { b: 1 })).toBe("a 1 {{c}}");
  });
});

describe("initialLocale", () => {
  it("prefers the saved choice, then the browser languages", () => {
    expect(initialLocale("ja", ["ko-KR"])).toBe("ja");
    expect(initialLocale(null, ["pt-BR", "en"])).toBe("pt");
    expect(initialLocale("xx", ["sv-SE"])).toBe("en");
  });
});

describe("formats", () => {
  it("follows the locale", () => {
    const de = makeI18n("de", () => undefined);
    expect(de.number(1234.5)).toBe("1.234,5");
    expect(de.usd(0.0042)).toContain("0,0042");
    expect(makeI18n("en", () => undefined).percent(0.25)).toBe("25%");
    expect(makeI18n("ko", () => undefined).number(null)).toBe("—");
  });
});

describe("the catalogs", () => {
  it("load on demand but English", () => {
    // Regression: all ten were in the main chunk (916 kB).
    const imported = [...source.matchAll(/^import \w+ from "\.\/locales\/(\w+)\.json";$/gm)].map((m) => m[1]);
    expect(imported).toEqual(["en"]);
  });
});
