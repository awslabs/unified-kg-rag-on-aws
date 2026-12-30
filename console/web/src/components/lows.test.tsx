// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { modelIds } from "../App";
import { I18nProvider, LOCALES, makeI18n, translate, type Locale } from "../i18n/i18n";
import { contentLang } from "../lib/contentLang";
import type { Source } from "../lib/types";
import { EvidenceTrace } from "./EvidenceTrace";
import { stageName } from "./JobPanel";
import { formatBytes, isBudgetStop, JobStatusBadge } from "./ui";
import { fitting, NAV_FOLDED } from "../lib/useCompactNav";
import { BudgetNotice, IngestResult, questionTitle, runModelCalls } from "../pages/IngestPage";
import { degradedKind, partialHelp, RouteNote, routingNote } from "../pages/AskPage";
import { RemovedKeys, SettingsPage } from "../pages/SettingsPage";
import { failureHelp } from "../lib/api";
import { MetricName } from "./charts";
import type { JobRecord } from "../lib/types";

describe("small copy", () => {
  it("names every stage in every locale, an unknown one by its id", () => {
    expect(stageName((k) => translate("ko", k), "community_detection")).toBe("커뮤니티 탐지");
    expect(stageName((k) => translate("en", k), "document_parsing")).toBe("Document parsing");
    expect(stageName((k) => translate("en", k), "new_stage")).toBe("new_stage");
  });

  it("lists the distinct model ids, not the provider", () => {
    expect(modelIds({ answer_generation: "qwen2.5:7b", entity_extraction: "qwen2.5:7b", embedding: "bge-m3" })).toBe("qwen2.5:7b · bge-m3");
    expect(modelIds(null)).toBe("");
  });

  it("titles the integrity question by its reason, in every locale", () => {
    const titles = (["settings", "corpus", "cache", null] as const).map((reason) => questionTitle({ confirmation: "integrity", confirmation_reason: reason }));
    expect(titles).toEqual(["ingest.question.integritySettings", "ingest.question.integrityCorpus", "ingest.question.integrityCache", "ingest.question.integrity"]);
    expect(questionTitle({ confirmation: "reset", confirmation_reason: null })).toBe("ingest.question.reset");
    for (const locale of ["en", "ko", "ja", "zh", "de"] as const) {
      const shown = titles.map((key) => translate(locale, key));
      expect(new Set(shown).size, locale).toBe(titles.length);
      for (const [i, text] of shown.entries()) expect(text, locale).not.toBe(titles[i]);
    }
    expect(translate("en", titles[0] ?? "")).toBe("Loading settings changed since its last run");
  });

  it("offers to resume a run stopped at its budget, in the page's language", () => {
    // A run stopped at processing.max_run_* exits 1 (failed) with the
    // limit_exceeded class: its finished stages are kept, so running it
    // again resumes it.
    const job = { kind: "ingest", status: "failed", result: { error_class: "limit_exceeded" } } as unknown as JobRecord;
    let resumed = 0;
    const { rerender } = render(
      <I18nProvider initial="ko">
        <BudgetNotice job={job} disabled={false} onResume={() => (resumed += 1)} />
      </I18nProvider>,
    );
    expect(screen.getByText(translate("ko", "ingest.budget.title"))).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: translate("ko", "ingest.budget.resume") }));
    expect(resumed).toBe(1);
    for (const locale of ["en", "ko", "ja", "zh", "de", "es", "fr", "it", "pt", "ru"] as const) {
      for (const key of ["ingest.budget.title", "ingest.budget.help", "ingest.budget.resume"]) {
        expect(translate(locale, key), `${locale} ${key}`).not.toBe(locale === "en" ? key : translate("en", key));
      }
    }
    // Another failure, or a run that ended otherwise, offers nothing.
    for (const other of [{ kind: "ingest", status: "failed", result: { error_class: "failure" } }, { kind: "ingest", status: "succeeded", result: { error_class: "limit_exceeded" } }]) {
      rerender(
        <I18nProvider initial="ko">
          <BudgetNotice job={other as unknown as JobRecord} disabled={false} onResume={() => undefined} />
        </I18nProvider>,
      );
      expect(screen.queryByText(translate("ko", "ingest.budget.title"))).not.toBeInTheDocument();
    }
  });

  it("says a budget stop once and counts its model calls from its stages", () => {
    // Regression: the generic "The run failed" notice stood
    // above the budget notice, and the calls read "-" (a stopped run's
    // status has no token_usage).
    const stopped = {
      kind: "ingest",
      status: "failed",
      result: { error_class: "limit_exceeded", status: "failed" },
      progress: {
        done: 2,
        total: 5,
        stages: [
          { name: "graph_extraction", status: "stopped", llm_calls: 4 },
          { name: "text_chunking", status: "restored", llm_calls: 9 },
          { name: "document_parsing", status: "completed", llm_calls: null },
        ],
      },
    } as unknown as JobRecord;
    expect(isBudgetStop(stopped)).toBe(true);
    expect(isBudgetStop({ ...stopped, kind: "evaluate" } as JobRecord)).toBe(false);
    expect(isBudgetStop({ ...stopped, result: { error_class: "failure" } } as JobRecord)).toBe(false);
    // This run's calls: a restored stage's were an earlier run's.
    expect(runModelCalls(stopped)).toBe(4);
    const finished = { ...stopped, status: "succeeded", result: { token_usage: { llm_calls: 12 } } } as unknown as JobRecord;
    expect(runModelCalls(finished)).toBe(12);
  });

  it("puts a byte count in the plural", () => {
    const { number } = makeI18n("en", () => undefined);
    expect(formatBytes(180, number)).toBe("180 bytes");
    expect(formatBytes(2048, number)).toBe("2 kB");
  });
});

describe("EvidenceTrace details", () => {
  it("folds a source's ids and fused score under a toggle", () => {
    const source: Source = {
      rank: 1, kind: "entity", id: "0d4c-uuid", title: "Vendor Corp", score: 0.0164, excerpt: "It ships parts.", truncated: false, document_ids: [],
      file_name: null, chunk_id: null, text_unit_ids: ["t1", "t2"], source_kinds: [], iri: null, provenance: null, marker: null,
    };
    render(
      <I18nProvider initial="en">
        <EvidenceTrace sources={[source]} question="Vendor" />
      </I18nProvider>,
    );
    fireEvent.click(screen.getByText("Vendor Corp").closest("button") as HTMLElement);
    const details = screen.getByText("Ids and score").closest("details") as HTMLDetailsElement;
    expect(details.open).toBe(false);
    expect(details).toContainElement(screen.getByText("0d4c-uuid"));
    expect(details).toContainElement(screen.getByText("2 passages"));
  });
});

describe("contentLang", () => {
  it("marks content whose script is not the page's", () => {
    expect(contentLang("케스트럴 창고까지 운송", "en")).toBe("ko");
    expect(contentLang("ケストレル倉庫", "ko")).toBe("ja");
    expect(contentLang("北京仓库", "ko")).toBe("zh");
    // Han alone on a Japanese page may be a Japanese name.
    expect(contentLang("東京倉庫", "ja")).toBeUndefined();
    expect(contentLang("케스트럴 창고", "ko")).toBeUndefined();
    expect(contentLang("Kestrel Depot", "ko")).toBeUndefined();
    expect(contentLang(null, "en")).toBeUndefined();
  });

  it("follows the dominant script, not one quoted name", () => {
    expect(contentLang("Umbra Freight carries the lidar units to Kestrel Depot (케스트럴 창고) within 10 business days.", "en")).toBeUndefined();
    expect(contentLang("The supplier is Globex Sensors (グローベックス・センサーズ), which warrants each unit.", "en")).toBeUndefined();
    expect(contentLang("Umbra Freight가 라이다 장치를 케스트럴 창고까지 운송합니다.", "en")).toBe("ko");
  });

  it("weighs words, not letters: a CJK sentence quoting English names is marked", () => {
    // Counted letter for letter, the quoted names outnumber the sentence.
    expect(contentLang("Umbra Freight는 10영업일 이내에 Kestrel Depot로 lidar unit을 배송합니다.", "en")).toBe("ko");
    expect(contentLang("Globex SensorsはOrion Labsにlidar unitを供給します。", "en")).toBe("ja");
    // A name the particle is written onto takes part in the CJK sentence.
    expect(contentLang("Acme Robotics와 Orion Labs가 맺은 supply agreement의 penalty clause는 무엇인가요?", "ja")).toBe("ko");
    expect(contentLang("Acme Robotics와 Orion Labs가 맺은 supply agreement의 penalty clause는 무엇인가요?", "ko")).toBeUndefined();
    // A tie goes to the CJK script, as in the backend.
    expect(contentLang("Kestrel 창고", "en")).toBe("ko");
    // Spaced English quoting a CJK name stays the page's.
    expect(contentLang("Ask Kestrel Depot (케스트럴 창고) about the 物流 schedule of Umbra Freight.", "en")).toBeUndefined();
  });
});

describe("the top bar's steps", () => {
  it("takes the first step that fits, then folds", () => {
    // Widths the row needs in full, without the tagline, without the labels.
    const needed = [1520, 1300, 1230];
    expect(fitting(needed, 1600)).toBe(0);
    expect(fitting(needed, 1440)).toBe(1);
    expect(fitting(needed, 1250)).toBe(2);
    expect(fitting(needed, 1000)).toBe(NAV_FOLDED);
    expect(fitting([], 1000)).toBe(NAV_FOLDED);
  });
});

describe("a query's limits, a run's budget and removed keys", () => {
  const en = makeI18n("en", () => undefined).t;
  const ko = makeI18n("ko", () => undefined).t;

  it("words a step the limits skipped apart from a failed one", () => {
    const skipped = { step: "translation", reason: "query_limit: searched untranslated", error_type: "OptionalCallSkipped" };
    const structured = { step: "structured_query", reason: "query_limit", error_type: "UsageLimitExceededError" };
    const failed = { step: "retrieval", reason: "vector", error_type: "ConnectionError" };
    expect([skipped, structured, failed].map(degradedKind)).toEqual(["query_limit", "query_limit", "failed"]);
    // A reason that only starts with the word is no limit skip.
    expect(degradedKind({ ...failed, reason: "query_limits_unread" })).toBe("failed");
    expect(partialHelp([skipped], en)).toBe("Some steps were skipped to stay within the query's limits: query translation. It may miss what they would have found.");
    expect(partialHelp([skipped], en)).not.toContain("failed");
    const both = partialHelp([failed, skipped, structured], en);
    expect(both).toMatch(/^The answer was given without some steps that failed: store search\. .* Some steps were skipped to stay within the query's limits: query translation, /);
    for (const text of [partialHelp([skipped], ko), partialHelp([failed], ko)]) expect(text).not.toMatch(/ask\./);
    // Japanese and Chinese set a sentence off by its "。", with no space
    // after it (rv35).
    for (const locale of ["ja", "zh"] as const) {
      const text = partialHelp([failed, skipped], makeI18n(locale, () => undefined).t);
      expect(text, locale).toMatch(/。\S/);
      expect(text, locale).not.toMatch(/。 /);
    }
  });

  it("sets a failure's trace id and a metric's direction off as the language does (rv36)", () => {
    expect(failureHelp(en, { trace_id: "ab12" })).toBe(`${translate("en", "error.failure")} Trace id: ab12.`);
    for (const locale of ["ja", "zh"] as const) {
      const t = makeI18n(locale, () => undefined).t;
      expect(failureHelp(t, { trace_id: "ab12" }), locale).toMatch(/。\S/);
      const { container, unmount } = render(
        <I18nProvider initial={locale}>
          <MetricName metric="retrieval/mrr" />
        </I18nProvider>,
      );
      const title = (container.querySelector(".metric-name") as HTMLElement).title;
      expect(title, locale).toBe(`${translate(locale, "metric.mrr")}${translate(locale, "evaluate.higherBetter")}`);
      expect(title, locale).not.toMatch(/。 |。\./);
      unmount();
    }
  });

  it("says the limits, not the filters, left auto one strategy", () => {
    const routing = { decided_by: "only_candidate" as const, candidates: ["local"], over_limits: ["mix", "global"] };
    expect(routingNote(routing, "local", en)).toBe("Auto used local: the query's limits leave no room for the other strategies (mix, global).");
    expect(routingNote({ ...routing, over_limits: undefined }, "local", en)).toContain("only strategy that applies these filters");
    // The router still picked among the candidates the limits left, and the
    // note names those the limits left out (rv35).
    const routed = { ...routing, decided_by: "router" as const, candidates: ["local", "drift"] };
    expect(routingNote(routed, "local", en)).toBe(
      "Auto chose local: the router picked it from local, drift. The query's limits left out mix, global.",
    );
    expect(routingNote({ ...routed, decided_by: "fallback" }, "local", en)).toContain("left out mix, global");
    expect(routingNote({ ...routed, over_limits: [] }, "local", en)).toBe("Auto chose local: the router picked it from local, drift.");
    for (const t of [en, ko]) {
      for (const note of [routingNote(routing, "local", t), routingNote(routed, "local", t)]) {
        expect(note).toContain("mix, global");
        expect(note).not.toMatch(/ask\./);
      }
    }
    for (const locale of ["ja", "zh"] as const) {
      const note = routingNote(routed, "local", makeI18n(locale, () => undefined).t);
      expect(note, locale).toMatch(/。\S/);
      expect(note, locale).not.toMatch(/。 /);
    }
    // And so does the strategy's help after the note (rv36).
    for (const [locale, gap] of [["ja", /外れました。特定/], ["en", /global\. \S/]] as const) {
      const { container, unmount } = render(
        <I18nProvider initial={locale}>
          <RouteNote routing={routed} strategy="local" />
        </I18nProvider>,
      );
      const text = container.textContent ?? "";
      expect(text, locale).toMatch(gap);
      unmount();
    }
  });

  it("names the declines the limits and a namespace without reports cause", () => {
    for (const reason of ["query_limit", "no_reports", "no_relevant_report"]) {
      for (const t of [en, ko]) expect(t(`ask.abstention.${reason}`)).not.toBe(`ask.abstention.${reason}`);
    }
  });

  it("does not tell a namespace built with GraphRAG that ingesting with it gives reports", () => {
    // A corpus too small for communities holds none after a GraphRAG run.
    const small = {
      en: /if the index was built without .*too small/,
      ko: /방법론 없이 만든 인덱스라면.*작은 코퍼스/,
      ja: /使わずに作成したインデックスなら.*小さいコーパス/,
      zh: /没有使用 GraphRAG.*太小/,
      de: /falls der Index ohne sie.*zu klein/,
      fr: /si l’index a été construit sans.*trop petit/,
      es: /si el índice se construyó sin.*demasiado pequeño/,
      it: /se l’indice è stato costruito senza.*troppo piccolo/,
      pt: /se o índice foi construído sem.*pequeno demais/,
      ru: /если индекс построен без.*слишком мал/,
    } as const;
    expect(Object.keys(small).sort()).toEqual(Object.keys(LOCALES).sort());
    for (const [locale, says] of Object.entries(small)) {
      expect(makeI18n(locale as Locale, () => undefined).t("ask.abstention.no_reports"), locale).toMatch(says);
    }
  });

  it("marks a budget stop as a warning in the run lists, not a red failure", () => {
    const stop = { kind: "ingest", status: "failed", result: { error_class: "limit_exceeded" } } as const;
    const { rerender } = render(
      <I18nProvider initial="en">
        <JobStatusBadge job={stop} />
      </I18nProvider>,
    );
    expect(screen.getByText("Stopped at budget")).toHaveClass("badge-warn");
    // A dashboard row carries the error class beside its status.
    rerender(
      <I18nProvider initial="en">
        <JobStatusBadge job={{ kind: "ingest", status: "failed", error_class: "limit_exceeded" }} />
      </I18nProvider>,
    );
    expect(screen.getByText("Stopped at budget")).toHaveClass("badge-warn");
    rerender(
      <I18nProvider initial="en">
        <JobStatusBadge job={{ ...stop, result: { error_class: "failure" } }} />
      </I18nProvider>,
    );
    expect(screen.getByText("Failed")).toHaveClass("badge-bad");
  });

  it("counts a budget stop's model calls from the usage its stop reports", () => {
    const stop = {
      kind: "ingest",
      status: "failed",
      result: { status: "failed", error_class: "limit_exceeded", token_usage: { llm_calls: 2, input_tokens: 1200, output_tokens: 80 } },
      progress: { done: 1, total: 5, stages: [{ name: "graph_extraction", status: "stopped", llm_calls: null }] },
      warnings: { count: 0, lines: [] },
    } as unknown as JobRecord;
    expect(runModelCalls(stop)).toBe(2);
    render(
      <I18nProvider initial="en">
        <IngestResult job={stop} />
      </I18nProvider>,
    );
    expect(screen.getByText("2")).toBeInTheDocument();
    expect(screen.getByText(/1,200/)).toBeInTheDocument();
  });

  it("shows an ingestion's USD when its models are priced, and no row when not (rv42)", () => {
    const job = (cost?: number) =>
      ({
        id: "j",
        kind: "ingest",
        status: "succeeded",
        result: { status: "succeeded", token_usage: { llm_calls: 2, input_tokens: 1200, output_tokens: 80 } },
        ...(cost === undefined ? {} : { cost_usd: cost }),
        warnings: { count: 0, lines: [] },
      }) as unknown as JobRecord;
    const priced = render(
      <I18nProvider initial="en">
        <IngestResult job={job(0.0057)} />
      </I18nProvider>,
    );
    expect(screen.getByText("Cost")).toBeInTheDocument();
    expect(priced.container.textContent).toContain("$0.0057");
    priced.unmount();
    render(
      <I18nProvider initial="en">
        <IngestResult job={job()} />
      </I18nProvider>,
    );
    expect(screen.queryByText("Cost")).not.toBeInTheDocument();
  });

  it("lists the removed keys a config sets, in the page's language", () => {
    const preview = {
      removed_keys: [
        { key: "fixing", reason: "output fixing is always on (the default before); models.roles.fixing picks its model", reason_id: "fixing", message: "Config key fixing is removed and ignored" },
        { key: "search.future", reason: "a reason this page does not know", reason_id: "search.future", message: "Config key search.future is removed and ignored" },
      ],
    };
    const { rerender, container } = render(
      <I18nProvider initial="ko">
        <RemovedKeys preview={preview} />
      </I18nProvider>,
    );
    expect(screen.getByText("제거된 키")).toBeInTheDocument();
    // The reason is in the page's language (rv48); one the page does not
    // know is the server's English, marked as such.
    expect(screen.getByText("출력 보정은 언제나 켜져 있습니다(이전 기본값). models.roles.fixing이 그 모델을 고릅니다")).not.toHaveAttribute("lang");
    expect(screen.getByText("a reason this page does not know")).toHaveAttribute("lang", "en");
    rerender(
      <I18nProvider initial="en">
        <RemovedKeys preview={{ removed_keys: [] }} />
      </I18nProvider>,
    );
    expect(container.textContent).toBe("");
  });
});

describe("the Settings page on load", () => {
  afterEach(() => vi.unstubAllGlobals());

  const schema = {
    type: "object",
    properties: {
      retry: { type: "object", properties: { model_server: { type: "object", properties: { max_attempts: { type: "integer", default: 5, description: "Attempts" } } } } },
      models: { type: "object", properties: { prices: { type: "object", additionalProperties: { type: "object" }, description: "Prices" } } },
    },
  };
  const removed = { key: "fixing", reason: "output fixing is always on", reason_id: "fixing", message: "Config key fixing is removed and ignored" };
  const view = (keys: (typeof removed)[], effective: unknown, load_error: string | null = null) => ({
    path: "c.yaml",
    writable: true,
    sha: "s",
    text: "fixing: {}\n",
    data: { fixing: {} },
    secrets_in_file: [],
    parse_error: null,
    load_error,
    effective,
    methodologies: [],
    tracing_environment: {},
    otel_installed: false,
    removed_keys: keys,
  });
  const serve = (config: unknown) =>
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => new Response(JSON.stringify(String(url).includes("config/schema") ? schema : config), { status: 200 })),
    );

  it("names the removed keys the file sets, without a review", async () => {
    serve(view([removed], { retry: { model_server: { max_attempts: 5 } } }));
    const { container } = render(
      <I18nProvider initial="en">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    expect(await screen.findByText("Removed keys")).toBeInTheDocument();
    expect(container.textContent).toContain("fixing is removed and ignored:");
  });

  it("shows the load error of a renamed key, which names the key to set", async () => {
    const error = "Unknown config keys: 'evaluation.prices' (in 'c.yaml') (renamed: set models.prices)";
    serve(view([], null, error));
    render(
      <I18nProvider initial="ko">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    expect(await screen.findByText(error)).toBeInTheDocument();
  });

  it("says where a file is not valid YAML, and not that it holds secrets", async () => {
    const error = 'not valid YAML: mapping values are not allowed here in "<file>", line 6, column 9';
    serve({ ...view([], null), text: null, parse_error: error });
    render(
      <I18nProvider initial="en">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    expect(await screen.findByText(error)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "YAML" }));
    expect(screen.queryByText(/holds secrets/)).not.toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "YAML" })).not.toBeInTheDocument();
  });

  /** The server: the view, and a preview that records each request. */
  const serveReview = (config: unknown, preview: unknown) => {
    const sent: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        const u = String(url);
        if (u.includes("config/preview")) {
          sent.push(JSON.parse(String(init?.body)));
          return new Response(JSON.stringify(preview), { status: 200 });
        }
        return new Response(JSON.stringify(u.includes("config/schema") ? schema : config), { status: 200 });
      }),
    );
    return sent;
  };
  const validPreview = (text: string) => ({ text, diff: "-a\n+b\n", changed: true, comments_dropped: false, valid: true, errors: [], warnings: [], unknown_keys: [], removed_keys: [], endpoint_changes: [], directory_changes: [] });

  it("offers the default only on a field the file sets", async () => {
    const config = { ...view([], { retry: { model_server: { max_attempts: 2 } } }), data: { retry: { model_server: { max_attempts: 2 } } } };
    const sent = serveReview(config, validPreview("{}\n"));
    render(
      <I18nProvider initial="en">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    fireEvent.change(await screen.findByRole("searchbox"), { target: { value: "models.prices" } });
    expect(await screen.findByText(/^default/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Use the default" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "retry.model_server.max_attempts" } });
    await screen.findByDisplayValue("2");
    fireEvent.click(screen.getByRole("button", { name: "Use the default" }));
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    expect(await screen.findByRole("button", { name: /Save/ })).toBeEnabled();
    expect(sent).toEqual([{ changes: [{ path: "retry.model_server.max_attempts", unset: true }] }]);
  });

  it("removes a removed key from its notice, then reviews it", async () => {
    const sent = serveReview(view([removed], { retry: { model_server: { max_attempts: 5 } } }), validPreview("{}\n"));
    render(
      <I18nProvider initial="en">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    const remove = await screen.findByRole("button", { name: "Remove fixing" });
    expect(remove).toHaveTextContent("Remove");
    fireEvent.click(remove);
    // Pending, listed as removed (not reset to its default): no second Remove.
    expect(screen.queryByRole("button", { name: /^Remove fixing/ })).not.toBeInTheDocument();
    expect(screen.getByText("fixing").nextSibling).toHaveTextContent("Remove");
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    expect(await screen.findByRole("button", { name: /Save/ })).toBeEnabled();
    expect(sent).toEqual([{ changes: [{ path: "fixing", unset: true }] }]);
  });

  it("says a variable that only fills an unset key applies while the file leaves it unset (rv44)", async () => {
    const config = { ...view([], { retry: { model_server: { max_attempts: 2 } } }), text: "", data: {}, environment_keys: { "retry.model_server.max_attempts": "AWS_FALLBACK" }, environment_fallbacks: ["AWS_FALLBACK"] };
    serveReview(config, validPreview(""));
    render(
      <I18nProvider initial="en">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    fireEvent.change(await screen.findByRole("searchbox"), { target: { value: "retry.model_server.max_attempts" } });
    expect(await screen.findByText(/set by AWS_FALLBACK \(environment variable, while the file leaves this key unset\)/)).toBeInTheDocument();
    expect(screen.queryByText(/wins over the file/)).not.toBeInTheDocument();
  });

  it("names the environment variable that sets a field, and warns an edit of it has no effect (rv43)", async () => {
    const config = { ...view([], { retry: { model_server: { max_attempts: 2 } } }), text: "", data: {}, environment_keys: { "retry.model_server.max_attempts": "UKR__RETRY__MODEL_SERVER__MAX_ATTEMPTS" } };
    serveReview(config, { ...validPreview("retry:\n  model_server:\n    max_attempts: 4\n"), environment_overrides: [{ path: "retry.model_server.max_attempts", variable: "UKR__RETRY__MODEL_SERVER__MAX_ATTEMPTS" }] });
    render(
      <I18nProvider initial="en">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    fireEvent.change(await screen.findByRole("searchbox"), { target: { value: "retry.model_server.max_attempts" } });
    expect(await screen.findByText(/set by UKR__RETRY__MODEL_SERVER__MAX_ATTEMPTS \(environment variable, wins over the file\)/)).toBeInTheDocument();
    const input = screen.getByDisplayValue("2");
    fireEvent.change(input, { target: { value: "4" } });
    fireEvent.blur(input);
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    expect(await screen.findByText("Set by an environment variable")).toBeInTheDocument();
    expect(screen.getByText("retry.model_server.max_attempts (UKR__RETRY__MODEL_SERVER__MAX_ATTEMPTS)")).toBeInTheDocument();
  });

  it("says removing a key a fallback variable fills takes effect, not that it has none (rv48)", async () => {
    const config = { ...view([], { retry: { model_server: { max_attempts: 2 } } }), text: "", data: {} };
    serveReview(config, { ...validPreview("retry:\n  model_server:\n    max_attempts: 4\n"), environment_fills: [{ path: "aws.region_name", variable: "AWS_REGION" }] });
    render(
      <I18nProvider initial="en">
        <SettingsPage onSaved={() => undefined} />
      </I18nProvider>,
    );
    fireEvent.change(await screen.findByRole("searchbox"), { target: { value: "retry.model_server.max_attempts" } });
    const input = await screen.findByDisplayValue("2");
    fireEvent.change(input, { target: { value: "4" } });
    fireEvent.blur(input);
    fireEvent.click(screen.getByRole("button", { name: "Review changes" }));
    expect(await screen.findByText("Filled by an environment variable")).toBeInTheDocument();
    expect(screen.getByText("aws.region_name (AWS_REGION)")).toBeInTheDocument();
    expect(screen.queryByText(/has no effect/)).not.toBeInTheDocument();
  });
});
