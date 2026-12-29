// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { useState } from "react";
import { Bars } from "../components/charts";
import { Empty, ErrorText, JobStatusBadge, Loading, Notice, PageHead, Sheet } from "../components/ui";
import { joinList, useI18n } from "../i18n/i18n";
import { get, send } from "../lib/api";
import { navigate } from "../lib/router";
import type { JobRecord } from "../lib/types";
import { useApi } from "../lib/useApi";

interface Counts {
  llm_calls: number;
  input_tokens: number;
  output_tokens: number;
  cache_hits: number;
  failed_calls: number;
  rerank_calls: number;
  /** The embedding model's requests and their input tokens (absent from an older server). */
  embedding_calls?: number;
  embedding_input_tokens?: number;
}

/** A usage row's requests of every kind (language, rerank and embedding
 * models'), and its input tokens (the embedding requests' too): the
 * embedding model's row counts its own. */
export function rowRequests(r: Counts): { calls: number; inputTokens: number } {
  return {
    calls: r.llm_calls + (r.rerank_calls ?? 0) + (r.embedding_calls ?? 0),
    inputTokens: r.input_tokens + (r.embedding_input_tokens ?? 0),
  };
}

interface Dashboard {
  totals: {
    queries: number;
    answered: number;
    /** Declines, those at a query limit apart (``limited``). */
    abstained: number;
    decline_rate: number | null;
    /** Declines at a query limit: counted apart, out of the decline rate. */
    limited?: number;
    errors: number;
    refused: number;
    /** Stopped by the guardrail, the question or its answer: out of the
     * decline rate. */
    blocked?: number;
    /** Left before their answer: their spend counts, not their times. */
    cancelled?: number;
    /** Answered (or declined) after a step failed: partial answers,
     * counted as answered (or declined) too, not as errors. */
    partial?: number;
    latency_p50: number | null;
    latency_p95: number | null;
    cost_usd: number | null;
    priced_queries: number;
  };
  strategies: {
    strategy: string;
    queries: number;
    /** Declines, those at a query limit apart (``limited``). */
    abstained: number;
    limited?: number;
    errors: number;
    blocked?: number;
    cancelled?: number;
    partial?: number;
    latency_p50: number | null;
    latency_p95: number | null;
    /** Of the questions served (a cancelled one's spend is in the totals);
     * null when none was. */
    tokens_per_query: number | null;
    cost_usd: number | null;
    cost_per_query: number | null;
  }[];
  models: ({ model: string; cost_usd: number | null } & Counts)[];
  roles: ({ role: string } & Counts)[];
  timeline: { day: string; queries: number; cost_usd: number; latency_p50: number | null }[];
  jobs: { id: string; kind: JobRecord["kind"]; status: JobRecord["status"]; error_class?: string | null; created: number; duration_seconds: number | null; llm_calls: number | null; tokens: number | null; cost_usd: number | null }[];
  unpriced_models: string[];
  prices_configured: boolean;
}

const RANGES = [1, 7, 30, 365];

export function DashboardPage() {
  const { t, number, usd, seconds, percent, date } = useI18n();
  const [days, setDays] = useState(30);
  const data = useApi(() => get<Dashboard>("dashboard", { days }), [days]);
  const d = data.data;

  return (
    <>
      <PageHead
        title={t("dashboard.title")}
        lede={t("dashboard.lede")}
        aside={
          <div className="chips" role="group" aria-label={t("dashboard.range")}>
            {RANGES.map((r) => (
              <button key={r} className="chip" aria-pressed={days === r} onClick={() => setDays(r)}>
                {t("dashboard.days", { count: r })}
              </button>
            ))}
          </div>
        }
      />
      <ErrorText error={data.error} />
      {/* A failed read says so above and is not still loading. */}
      {!d ? (
        data.loading ? (
          <Loading />
        ) : null
      ) : !d.totals.queries && !d.jobs.length ? (
        <Empty
          title={t("dashboard.emptyTitle")}
          action={
            <button className="button button-primary" onClick={() => navigate("ask")}>
              {t("dashboard.goAsk")}
            </button>
          }
        >
          {t("dashboard.empty")}
        </Empty>
      ) : (
        <div className="stack" style={{ gap: 20 }}>
          <div className="stat-row">
            <Stat label={t("dashboard.questions")} value={number(d.totals.queries)} />
            <Stat label={t("dashboard.latencyP50")} value={seconds(d.totals.latency_p50)} />
            <Stat label={t("dashboard.latencyP95")} value={seconds(d.totals.latency_p95)} />
            <Stat label={t("dashboard.declineRate")} value={percent(d.totals.decline_rate, 1)} />
            {d.totals.limited ? <Stat label={t("dashboard.limited")} value={number(d.totals.limited)} /> : null}
            <Stat label={t("dashboard.errors")} value={number(d.totals.errors)} />
            {d.totals.partial ? <Stat label={t("dashboard.partial")} value={number(d.totals.partial)} /> : null}
            <Stat label={t("dashboard.refused")} value={number(d.totals.refused)} />
            {d.totals.blocked ? <Stat label={t("dashboard.blocked")} value={number(d.totals.blocked)} /> : null}
            {d.totals.cancelled ? <Stat label={t("dashboard.cancelled")} value={number(d.totals.cancelled)} /> : null}
            <Stat label={t("dashboard.cost")} value={d.totals.cost_usd != null ? usd(d.totals.cost_usd) : "—"} />
          </div>
          {d.totals.refused ? <p className="field-help">{t("dashboard.questionsHint")}</p> : null}
          {d.totals.limited ? <p className="field-help">{t("dashboard.limitedHint")}</p> : null}
          {d.totals.partial ? <p className="field-help">{t("dashboard.partialHint")}</p> : null}
          {d.totals.blocked ? <p className="field-help">{t("dashboard.blockedHint")}</p> : null}
          {d.totals.cancelled ? <p className="field-help">{t("dashboard.cancelledHint")}</p> : null}
          {!d.prices_configured ? (
            <Notice title={t("dashboard.noPricesTitle")}>{t("dashboard.noPrices")}</Notice>
          ) : d.unpriced_models.length ? (
            <Notice tone="warn" title={t("dashboard.unpricedTitle")}>
              {t("dashboard.unpriced", { models: joinList(d.unpriced_models, t) })}
            </Notice>
          ) : null}
          {d.totals.queries ? (
            <>
              <div className="grid-cols">
                <Sheet title={t("dashboard.perDay")}>
                  <Bars data={d.timeline.map((r) => ({ key: r.day, value: r.queries }))} format={(v) => number(v)} label={t("dashboard.perDay")} openAtEnd />
                </Sheet>
                <Sheet title={t("dashboard.latencyPerDay")}>
                  <Bars data={d.timeline.map((r) => ({ key: r.day, value: r.latency_p50 ?? 0 }))} format={(v) => seconds(v)} label={t("dashboard.latencyPerDay")} openAtEnd />
                </Sheet>
              </div>
              <Sheet title={t("dashboard.byStrategy")} pad={false}>
                <div className="table-wrap" tabIndex={0}>
                  <table className="table">
                    <thead>
                      <tr>
                        <th>{t("evaluate.strategy")}</th>
                        <th className="num">{t("dashboard.questions")}</th>
                        <th className="num">{t("dashboard.latencyP50")}</th>
                        <th className="num">{t("dashboard.latencyP95")}</th>
                        <th className="num">{t("dashboard.tokensPerQuestion")}</th>
                        <th className="num">{t("dashboard.costPerQuestion")}</th>
                        <th className="num">{t("dashboard.declined")}</th>
                        {d.totals.limited ? <th className="num">{t("dashboard.limited")}</th> : null}
                        <th className="num">{t("dashboard.errors")}</th>
                        {d.totals.partial ? <th className="num">{t("dashboard.partial")}</th> : null}
                        {d.totals.blocked ? <th className="num">{t("dashboard.blocked")}</th> : null}
                        {d.totals.cancelled ? <th className="num">{t("dashboard.cancelled")}</th> : null}
                      </tr>
                    </thead>
                    <tbody>
                      {d.strategies.map((s) => (
                        <tr key={s.strategy}>
                          <td className="mono">{s.strategy}</td>
                          <td className="num">{number(s.queries)}</td>
                          <td className="num">{seconds(s.latency_p50)}</td>
                          <td className="num">{seconds(s.latency_p95)}</td>
                          <td className="num">{number(s.tokens_per_query, { maximumFractionDigits: 0 })}</td>
                          <td className="num">{s.cost_per_query != null ? usd(s.cost_per_query) : "—"}</td>
                          <td className="num">{number(s.abstained)}</td>
                          {d.totals.limited ? <td className="num">{number(s.limited ?? 0)}</td> : null}
                          <td className="num">{number(s.errors)}</td>
                          {d.totals.partial ? <td className="num">{number(s.partial ?? 0)}</td> : null}
                          {d.totals.blocked ? <td className="num">{number(s.blocked ?? 0)}</td> : null}
                          {d.totals.cancelled ? <td className="num">{number(s.cancelled ?? 0)}</td> : null}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Sheet>
              <div className="grid-cols">
                <UsageTable title={t("dashboard.byModel")} rows={d.models.map((m) => ({ name: m.model, ...m }))} showCost />
                <UsageTable title={t("dashboard.byRole")} rows={d.roles.map((r) => ({ name: r.role, cost_usd: null, ...r }))} />
              </div>
            </>
          ) : null}
          <Sheet title={t("dashboard.jobs")} pad={false}>
            {d.jobs.length ? (
              <div className="table-wrap" tabIndex={0}>
                <table className="table">
                  <thead>
                    <tr>
                      <th>{t("job.started")}</th>
                      <th>{t("dashboard.kind")}</th>
                      <th>{t("job.statusLabel")}</th>
                      <th className="num">{t("dashboard.duration")}</th>
                      <th className="num">{t("dashboard.calls")}</th>
                      <th className="num">{t("dashboard.tokens")}</th>
                      <th className="num">{t("dashboard.cost")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {d.jobs.map((j) => (
                      <tr key={j.id}>
                        <td>{date(j.created)}</td>
                        <td>{t(`dashboard.kind.${j.kind}`)}</td>
                        <td>
                          <JobStatusBadge job={j} />
                        </td>
                        <td className="num">{seconds(j.duration_seconds)}</td>
                        <td className="num">{number(j.llm_calls)}</td>
                        <td className="num">{number(j.tokens)}</td>
                        <td className="num">{j.cost_usd != null ? usd(j.cost_usd) : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="muted" style={{ padding: "0 20px" }}>
                {t("dashboard.noJobs")}
              </p>
            )}
          </Sheet>
          <div>
            <button
              className="button button-small button-danger"
              onClick={async () => {
                if (!window.confirm(t("dashboard.clearConfirm"))) return;
                await send("history", undefined, "DELETE");
                await data.reload();
              }}
            >
              {t("dashboard.clear")}
            </button>
            <span className="field-help" style={{ marginLeft: 12 }}>
              {t("dashboard.clearHelp")}
            </span>
          </div>
        </div>
      )}
    </>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
    </div>
  );
}

function UsageTable({ title, rows, showCost = false }: { title: string; rows: ({ name: string; cost_usd: number | null } & Counts)[]; showCost?: boolean }) {
  const { t, number, usd } = useI18n();
  return (
    <Sheet title={title} pad={false}>
      <div className="table-wrap" tabIndex={0}>
        <table className="table">
          <thead>
            <tr>
              <th>{t("dashboard.name")}</th>
              <th className="num">{t("dashboard.calls")}</th>
              <th className="num">{t("dashboard.inputTokens")}</th>
              <th className="num">{t("dashboard.outputTokens")}</th>
              <th className="num">{t("dashboard.cacheHits")}</th>
              {showCost ? <th className="num">{t("dashboard.cost")}</th> : null}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name}>
                <td className="mono">{r.name}</td>
                <td className="num">{number(rowRequests(r).calls)}</td>
                <td className="num">{number(rowRequests(r).inputTokens)}</td>
                <td className="num">{number(r.output_tokens)}</td>
                <td className="num">{number(r.cache_hits)}</td>
                {showCost ? <td className="num">{r.cost_usd != null ? usd(r.cost_usd) : "—"}</td> : null}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Sheet>
  );
}
