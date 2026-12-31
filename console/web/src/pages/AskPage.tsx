// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { Fragment, memo, useCallback, useEffect, useRef, useState } from "react";
import { AnswerText, CitationList } from "../components/AnswerText";
import { EvidenceTrace } from "../components/EvidenceTrace";
import { StrategyPicker } from "../components/StrategyPicker";
import { Notice, PageHead, Sheet } from "../components/ui";
import { joinList, joinSentences, useI18n, type I18n } from "../i18n/i18n";
import { errorMessage, failureHelp, get, stream } from "../lib/api";
import { navigate } from "../lib/router";
import { useTrail } from "../lib/trail";
import type { AskEvent, AskResult, Citation, Degradation, NamespaceHeld, ProcessedQuery, Source, Status, StrategyInfo } from "../lib/types";
import { useApi } from "../lib/useApi";
import { usePublishedHeight } from "../lib/usePublishedHeight";
import { contentLang } from "../lib/contentLang";

interface Turn {
  id: number;
  question: string;
  requested: string;
  text: string;
  status: "streaming" | "done" | "error" | "stopped";
  result?: AskResult;
  /** What failed: its kind, and either the server's own message or what the
   * page says of it at render time (``cause``: an error it caught;
   * ``incomplete``; a ``failure``, by the turn's ids), so a switch of the
   * page's language says it in the new one. */
  error?: { kind: string; message?: string; cause?: unknown };
  traceUrl?: string | null;
  /** The ids the server logs and traces the question by (its start event's;
   * an error event's when it names them). */
  queryId?: string;
  traceId?: string | null;
}

type Translate = (key: string, vars?: Record<string, string | number>) => string;

/** What the page says of a turn's failure, in its language now: a failure
 * inside the server by the ids its log lines carry, an error the page caught
 * as :func:`errorMessage` says it, and a stream that ended without an answer;
 * any other kind with the server's own message. */
export function turnErrorText(t: Translate, turn: Pick<Turn, "error" | "queryId" | "traceId">): string {
  const error = turn.error;
  if (!error) return "";
  if (error.cause !== undefined) return errorMessage(t, error.cause);
  if (error.kind === "incomplete") return t("ask.incomplete");
  if (error.kind === "shutdown") return t("ask.shutdown");
  if (error.kind === "failure") return failureHelp(t, { query_id: turn.queryId, trace_id: turn.traceId });
  return error.message ?? "";
}

// The earlier turns a follow-up sends (the chain bounds them further by
// memory.max_messages_per_conversation and memory.max_history_tokens).
const HISTORY_TURNS = 25;

/** The conversation a follow-up carries (`RAGInput.history`): each earlier
 * question and its final answer, oldest first. A turn without an answer
 * (failed, stopped, blocked) is left out: it is no history. */
export function conversationHistory(turns: { question: string; result?: AskResult; status: string }[]): { role: "user" | "assistant"; content: string }[] {
  return turns
    .filter((turn) => turn.status === "done" && turn.result && !turn.result.blocked && !turn.result.error)
    .slice(-HISTORY_TURNS)
    .flatMap((turn) => [
      { role: "user" as const, content: turn.question },
      { role: "assistant" as const, content: turn.result?.answer ?? "" },
    ]);
}

/** The filter box as the question sends it: the text as typed, which the
 * server reads as `run-rag --filters` reads its pairs (each line one
 * `key: value`, a value kept a string the query types by its field; a
 * malformed or repeated line refuses the question); null when blank. */
export function filterText(text: string): string | null {
  return text.trim() ? text : null;
}

/** Where "Show in the graph" opens the Graph page: on the source's entity,
 * edge or community, in the graph of the namespace the answer searched. */
export function graphParams(source: Source, namespace: string | null | undefined): Record<string, string> {
  const params: Record<string, string> = {};
  if (namespace) params.namespace = namespace;
  if (source.kind === "community" && source.community_id) params.community = source.community_id;
  else if (source.kind === "relationship" && source.node_ids?.[0]) {
    params.focus = source.node_ids[0];
    if (source.node_ids[1]) params.edge = source.node_ids[1];
  } else if (source.kind === "query_result") {
    // The graph query's first returned entity.
    if (source.node_ids?.[0]) params.focus = source.node_ids[0];
  } else if (source.id) params.focus = source.id;
  return params;
}

/** The search type a question sends: the one picked, else none, so the
 * server searches with search.search_type (`configured`, what the picker
 * shows until one is picked). */
export function searchTypeOf(picked: string | null, configured: string | null | undefined): { value: string; sent: string | null } {
  return { value: picked ?? configured ?? "hybrid", sent: picked };
}

export function AskPage({ status, namespace }: { status: Status | null; namespace?: string | null }) {
  const { t } = useI18n();
  const { setTrail } = useTrail();
  // The namespace the header picked (undefined: the config's).
  const asked = namespace ?? undefined;
  const strategies = useApi(() => get<{ strategies: StrategyInfo[] }>("strategies", { namespace: asked }), [status?.config_path, asked]);
  // Whether the namespace holds anything yet (read again after an ingestion).
  const ingested = (status?.jobs ?? []).filter((j) => j.kind === "ingest" && j.status === "succeeded").length;
  const held = useApi(() => get<NamespaceHeld>("namespace/methodologies", { namespace: asked }).catch(() => null), [status?.config_path, ingested, asked]);
  // Nothing ingested: a question would be refused. (A namespace indexed
  // before build records were written has none, yet answers.)
  const empty = held.data ? !held.data.indexed : false;
  const maxTopK = status?.max_top_k ?? 100;
  const [query, setQuery] = useState("");
  const [strategy, setStrategy] = useState("auto");
  const [followUp, setFollowUp] = useState(true);
  const [topK, setTopK] = useState(10);
  const [pickedSearchType, setSearchType] = useState<string | null>(null);
  const searchType = searchTypeOf(pickedSearchType, status?.search_type);
  const [filters, setFilters] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  // The source open in the trace (its rank), set by an answer's [n].
  const [openRank, setOpenRank] = useState<number | null>(null);
  // Another namespace picked: its conversation starts over (the question
  // being typed stays). Adjusted while rendering, as React advises for
  // state derived from a prop.
  const [conversationOf, setConversationOf] = useState(asked);
  if (conversationOf !== asked) {
    setConversationOf(asked);
    if (conversationOf !== undefined) {
      setTurns([]);
      setSelected(null);
      setOpenRank(null);
    }
  }
  const abort = useRef<AbortController | null>(null);
  // A conversation started over leaves no question running.
  useEffect(() => {
    if (!turns.length) abort.current?.abort();
  }, [turns.length]);
  const questionBox = useRef<HTMLTextAreaElement>(null);
  const counter = useRef(0);
  // The docked composer's height, as the page's bottom scroll padding: a
  // focused control (a suggested question, a citation) scrolls above the
  // dock instead of under it (WCAG 2.2 2.4.11 Focus Not Obscured).
  const dock = useRef<HTMLDivElement | null>(null);
  usePublishedHeight(dock, "--composer-dock-height");
  const busy = turns.some((turn) => turn.status === "streaming");

  const update = (id: number, change: (turn: Turn) => Turn) =>
    setTurns((all) => all.map((turn) => (turn.id === id ? change(turn) : turn)));

  async function ask(question: string) {
    const text = question.trim();
    if (!text || busy) return;
    counter.current += 1;
    const id = counter.current;
    const history = followUp ? conversationHistory(turns) : [];
    setTurns((all) => [...all, { id, question: text, requested: strategy, text: "", status: "streaming" }]);
    setSelected(id);
    setOpenRank(null);
    setQuery("");
    const controller = new AbortController();
    abort.current = controller;
    try {
      for await (const event of stream<AskEvent>(
        "ask",
        {
          query: text,
          search_strategy: strategy,
          search_type: searchType.sent,
          top_k: topK,
          namespace: asked ?? null,
          history: history.length ? history : null,
          filter_text: filterText(filters),
        },
        controller.signal,
      )) {
        if (event.kind === "start") update(id, (turn) => ({ ...turn, traceUrl: event.trace_url, queryId: event.query_id, traceId: event.trace_id }));
        else if (event.kind === "chunk") update(id, (turn) => ({ ...turn, text: turn.text + event.text }));
        else if (event.kind === "result") {
          update(id, (turn) => ({ ...turn, status: "done", result: event, text: event.answer }));
        } else if (event.kind === "error")
          update(id, (turn) => {
            const ids = { query_id: event.query_id ?? turn.queryId, trace_id: event.trace_id ?? turn.traceId };
            // A failure's detail stays in the server log: the page names
            // the ids to find it by, in its language (see turnErrorText).
            return { ...turn, status: "error", error: { kind: event.error_kind, message: event.message }, queryId: ids.query_id, traceId: ids.trace_id };
          });
      }
    } catch (e) {
      if (controller.signal.aborted) update(id, (turn) => ({ ...turn, status: "stopped" }));
      else update(id, (turn) => ({ ...turn, status: "error", error: { kind: "failure", cause: e } }));
    } finally {
      // A stream that ended with neither its result nor an error (the
      // server stopped) leaves no turn waiting.
      update(id, (turn) => (turn.status === "streaming" ? { ...turn, status: "error", error: { kind: "incomplete" } } : turn));
    }
  }

  const current = turns.find((turn) => turn.id === selected) ?? turns[turns.length - 1];
  const select = useCallback((id: number, rank: number | null = null) => {
    setSelected(id);
    setOpenRank(rank);
  }, []);
  const cited = new Set((current?.result?.citations ?? []).filter((c) => c.cited).map((c) => c.marker));
  const openInGraph = (source: Source) => {
    if (!current) return;
    setTrail({ question: current.question, source, sources: current.result?.sources ?? [] });
    navigate("graph", graphParams(source, current.result?.namespace));
  };

  return (
    <>
      <PageHead
        title={t("ask.title")}
        lede={t("ask.lede")}
        aside={
          turns.length ? (
            <button
              className="button button-small"
              onClick={() => {
                setTurns([]);
                setSelected(null);
                setOpenRank(null);
              }}
            >
              {t("ask.newConversation")}
            </button>
          ) : null
        }
      />
      <div className="grid-2">
        <div className="conversation">
          <div className="thread" aria-live="polite" aria-busy={busy}>
            {!turns.length ? (
              <div className="welcome">
                <svg className="welcome-mark" viewBox="0 0 28 28" aria-hidden="true">
                  <line x1="6" y1="21" x2="14" y2="7" />
                  <line x1="14" y1="7" x2="22" y2="19" />
                  <line x1="6" y1="21" x2="22" y2="19" />
                  <circle cx="6" cy="21" r="3.5" />
                  <circle cx="22" cy="19" r="3.5" />
                  <circle className="lit" cx="14" cy="7" r="3.5" />
                </svg>
                {empty ? (
                  <>
                    <p className="welcome-title">{t("ask.emptyNamespaceTitle", { namespace: held.data?.namespace ?? "" })}</p>
                    <span>{t("ask.emptyNamespace")}</span>
                    <button type="button" className="button button-primary" onClick={() => navigate("ingest")}>
                      {t("common.goIngest")}
                    </button>
                  </>
                ) : (
                  <p className="welcome-title">{t("ask.evidenceEmptyTitle")}</p>
                )}
                {status?.sample_questions.length && !empty ? (
                  <>
                    <span>{t("ask.samples")}</span>
                    <div className="samples">
                      {status.sample_questions.map((sample) => (
                        <button key={sample} type="button" className="sample" onClick={() => void ask(sample)}>
                          {sample}
                        </button>
                      ))}
                    </div>
                  </>
                ) : null}
              </div>
            ) : null}
            {turns.map((turn) => (
              <TurnView
                key={turn.id}
                turn={turn}
                selected={turn.id === current?.id}
                onSelect={select}
              />
            ))}
          </div>
          <div className="composer-dock" ref={dock}>
            <section className="sheet">
              <form
                className="composer"
                onSubmit={(event) => {
                  event.preventDefault();
                  void ask(query);
                }}
              >
                <label className="visually-hidden" htmlFor="question">
                  {t("ask.question")}
                </label>
                <textarea
                  id="question"
                  ref={questionBox}
                  className="textarea"
                  value={query}
                  placeholder={t("ask.placeholder")}
                  onChange={(event) => setQuery(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                      event.preventDefault();
                      void ask(query);
                    }
                  }}
                  rows={3}
                />
                <div className="composer-options">
                  <details>
                    <summary>
                      {t("strategy.label")}: <strong>{strategy}</strong>
                    </summary>
                    {strategies.data ? (
                      <StrategyPicker strategies={strategies.data.strategies} value={[strategy]} onChange={(v) => setStrategy(v[0] ?? "auto")} />
                    ) : null}
                  </details>
                  <details>
                    <summary>{t("ask.options")}</summary>
                    <div className="grid-cols" style={{ gap: 12 }}>
                      <label className="field">
                        <span className="field-label">{t("ask.topK")}</span>
                        <input className="input" type="number" min={1} max={maxTopK} value={topK} onChange={(e) => setTopK(Math.max(1, Math.min(maxTopK, Number(e.target.value) || 10)))} />
                      </label>
                      <label className="field">
                        <span className="field-label">{t("ask.searchType")}</span>
                        <select className="select" value={searchType.value} onChange={(e) => setSearchType(e.target.value)}>
                          {["hybrid", "lexical", "vector"].map((v) => (
                            <option key={v} value={v}>
                              {t(`ask.searchType.${v}`)}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="field">
                        <span className="field-label">{t("ask.filters")}</span>
                        <textarea className="textarea mono" rows={2} value={filters} placeholder="attr_<key>: value" onChange={(e) => setFilters(e.target.value)} />
                        <span className="field-help">{t("ask.filtersHelp")}</span>
                      </label>
                    </div>
                  </details>
                </div>
                {strategies.error ? (
                  <Notice tone="bad" title={t("ask.strategiesFailed")}>
                    {errorMessage(t, strategies.error)}
                  </Notice>
                ) : null}
                <div className="composer-actions">
                  <label className="check">
                    <input type="checkbox" checked={followUp} onChange={(e) => setFollowUp(e.target.checked)} />
                    <span>{t("ask.followUp")}</span>
                  </label>
                  <div className="row">
                    {busy ? (
                      <button
                        type="button"
                        className="button"
                        onClick={() => {
                          abort.current?.abort();
                          // The button goes: focus stays in the composer.
                          questionBox.current?.focus();
                        }}
                      >
                        {t("ask.stop")}
                      </button>
                    ) : null}
                    <button type="submit" className="button button-primary" disabled={!query.trim() || busy}>
                      {t("ask.submit")}
                    </button>
                  </div>
                </div>
              </form>
            </section>
          </div>
        </div>
        <div className="sticky">
        <Sheet title={t("ask.evidence")} sub={current?.result ? t("ask.evidenceFor", { question: truncate(current.question, 72) }) : null}>
          {current?.result && !current.result.blocked ? (
            <div className="evidence-scroll" tabIndex={0} aria-label={t("ask.evidence")}>
              <EvidenceTrace
                key={current.id}
                sources={current.result.sources}
                question={current.question}
                onOpenInGraph={openInGraph}
                cited={cited}
                open={openRank}
                onOpenChange={setOpenRank}
              />
            </div>
          ) : (
            <div className="empty">
              {current && current.status !== "streaming" ? (
                // Failed, stopped or blocked: no answer is coming to wait for.
                <>
                  <div className="empty-title">{t("ask.evidenceNone")}</div>
                  <div>{t(current.result ? "ask.blocked" : "ask.evidenceNoneBody")}</div>
                </>
              ) : (
                <>
                  <div className="empty-title">{current ? t("ask.evidenceWaiting") : t("ask.evidenceEmptyTitle")}</div>
                  <div>{t("ask.evidenceEmpty")}</div>
                </>
              )}
            </div>
          )}
        </Sheet>
        </div>
      </div>
    </>
  );
}

/** The degraded reasons (the reason itself, or its "<reason>: " head) of
 * a step left out on purpose, to keep within the query's limits
 * (search.query_max_*), rather than failed: the notice words them apart. */
const SKIPPED_REASONS = ["query_limit"] as const;

/** Why `entry` is degraded: one of SKIPPED_REASONS, else "failed". */
export function degradedKind(entry: Degradation): string {
  return SKIPPED_REASONS.find((r) => entry.reason === r || entry.reason.startsWith(`${r}:`)) ?? "failed";
}

/** The partial-answer notice's text: the failed steps, then the skipped
 * ones by their reason. */
export function partialHelp(entries: Degradation[], t: I18n["t"]): string {
  const failed = entries.filter((e) => degradedKind(e) === "failed");
  const parts = failed.length ? [t("ask.partialHelp", { steps: stepNames(failed, t) })] : [];
  for (const reason of SKIPPED_REASONS) {
    const skipped = entries.filter((e) => degradedKind(e) === reason);
    if (skipped.length) parts.push(t(`ask.partialSkipped.${reason}`, { steps: stepNames(skipped, t) }));
  }
  return joinSentences(parts, t);
}

/** How auto routed, naming the strategies the query's limits left out
 * (routing.over_limits): the limits' variant when they left a single
 * candidate, else a note after how it chose among the rest. */
export function routingNote(routing: NonNullable<AskResult["routing"]>, strategy: string, t: I18n["t"]): string {
  const overLimits = routing.over_limits ?? [];
  const values = { strategy, candidates: joinList(routing.candidates, t), over_limits: joinList(overLimits, t) };
  if (!overLimits.length) return t(`ask.routing.${routing.decided_by}`, values);
  if (routing.decided_by === "only_candidate") return t("ask.routing.over_limits", values);
  return joinSentences([t(`ask.routing.${routing.decided_by}`, values), t("ask.routing.limits_left_out", values)], t);
}

/** How auto routed, then what the strategy it chose is for, set off by
 * the locale's sentence separator (none after Japanese and Chinese "。"). */
export function RouteNote({ routing, strategy }: { routing: NonNullable<AskResult["routing"]>; strategy: string }) {
  const { t } = useI18n();
  return (
    <p className="route-note">
      {routingNote(routing, strategy, t)}
      {t("common.sentenceSeparator")}
      <span className="field-help">{t(`strategy.help.${strategy}`)}</span>
    </p>
  );
}

/** The steps of `entries`, once each, by their names in the UI locale
 * (`ask.step.<step>`); a step the catalog does not know (a third-party
 * strategy's) as its id. */
export function stepNames(entries: Degradation[], t: (key: string) => string): string {
  const names = [...new Set(entries.map((entry) => entry.step))]
    .map((step) => {
      const key = `ask.step.${step}`;
      const name = t(key);
      return name === key ? step : name;
    });
  return joinList(names, t);
}

/** The rows of the "Query processing" panel: each step that changed or
 * extracted something, in the order the query ran them (the follow-up
 * rewrite, the translation, what was searched, then the extractions). */
export function processingRows(processed: ProcessedQuery): { key: string; value: string | string[] }[] {
  const rows: { key: string; value: string | string[] }[] = [];
  const standalone = processed.standalone_query;
  if (standalone && standalone !== processed.original_query) rows.push({ key: "rewrite", value: standalone });
  if (processed.translated_query) rows.push({ key: "translation", value: processed.translated_query });
  if (processed.final_query !== processed.original_query) rows.push({ key: "searched", value: processed.final_query });
  if (processed.entities.length) rows.push({ key: "entities", value: processed.entities });
  if (processed.hl_keywords?.length) rows.push({ key: "highKeywords", value: processed.hl_keywords });
  if (processed.ll_keywords?.length) rows.push({ key: "lowKeywords", value: processed.ll_keywords });
  return rows;
}

/** Why the answer searched what it did: a collapsed panel of the query's
 * processing (nothing when the query was searched as asked, with no
 * extraction). */
function QueryProcessing({ processed }: { processed: ProcessedQuery }) {
  const { t, locale } = useI18n();
  const rows = processingRows(processed);
  if (!rows.length) return null;
  return (
    <details className="query-processing">
      <summary>{t("ask.processing.title")}</summary>
      <dl className="kv">
        {rows.map((row) => (
          <Fragment key={row.key}>
            <dt>{t(`ask.processing.${row.key}`)}</dt>
            <dd>
              {Array.isArray(row.value) ? (
                <ul className="term-list">
                  {row.value.map((term) => (
                    <li key={term} className="mono" lang={contentLang(term, locale)}>
                      {term}
                    </li>
                  ))}
                </ul>
              ) : (
                <span lang={contentLang(row.value, locale)}>{row.value}</span>
              )}
            </dd>
          </Fragment>
        ))}
      </dl>
    </details>
  );
}

function truncate(text: string, length: number): string {
  return text.length > length ? `${text.slice(0, length - 1)}…` : text;
}

// Memoized: a chunk or a key typed renders the turn it changes, not the conversation.
const TurnView = memo(function TurnView({
  turn,
  selected,
  onSelect,
}: {
  turn: Turn;
  selected: boolean;
  onSelect: (id: number, rank?: number | null) => void;
}) {
  const onOpenCitation = (citation: Citation) => onSelect(turn.id, citation.source_rank);
  const { t, number, usd, seconds, locale } = useI18n();
  const result = turn.result;
  return (
    <article className="turn" aria-label={t("ask.turn", { question: truncate(turn.question, 60) })}>
      <div className="question" lang={contentLang(turn.question, locale)}>
        {turn.question}
      </div>
      <section className="sheet answer" style={selected ? { borderColor: "var(--trace)" } : undefined}>
        {result?.routing && turn.requested === "auto" ? (
          <RouteNote routing={result.routing} strategy={result.strategy ?? ""} />
        ) : null}
        {turn.error ? (
          <Notice tone="bad" title={t(`ask.error.${turn.error.kind}`)}>
            {turn.error.kind === "index_not_found" ? (
              <button type="button" className="button button-small" style={{ marginTop: 6 }} onClick={() => navigate("ingest")}>
                {t("common.goIngest")}
              </button>
            ) : (
              turnErrorText(t, turn)
            )}
          </Notice>
        ) : (
          <p className={`answer-text${turn.status === "streaming" ? " streaming" : ""}`} lang={contentLang(turn.text, locale)}>
            {turn.text ? (
              <AnswerText text={turn.text} citations={result?.citations} cites={result?.cites} onOpen={onOpenCitation} />
            ) : turn.status === "streaming" ? (
              <span className="muted">{t("ask.retrieving")}</span>
            ) : (
              ""
            )}
          </p>
        )}
        {result && !turn.error ? <CitationList citations={result.citations} onOpen={onOpenCitation} /> : null}
        {result && !turn.error ? <QueryProcessing processed={result.processed_query} /> : null}
        {turn.status === "stopped" ? <p className="muted">{t("ask.stopped")}</p> : null}
        {result?.abstained ? (
          <div style={{ marginTop: 12 }}>
            <Notice tone="warn" title={t("ask.abstained")}>
              {t(`ask.abstention.${result.abstention_reason ?? "unknown"}`)}
            </Notice>
          </div>
        ) : null}
        {result?.blocked ? (
          <div style={{ marginTop: 12 }}>
            <Notice tone="warn" title={t("ask.blocked")} />
          </div>
        ) : null}
        {result?.error ? (
          <div style={{ marginTop: 12 }}>
            <Notice tone="bad" title={result.error_kind ? t(`ask.error.${result.error_kind}`) : t("ask.degraded")}>
              {result.error_kind === "failure" ? failureHelp(t, { query_id: turn.queryId, trace_id: result.trace_id ?? turn.traceId }) : result.error_message}
            </Notice>
          </div>
        ) : null}
        {result && !result.error && result.degraded?.length ? (
          <div style={{ marginTop: 12 }}>
            <Notice tone="warn" title={t("ask.partial")}>
              {partialHelp(result.degraded, t)}
            </Notice>
          </div>
        ) : null}
        {result && !result.error && result.citations_unresolved?.length ? (
          <div style={{ marginTop: 12 }}>
            <Notice tone="info" title={t("ask.unresolved")}>
              {t("ask.unresolvedHelp", { steps: stepNames(result.citations_unresolved, t) })}
            </Notice>
          </div>
        ) : null}
        {result ? (
          <div className="answer-meta">
            <span className="meta-item">
              {t("ask.meta.strategy")} <strong>{result.strategy}</strong>
            </span>
            <span className="meta-item">
              {t("ask.meta.latency")} <strong>{seconds(result.latency_seconds)}</strong>
            </span>
            {result.usage ? (
              <span className="meta-item" title={t("ask.meta.tokensHelp")}>
                {t("ask.meta.tokens")}{" "}
                <strong>
                  {number(result.usage.input_tokens)} / {number(result.usage.output_tokens)}
                </strong>
              </span>
            ) : null}
            {result.usage ? (
              <span className="meta-item">
                {t("ask.meta.calls")} <strong>{number(result.usage.llm_calls)}</strong>
              </span>
            ) : null}
            <span className="meta-item">
              {t("ask.meta.cost")}{" "}
              <strong>{result.cost_usd != null ? usd(result.cost_usd) : result.prices_configured ? t("ask.meta.unpriced") : t("ask.meta.noPrices")}</strong>
            </span>
            <span className="meta-item">
              {t("ask.meta.rerank")} <strong>{result.rerank ? t(`rerank.${result.rerank.status}`) : "—"}</strong>
            </span>
            {!selected ? (
              <button className="link-button meta-item" onClick={() => onSelect(turn.id)}>
                {t("ask.showEvidence")}
              </button>
            ) : null}
            {turn.traceUrl ?? result.trace_url ? (
              <a className="meta-item" href={(turn.traceUrl ?? result.trace_url) as string} target="_blank" rel="noreferrer noopener">
                {t("ask.meta.trace")}
              </a>
            ) : result.trace_id ? (
              <span className="meta-item">
                {t("ask.meta.traceId")} <strong>{result.trace_id.slice(0, 16)}</strong>
              </span>
            ) : null}
          </div>
        ) : null}
      </section>
    </article>
  );
});
