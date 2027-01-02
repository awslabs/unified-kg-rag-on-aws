// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { useMemo, useState, type CSSProperties } from "react";
import { DeltaPlot, higherIsBetter, MetricName } from "../components/charts";
import { JobPanel } from "../components/JobPanel";
import { StrategyPicker } from "../components/StrategyPicker";
import { Empty, ErrorText, Loading, Notice, PageHead, Pager, Sheet } from "../components/ui";
import { joinSentences, useI18n, type I18n } from "../i18n/i18n";
import { errorMessage, get, send } from "../lib/api";
import type { Comparison, JobRecord, QuestionScores, SavedRun, Status, StrategyInfo } from "../lib/types";
import { useApi } from "../lib/useApi";
import { contentLang } from "../lib/contentLang";

interface DatasetInfo {
  ref: string;
  name: string;
  items: number;
}
interface DatasetPreview {
  items: number;
  unanswerable: number;
  feeds: Record<string, number>;
  sample: { id: string | null; question: string; answer: string | null; answerable: boolean }[];
}
interface RunListing {
  ref: string;
  label: string;
  job_id: string | null;
  modified: number;
  summaries: number;
  strategies: string[];
}

/** The comparison an evaluation starts with: `local` against `mix` when the
 * namespace serves both, else the first two it serves (`auto` routes per
 * question, so it is no default arm). */
const DEFAULT_STRATEGIES = ["local", "mix"];

/** `picked` (null: the default) kept to the strategies the namespace serves. */
function servedOf(strategies: StrategyInfo[], picked: string[] | null): string[] {
  const served = strategies.filter((s) => s.available).map((s) => s.name);
  if (picked) return picked.filter((name) => served.includes(name));
  if (DEFAULT_STRATEGIES.every((name) => served.includes(name))) return DEFAULT_STRATEGIES;
  return served.filter((name) => name !== "auto").slice(0, DEFAULT_STRATEGIES.length);
}

export function EvaluatePage({ status, namespace, onJobsChanged }: { status: Status | null; namespace?: string | null; onJobsChanged: () => void }) {
  const { t, date, number } = useI18n();
  const datasets = useApi(() => get<{ datasets: DatasetInfo[] }>("datasets"), []);
  // The namespace the header picked (undefined: the config's): what the run queries.
  const asked = namespace ?? undefined;
  const strategies = useApi(() => get<{ strategies: StrategyInfo[] }>("strategies", { namespace: asked }), [status?.config_path, asked]);
  const runs = useApi(() => get<{ runs: RunListing[] }>("evaluations"), []);
  const jobs = useApi(() => get<{ jobs: JobRecord[] }>("jobs"), []);
  const [dataset, setDataset] = useState<string>("");
  // What the user picked (null: not yet, the default below); shown and sent
  // only as far as the namespace serves it, so a namespace switch drops a
  // strategy the next one does not hold.
  const [picked, setPicked] = useState<string[] | null>(null);
  const [repeats, setRepeats] = useState(1);
  const [closedBook, setClosedBook] = useState(false);
  const [pairwise, setPairwise] = useState(false);
  const [gates, setGates] = useState("");
  const [budget, setBudget] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [run, setRun] = useState<string | null>(null);

  const chosen = useMemo(() => servedOf(strategies.data?.strategies ?? [], picked), [strategies.data, picked]);
  const datasetRef = dataset || datasets.data?.datasets[0]?.ref || "";
  const preview = useApi(() => (datasetRef ? get<DatasetPreview>("datasets/preview", { ref: datasetRef }) : Promise.resolve(null)), [datasetRef]);
  const evalJobs = (jobs.data?.jobs ?? []).filter((j) => j.kind === "evaluate");
  const active = evalJobs.find((j) => j.status === "running" || j.status === "stopping");
  const shownJob = jobId ?? active?.id ?? null;
  const selectedRun = run ?? runs.data?.runs[0]?.ref ?? null;
  const total = (chosen.length + (closedBook ? 1 : 0)) * repeats;

  async function start() {
    setError(null);
    try {
      const job = await send<JobRecord>("jobs/evaluate", {
        dataset: datasetRef,
        namespace: asked ?? null,
        strategies: chosen,
        repeats,
        closed_book: closedBook,
        pairwise_judge: pairwise,
        fail_if: gates.split("\n").map((g) => g.trim()).filter(Boolean),
        max_failure_rate: failureBudget(budget),
      });
      setJobId(job.id);
      onJobsChanged();
      void jobs.reload();
    } catch (e) {
      setError(e);
    }
  }

  return (
    <>
      <PageHead title={t("evaluate.title")} lede={t("evaluate.lede")} />
      <div className="grid-2">
        <Sheet title={t("evaluate.newRun")}>
          <div className="stack">
            <label className="field">
              <span className="field-label">{t("evaluate.dataset")}</span>
              <select className="select" value={datasetRef} disabled={!datasets.data} onChange={(e) => setDataset(e.target.value)}>
                {!datasets.data ? <option value="">{t("common.loading")}</option> : null}
                {(datasets.data?.datasets ?? []).map((d) => (
                  <option key={d.ref} value={d.ref}>
                    {d.ref.replace(/^workspace:/, "")} ({t("evaluate.items", { count: d.items })})
                  </option>
                ))}
              </select>
              <span className="field-help">{t("evaluate.datasetHelp")}</span>
            </label>
            {datasets.data && !datasets.data.datasets.length ? <Empty title={t("evaluate.noDatasets")}>{t("evaluate.noDatasetsHelp")}</Empty> : null}
            {preview.data ? (
              <div className="notice">
                <div>
                  {t("evaluate.previewItems", { count: preview.data.items })}
                  {preview.data.unanswerable ? ` · ${t("evaluate.previewUnanswerable", { count: preview.data.unanswerable })}` : ""}
                </div>
                <div className="field-help">
                  {Object.entries(preview.data.feeds)
                    .filter(([, n]) => n)
                    .map(([evaluator, n]) => t("evaluate.feeds", { evaluator, count: n }))
                    .join(" · ") || t("evaluate.feedsNone")}
                </div>
              </div>
            ) : null}
            <ErrorText error={preview.error} />
            <div className="field">
              <span className="field-label">{t("evaluate.strategies")}</span>
              {strategies.data ? <StrategyPicker strategies={strategies.data.strategies} value={chosen} onChange={setPicked} multiple /> : <Loading />}
              <span className="field-help">{chosen[0] ? t("evaluate.baselineIs", { strategy: chosen[0] }) : t("evaluate.strategiesHelp")}</span>
            </div>
            <div className="row" style={{ alignItems: "end" }}>
              <label className="field" style={{ width: 140 }}>
                <span className="field-label">{t("evaluate.repeats")}</span>
                <input className="input" type="number" min={1} max={20} value={repeats} onChange={(e) => setRepeats(Math.max(1, Math.min(20, Number(e.target.value) || 1)))} />
              </label>
            </div>
            <details>
              <summary className="field-help">{t("evaluate.advanced")}</summary>
              <div className="stack" style={{ marginTop: 12 }}>
                <label className="field" style={{ width: 180 }}>
                  <span className="field-label">{t("evaluate.budget")}</span>
                  <input className="input" inputMode="decimal" placeholder="1.0" value={budget} onChange={(e) => setBudget(e.target.value)} />
                </label>
                <label className="check">
                  <input type="checkbox" checked={closedBook} onChange={(e) => setClosedBook(e.target.checked)} />
                  <span>
                    {t("evaluate.closedBook")} <span className="field-help">{t("evaluate.closedBookHelp")}</span>
                  </span>
                </label>
                <label className="check">
                  <input type="checkbox" checked={pairwise} onChange={(e) => setPairwise(e.target.checked)} />
                  <span>
                    {t("evaluate.pairwise")} <span className="field-help">{t("evaluate.pairwiseHelp")}</span>
                  </span>
                </label>
                <label className="field">
                  <span className="field-label">{t("evaluate.gates")}</span>
                  <textarea className="textarea mono" rows={2} value={gates} placeholder="answer_match/token_f1:ci_high<-0.02" onChange={(e) => setGates(e.target.value)} />
                  <span className="field-help">{t("evaluate.gatesHelp")}</span>
                </label>
              </div>
            </details>
            {error ? <Notice tone="bad">{errorMessage(t, error)}</Notice> : null}
            <div className="row">
              <button className="button button-primary" disabled={!datasetRef || !chosen.length || !!active} onClick={() => void start()}>
                {t("evaluate.start")}
              </button>
              <span className="field-help">{t("evaluate.answersCount", { count: total * (preview.data?.items ?? 0), runs: number(total) })}</span>
            </div>
          </div>
        </Sheet>
        <div className="stack">
          <Sheet title={t("evaluate.running")}>
            {shownJob ? (
              <JobPanel
                key={shownJob}
                jobId={shownJob}
                onEnded={(job) => {
                  onJobsChanged();
                  void runs.reload();
                  void jobs.reload();
                  // The run the job saved, once the list is read again.
                  void get<{ runs: RunListing[] }>("evaluations").then(({ runs: listed }) => {
                    const found = listed.find((r) => r.job_id === job.id);
                    if (found) setRun(found.ref);
                  });
                }}
              >
                {(job) => <GateResult job={job} />}
              </JobPanel>
            ) : (
              <Empty title={t("evaluate.noRunTitle")}>{t("evaluate.noRun")}</Empty>
            )}
          </Sheet>
          <Sheet title={t("evaluate.saved")} aside={<button className="button button-small" onClick={() => void runs.reload()}>{t("common.refresh")}</button>}>
            {!runs.data ? (
              runs.error ? <ErrorText error={runs.error} /> : <Loading />
            ) : runs.data.runs.length ? (
              <div className="table-wrap" tabIndex={0}>
                <table className="table">
                  <thead>
                    <tr>
                      <th>{t("evaluate.runName")}</th>
                      <th>{t("evaluate.strategies")}</th>
                      <th>{t("evaluate.when")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {runs.data.runs.slice(0, 15).map((r) => (
                      <tr key={r.ref} aria-selected={r.ref === selectedRun}>
                        <td>
                          <button className="link-button mono" onClick={() => setRun(r.ref)}>
                            {r.label}
                          </button>
                        </td>
                        <td className="mono">{r.strategies.join(", ")}</td>
                        <td>{date(r.modified)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty title={t("evaluate.noSaved")}>{t("evaluate.noSavedHelp")}</Empty>
            )}
          </Sheet>
        </div>
      </div>
      {selectedRun ? <RunView key={selectedRun} refName={selectedRun} /> : null}
    </>
  );
}

/** The typed failure budget as a share: a decimal comma and a percent sign are
 * read; other text is sent as typed, which the server refuses (a dropped gate
 * would pass silently). */
function failureBudget(typed: string): number | string | null {
  const text = typed.trim().replace(",", ".");
  if (!text) return null;
  const percent = text.endsWith("%");
  const digits = percent ? text.slice(0, -1).trim() : text;
  const rate = Number(digits) / (percent ? 100 : 1);
  return digits && Number.isFinite(rate) ? rate : typed;
}

function GateResult({ job }: { job: JobRecord }) {
  const { t } = useI18n();
  const result = job.result as { gate_failures?: string[]; failure_budget_breaches?: string[] } | null;
  if (!result || job.status === "running") return null;
  const gates = (job.params.fail_if as string[] | undefined) ?? [];
  return (
    <div className="stack" style={{ gap: 8 }}>
      {/* A run that failed or was stopped compared nothing: no gate_failures. */}
      {gates.length && result.gate_failures ? (
        result.gate_failures.length ? (
          <Notice tone="bad" title={t("evaluate.gateFailed")}>
            {result.gate_failures.join("; ")}
          </Notice>
        ) : (
          <Notice tone="good" title={t("evaluate.gatePassed", { count: gates.length })} />
        )
      ) : null}
      {result.failure_budget_breaches?.length ? (
        <Notice tone="bad" title={t("evaluate.budgetBreached")}>
          {result.failure_budget_breaches.join("; ")}
        </Notice>
      ) : null}
    </div>
  );
}

function RunView({ refName }: { refName: string }) {
  const { t, number, percent, usd, seconds } = useI18n();
  const run = useApi(() => get<SavedRun>("evaluations/run", { ref: refName }), [refName]);
  const [candidate, setCandidate] = useState<string | null>(null);
  if (run.error) return <ErrorText error={run.error} />;
  if (!run.data) return <Loading />;
  const comparison: Comparison | null = run.data.comparison;
  const strategies = comparison ? Object.keys(comparison.strategies) : [...new Set(run.data.summaries.map((s) => s.strategy))];
  const metricRows = comparison
    ? [...new Set(strategies.flatMap((s) => Object.keys(comparison.strategies[s]?.metrics ?? {})))].sort()
    : [...new Set(run.data.summaries.flatMap((s) => Object.keys(s.metric_statistics ?? {})))].sort();
  const mean = (strategy: string, metric: string): number | null => {
    if (comparison) return comparison.strategies[strategy]?.metrics[metric]?.mean ?? null;
    const values = run.data!.summaries.filter((s) => s.strategy === strategy).map((s) => s.metric_statistics?.[metric]?.mean).filter((v): v is number => v != null);
    return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
  };
  const candidates = comparison ? Object.keys(comparison.deltas_vs_baseline) : [];
  const shown = candidate ?? candidates[0] ?? null;
  // A run that is no candidate (no retrieval, the noise floor), as the
  // comparison names it: marked wherever it is shown.
  const roleOf = (s: string) => comparison?.arm_roles?.[s];
  const marked = (s: string) => {
    const role = roleOf(s);
    return role ? `${s} (${t(`evaluate.armRole.${role}`)})` : s;
  };
  const shownRole = shown ? roleOf(shown) : undefined;
  const deltas = shown && comparison ? Object.entries({ ...comparison.deltas_vs_baseline[shown], ...(comparison.cost?.deltas_vs_baseline?.[shown] ?? {}) }) : [];
  const repeatOf = new Map<string, number>();
  const abstention = run.data.summaries.map((s) => {
    const repeat = (repeatOf.get(s.strategy) ?? 0) + 1;
    repeatOf.set(s.strategy, repeat);
    return { strategy: s.strategy, repeat, stats: s.abstention_statistics as Record<string, number | null> | null };
  });
  const pairwise = shown ? comparison?.pairwise_vs_baseline?.[shown] : undefined;
  const lengths = pairwise?.length?.buckets;

  return (
    <div className="stack" style={{ marginTop: 24 }}>
      <h2 className="display" style={{ margin: 0, fontSize: "var(--text-xl)" }}>
        {t("evaluate.runTitle", { name: run.data.label })}
      </h2>
      <Sheet title={t("evaluate.results")} pad={false}>
        <div className="table-wrap" tabIndex={0}>
          <table className="table table-sticky">
            <thead>
              <tr>
                <th>{t("evaluate.metric")}</th>
                {strategies.map((s) => (
                  <th key={s} className="num">
                    {marked(s)}
                    {comparison?.baseline === s ? ` (${t("evaluate.baseline")})` : ""}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metricRows.map((metric) => (
                <tr key={metric}>
                  <td>
                    <MetricName metric={metric} />
                  </td>
                  {strategies.map((s) => (
                    <td key={s} className="num">
                      {number(mean(s, metric), { maximumFractionDigits: 3 })}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Sheet>
      {comparison && shown ? (
        <Sheet
          title={t("evaluate.paired", { candidate: marked(shown), baseline: comparison.baselines?.[shown] ?? comparison.baseline })}
          aside={
            candidates.length > 1 ? (
              <select className="select" value={shown} onChange={(e) => setCandidate(e.target.value)} aria-label={t("evaluate.candidate")}>
                {candidates.map((c) => (
                  <option key={c} value={c}>
                    {marked(c)}
                  </option>
                ))}
              </select>
            ) : null
          }
        >
          <p className="field-help" style={{ marginTop: 0 }}>
            {joinSentences(
              [
                t("evaluate.pairedHelp", { resamples: intervalResamples(comparison, shown, number) }),
                shownRole
                  ? t(`evaluate.armRoleHelp.${shownRole}`)
                  : comparison.multiplicity && !comparison.multiplicity.unadjusted?.includes(shown)
                    ? t("evaluate.pairedHolmHelp", { alpha: number(comparison.multiplicity.alpha) })
                    : t("evaluate.pairedPlainHelp"),
              ],
              t,
            )}
          </p>
          <DeltaPlot deltas={deltas} confidence={comparison.bootstrap?.confidence ?? 0.95} multiplicity={comparison.multiplicity && !comparison.multiplicity.unadjusted?.includes(shown) ? comparison.multiplicity : null} noFinding={shownRole != null} />
          {comparison.warnings?.length ? (
            <div style={{ marginTop: 12 }}>
              <Notice tone="warn" title={t("evaluate.warnings")}>
                <ul style={{ margin: 0, paddingLeft: 18 }}>
                  {comparison.warnings.map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              </Notice>
            </div>
          ) : null}
        </Sheet>
      ) : (
        <Notice title={t("evaluate.noComparison")}>{t("evaluate.noComparisonHelp")}</Notice>
      )}
      <QuestionTable refName={refName} candidate={shown} baseline={shown && comparison ? (comparison.baselines?.[shown] ?? comparison.baseline) : null} />
      <div className="grid-wide">
        {comparison?.cost ? (
          <Sheet title={t("evaluate.cost")} pad={false}>
            <div className="table-wrap" tabIndex={0}>
              <table className="table table-sticky">
                <thead>
                  <tr>
                    <th>{t("evaluate.strategy")}</th>
                    <th className="num">{t("evaluate.usdPerQuery")}</th>
                    <th className="num">{t("evaluate.tokensPerQuery")}</th>
                    <th className="num">{t("evaluate.latencyP50")}</th>
                    <th className="num">{t("evaluate.latencyP95")}</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(comparison.cost.strategies).map(([s, c]) => {
                    const usdQ = (c.usd_per_query as { mean?: number } | undefined)?.mean;
                    const tok = (c.total_tokens_per_query as { mean?: number } | undefined)?.mean;
                    const lat = c.latency_seconds as { p50?: number; p95?: number } | undefined;
                    return (
                      <tr key={s}>
                        <td className="mono">{s}</td>
                        <td className="num">{usdQ != null ? usd(usdQ) : "—"}</td>
                        <td className="num">{number(tok, { maximumFractionDigits: 0 })}</td>
                        <td className="num">{seconds(lat?.p50)}</td>
                        <td className="num">{seconds(lat?.p95)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Sheet>
        ) : null}
        <Sheet title={t("evaluate.abstention")} pad={false}>
          <div className="table-wrap" tabIndex={0}>
            <table className="table table-sticky">
              <thead>
                <tr>
                  <th>{t("evaluate.strategy")}</th>
                  <th className="num">{t("evaluate.declined")}</th>
                  <th className="num">{t("evaluate.declineRate")}</th>
                  <th className="num">{t("evaluate.precision")}</th>
                  <th className="num">{t("evaluate.recall")}</th>
                </tr>
              </thead>
              <tbody>
                {abstention.map(({ strategy, repeat, stats }) => (
                  <tr key={`${strategy}-${repeat}`}>
                    <td className="mono">
                      {strategy}
                      {(repeatOf.get(strategy) ?? 1) > 1 ? <span className="muted"> · {t("evaluate.repeatN", { n: repeat })}</span> : null}
                    </td>
                    <td className="num">{number(stats?.abstained ?? null)}</td>
                    <td className="num">{percent(stats?.abstention_rate ?? null, 1)}</td>
                    <td className="num">{percent(stats?.precision ?? null, 1)}</td>
                    <td className="num">{percent(stats?.recall ?? null, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="field-help" style={{ padding: "0 20px" }}>
            {t("evaluate.abstentionHelp")}
            {abstention.every(({ stats }) => stats?.precision == null && stats?.recall == null) ? ` ${t("evaluate.abstentionUnmarked")}` : null}
          </p>
        </Sheet>
        <Sheet title={t("evaluate.lengths")} pad={!lengths}>
          {lengths ? (
            <div className="table-wrap" tabIndex={0}>
              <table className="table table-sticky">
                <thead>
                  <tr>
                    <th>{t("evaluate.lengthRatio")}</th>
                    <th className="num">{t("evaluate.pairs")}</th>
                    {Object.keys(Object.values(lengths)[0]?.criteria ?? {}).map((c) => (
                      <th key={c} className="num">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(lengths).map(([bucket, row]) => (
                    <tr key={bucket}>
                      <td className="mono">{bucket}</td>
                      <td className="num">{number(row.pairs)}</td>
                      {Object.values(row.criteria).map((c, i) => (
                        <td key={i} className="num">
                          {percent(c.candidate_win_rate, 0)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              {t("evaluate.lengthsNone")}
            </p>
          )}
        </Sheet>
      </div>
    </div>
  );
}

type Outcome = "win" | "tie" | "loss";

/** A question's outcome for `candidate` against `baseline` on `metric`:
 * better, equal or worse by the metric's direction; null when either has no
 * score or the metric has no direction. */
export function outcomeOf(metric: string, candidate: number | undefined, baseline: number | undefined): Outcome | null {
  return outcomeBy(higherIsBetter(metric), candidate, baseline);
}

function outcomeBy(higher: boolean | null, candidate: number | null | undefined, baseline: number | null | undefined): Outcome | null {
  if (candidate == null || baseline == null || higher === null) return null;
  if (candidate === baseline) return "tie";
  return candidate > baseline === higher ? "win" : "loss";
}

type Answer = QuestionScores["questions"][number]["answers"][string];

/** The share of the repeats that answered a question and declined (null:
 * none answered it). */
function declinedShare(answer: Answer | undefined): number | null {
  return answer?.repeats ? answer.declined / answer.repeats : null;
}

/** A question's outcome for `candidate` against `baseline`: on `metric`,
 * or, for a question marked unanswerable, by the share of repeats that
 * declined (a decline is its right answer). */
function questionOutcome(question: QuestionScores["questions"][number], metric: string | null, candidate: string, baseline: string): Outcome | null {
  if (question.unanswerable) return outcomeBy(true, declinedShare(question.answers[candidate]), declinedShare(question.answers[baseline]));
  return metric ? outcomeOf(metric, question.scores[candidate], question.scores[baseline]) : null;
}

const OUTCOME_TONES: Record<Outcome, string> = { win: "badge-good", tie: "", loss: "badge-bad" };

/** How the repeats that answered a question declined: "declined" (or
 * "declined k/n" over several repeats); nothing when none declined. */
function declinedLabel(answer: Answer, t: I18n["t"]): string {
  return answer.repeats > 1 ? t("evaluate.declinedOf", { declined: answer.declined, repeats: answer.repeats }) : t("evaluate.answerDeclined");
}

/** How the answers to a question marked unanswerable did, over every
 * repeat: all declined (right), none (wrong) or some; nothing when no
 * repeat answered it. */
function DeclineBadge({ answer, style }: { answer: Answer | undefined; style?: CSSProperties }) {
  const { t } = useI18n();
  if (!answer?.repeats) return <>—</>;
  if (!answer.declined)
    return (
      <span className="badge badge-bad" style={style}>
        {t("evaluate.didNotDecline")}
      </span>
    );
  return (
    <span className={`badge ${answer.declined === answer.repeats ? "badge-good" : "badge-warn"}`} style={style}>
      {declinedLabel(answer, t)}
    </span>
  );
}
// Questions the table shows at once.
const QUESTION_PAGE = 50;

/** Per question: each strategy's score on the primary metric and, for the
 * shown candidate, its outcome against its baseline; a question opens the
 * answers side by side. Read only once opened. */
export function QuestionTable({ refName, candidate, baseline }: { refName: string; candidate: string | null; baseline: string | null }) {
  const { t, number, locale } = useI18n();
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState<Outcome | "all">("all");
  const [expanded, setExpanded] = useState<string | null>(null);
  const [page, setPage] = useState(0);
  const view = useApi(() => (open ? get<QuestionScores>("evaluations/questions", { ref: refName }) : Promise.resolve(null)), [open, refName]);
  const data = view.data;
  const metric = data?.metric ?? null;
  const compared = !!(candidate && baseline && data?.strategies.includes(candidate) && data.strategies.includes(baseline));
  const rows = useMemo(
    () =>
      (data?.questions ?? []).map((q) => ({
        ...q,
        outcome: compared ? questionOutcome(q, metric, candidate!, baseline!) : null,
      })),
    [data, compared, metric, candidate, baseline],
  );
  const counts = { win: 0, tie: 0, loss: 0 };
  for (const r of rows) if (r.outcome) counts[r.outcome] += 1;
  const shown = filter === "all" ? rows : rows.filter((r) => r.outcome === filter);
  const paged = shown.slice(page * QUESTION_PAGE, (page + 1) * QUESTION_PAGE);
  const strategies = data?.strategies ?? [];
  return (
    <Sheet title={t("evaluate.questions")} pad={false}>
      <details onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
        <summary style={{ padding: "12px 20px" }}>{t("evaluate.questionsShow")}</summary>
        {!open ? null : view.error ? (
          <ErrorText error={view.error} />
        ) : !data ? (
          <Loading />
        ) : !rows.length ? (
          <p className="muted" style={{ padding: "0 20px" }}>
            {t("evaluate.questionsNone")}
          </p>
        ) : (
          <>
            <div className="row" style={{ padding: "0 20px 10px" }}>
              {compared ? (
                <>
                  <p className="field-help" style={{ margin: 0, flex: "1 1 320px" }}>
                    {t("evaluate.questionsHelp", { metric: metric ?? "", candidate: candidate!, baseline: baseline! })}
                    {rows.some((r) => r.unanswerable) ? ` ${t("evaluate.questionsHelpDecline")}` : ""}
                  </p>
                  <div className="chips" role="group" aria-label={t("evaluate.outcome")}>
                    {(["all", "win", "tie", "loss"] as const).map((o) => (
                      <button
                        key={o}
                        className="chip"
                        aria-pressed={filter === o}
                        onClick={() => {
                          setFilter(o);
                          setPage(0);
                        }}
                      >
                        {t(`evaluate.outcome.${o}`)} {o === "all" ? number(rows.length) : number(counts[o])}
                      </button>
                    ))}
                  </div>
                </>
              ) : null}
            </div>
            <div className="table-wrap" tabIndex={0}>
              <table className="table table-sticky">
                <thead>
                  <tr>
                    <th>{t("evaluate.question")}</th>
                    {strategies.map((s) => (
                      <th key={s} className="num">
                        {s}
                        {s === baseline ? ` (${t("evaluate.baseline")})` : ""}
                      </th>
                    ))}
                    {compared ? <th>{t("evaluate.outcome")}</th> : null}
                  </tr>
                </thead>
                <tbody>
                  {paged.flatMap((q) => {
                    const isOpen = expanded === q.id;
                    const row = (
                      <tr key={q.id}>
                        <td>
                          <button className="link-button question-toggle" aria-expanded={isOpen} lang={contentLang(q.question, locale)} onClick={() => setExpanded(isOpen ? null : q.id)}>
                            {q.question}
                          </button>
                        </td>
                        {strategies.map((s) => (
                          <td key={s} className="num">
                            {q.unanswerable && q.scores[s] == null ? <DeclineBadge answer={q.answers[s]} /> : number(q.scores[s] ?? null, { maximumFractionDigits: 3 })}
                          </td>
                        ))}
                        {compared ? <td>{q.outcome ? <span className={`badge ${OUTCOME_TONES[q.outcome]}`}>{t(`evaluate.outcome.${q.outcome}`)}</span> : "—"}</td> : null}
                      </tr>
                    );
                    if (!isOpen) return [row];
                    return [
                      row,
                      <tr key={`${q.id}-answers`} className="answers-row">
                        <td colSpan={strategies.length + (compared ? 2 : 1)}>
                          <div className="answers-side">
                            <div className="answer-card">
                              <div className="field-label">{t("evaluate.reference")}</div>
                              {q.unanswerable ? <p>{t("evaluate.shouldDecline")}</p> : <p lang={contentLang(q.ground_truth, locale)}>{q.ground_truth}</p>}
                            </div>
                            {strategies.map((s) => {
                              const a = q.answers[s];
                              return (
                                <div key={s} className="answer-card">
                                  <div className="field-label">
                                    <span className="mono">{s}</span>
                                    {q.scores[s] != null ? ` · ${number(q.scores[s], { maximumFractionDigits: 3 })}` : null}
                                    {q.unanswerable ? (
                                      <DeclineBadge answer={a} style={{ marginLeft: 6 }} />
                                    ) : a?.declined ? (
                                      <span className="badge" style={{ marginLeft: 6 }}>
                                        {declinedLabel(a, t)}
                                      </span>
                                    ) : null}
                                  </div>
                                  {a?.error ? <p className="muted">{t("evaluate.answerFailed", { error: a.error })}</p> : <p lang={contentLang(a?.text, locale)}>{a?.text ?? "—"}</p>}
                                </div>
                              );
                            })}
                          </div>
                        </td>
                      </tr>,
                    ];
                  })}
                </tbody>
              </table>
            </div>
            <Pager page={page} size={QUESTION_PAGE} total={shown.length} onPage={setPage} />
          </>
        )}
      </details>
    </Sheet>
  );
}

/** The resamples the shown intervals read: a Holm-adjusted comparison draws
 * each family's from its own count (at least the base one, more for a large
 * family), so the help names those, else the base count. */
export function intervalResamples(
  comparison: Comparison,
  shown: string,
  number: (value: number) => string,
): string {
  const base = comparison.bootstrap?.resamples ?? 2000;
  const multiplicity = comparison.multiplicity;
  const counts =
    multiplicity && !multiplicity.unadjusted?.includes(shown)
      ? Object.values(multiplicity.families).map((f) => f.resamples ?? base)
      : [];
  const low = Math.min(...counts, ...(counts.length ? [] : [base]));
  const high = Math.max(...counts, ...(counts.length ? [] : [base]));
  return low === high ? number(low) : `${number(low)}-${number(high)}`;
}
