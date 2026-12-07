// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { useMemo, useState } from "react";
import { JobPanel } from "../components/JobPanel";
import { Empty, ErrorText, formatBytes, isBudgetStop, JobStatusBadge, Loading, Notice, PageHead, Sheet } from "../components/ui";
import { joinList, joinSentences, useI18n } from "../i18n/i18n";
import { errorMessage, get, send, upload } from "../lib/api";
import type { Corpus, JobRecord, NamespaceHeld, RebuildReason, Status } from "../lib/types";
import { useApi } from "../lib/useApi";

const METHODOLOGIES = ["graphrag", "lightrag", "hipporag", "raptor"];

interface FileWithPath extends File {
  webkitRelativePath: string;
}

export function IngestPage({ status, namespace, onJobsChanged }: { status: Status | null; namespace?: string | null; onJobsChanged: () => void }) {
  const { t, number, date } = useI18n();
  const corpora = useApi(() => get<{ corpora: Corpus[]; extensions: string[] }>("corpora"), []);
  const jobs = useApi(() => get<{ jobs: JobRecord[] }>("jobs"), []);
  const [corpus, setCorpus] = useState<string | null>(null);
  const [methodologies, setMethodologies] = useState<string[] | null>(null);
  const [indexValue, setIndexValue] = useState("");
  const [forceRebuild, setForceRebuild] = useState(false);
  const [reset, setReset] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);
  const [confirmDeletions, setConfirmDeletions] = useState(false);
  const [confirmIntegrity, setConfirmIntegrity] = useState(false);
  const [confirmNarrowing, setConfirmNarrowing] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [uploadName, setUploadName] = useState("");
  // What was picked; the upload holds the files ingestion reads, filtered
  // again once the corpora list (its extensions) has loaded.
  const [picked, setPicked] = useState<FileWithPath[]>([]);
  const files = useMemo(() => readable(picked, corpora.data?.extensions), [picked, corpora.data?.extensions]);
  // The picked files left out for their type (hidden ones, which ingestion
  // skips too, are not counted).
  const skipped = useMemo(() => readable(picked, undefined).length - files.length, [picked, files]);
  const [uploading, setUploading] = useState(false);
  const [over, setOver] = useState(false);

  // The namespace the run writes: the one typed, else the header's pick.
  const target = indexValue.trim() || namespace || "";
  // The target namespace's methodologies: the picker starts from them, so
  // ingesting another corpus keeps what the namespace serves. Unknown (a
  // store error, a bad name) reads as no record.
  const [holds, setHolds] = useState<string[] | null>(null);
  const chosen = methodologies ?? holds ?? status?.methodologies ?? ["graphrag", "lightrag"];
  const held = useApi(
    () =>
      get<NamespaceHeld>("namespace/methodologies", { namespace: target || undefined, methodologies: chosen.join(",") || undefined })
        .then((found) => {
          setHolds(found.recorded && found.held.length ? found.held : null);
          return found;
        })
        .catch(() => {
          setHolds(null);
          return null;
        }),
    [target, chosen.join(","), status?.config_path],
  );
  // What this run would remove from the namespace (the server decides, by
  // the artifacts the picked methodologies build).
  const dropped = held.data?.recorded ? held.data.dropped : [];
  const ingestJobs = (jobs.data?.jobs ?? []).filter((j) => j.kind === "ingest");
  const active = ingestJobs.find((j) => j.status === "running" || j.status === "stopping");
  const shownJob = jobId ?? active?.id ?? null;

  async function start(again?: { job: JobRecord; flag?: string }) {
    if (!corpus && !again) return;
    setError(null);
    // Answering a run's question (or its warnings' advice to rebuild)
    // starts it again as it was, with that one flag added. Resuming a run
    // stopped at its budget (no flag) starts it as it was but without
    // force_rebuild, which would recompute the stages it finished.
    const params = again?.job.params as Record<string, unknown> | undefined;
    const body = params
      ? { ...params, ...(again?.flag ? { [again.flag]: true } : { force_rebuild: false }) }
      : {
          corpus,
          methodologies: chosen,
          namespace: target || null,
          force_rebuild: forceRebuild,
          reset,
          confirm_reset: confirmReset,
          confirm_deletions: confirmDeletions,
          confirm_integrity: confirmIntegrity,
          confirm_narrowing: dropped.length > 0 && confirmNarrowing,
        };
    try {
      const job = await send<JobRecord>("jobs/ingest", body);
      setJobId(job.id);
      onJobsChanged();
      void jobs.reload();
    } catch (e) {
      setError(e);
    }
  }

  async function sendUpload() {
    if (!files.length || !uploadName.trim()) return;
    setUploading(true);
    setError(null);
    try {
      // In batches, so no request is over the server's file or size limit.
      let result = { corpus: "" };
      for (const batch of batches(files)) {
        const form = new FormData();
        form.append("name", uploadName.trim());
        for (const file of batch) {
          const path = file.webkitRelativePath ? file.webkitRelativePath.split("/").slice(1).join("/") || file.name : file.name;
          form.append("files", file, path);
        }
        result = await upload<{ corpus: string }>("uploads", form);
      }
      setPicked([]);
      await corpora.reload();
      setCorpus(result.corpus);
    } catch (e) {
      setError(e);
    } finally {
      setUploading(false);
    }
  }

  const pickFiles = (list: FileList | null) => {
    // Only the files ingestion reads: the server refuses an upload holding another.
    const chosen = Array.from(list ?? []) as FileWithPath[];
    setPicked(chosen);
    const folder = chosen[0]?.webkitRelativePath?.split("/")[0];
    if (folder && !uploadName) setUploadName(folder);
  };

  // A run is incremental only with the doc-status registry on.
  const lede = status?.backend?.doc_status ? joinSentences([t("ingest.lede"), t("ingest.ledeIncremental")], t) : t("ingest.lede");

  return (
    <>
      <PageHead title={t("ingest.title")} lede={lede} />
      <div className="grid-2">
        <div className="stack">
          <Sheet title={t("ingest.corpus")} aside={<button className="button button-small" onClick={() => void corpora.reload()}>{t("common.refresh")}</button>}>
            <ErrorText error={corpora.error} />
            {corpora.data && !corpora.data.corpora.length ? (
              <Empty title={t("ingest.noCorpora")}>{t("ingest.noCorporaHelp")}</Empty>
            ) : null}
            <div className="stack" role="radiogroup" aria-label={t("ingest.corpus")} style={{ gap: 8 }}>
              {(corpora.data?.corpora ?? []).map((item) => (
                <label key={item.ref} className="source" style={{ cursor: "pointer", gridTemplateColumns: "auto 1fr", alignItems: "start", columnGap: 10, borderColor: corpus === item.ref ? "var(--trace)" : undefined }}>
                  <input type="radio" name="corpus" checked={corpus === item.ref} onChange={() => setCorpus(item.ref)} style={{ marginTop: 5, accentColor: "var(--trace)" }} />
                  <span className="stack" style={{ gap: 2 }}>
                    <span className="source-title mono">{item.name}</span>
                    <span className="field-help">
                      {t("ingest.corpusFiles", { count: item.files })} · {formatBytes(item.bytes, number)} ·{" "}
                      {Object.entries(item.extensions)
                        .map(([ext, n]) => `${ext} ${number(n)}`)
                        .join(", ")}
                      {item.unsupported ? ` · ${t("ingest.unsupported", { count: item.unsupported })}` : ""}
                    </span>
                    <span className="field-help">{t("ingest.modified", { when: date(item.modified) })}</span>
                  </span>
                </label>
              ))}
            </div>
            <div
              className={`dropzone${over ? " over" : ""}`}
              style={{ marginTop: 16 }}
              onDragOver={(e) => {
                e.preventDefault();
                setOver(true);
              }}
              onDragLeave={() => setOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setOver(false);
                pickFiles(e.dataTransfer.files);
              }}
            >
              <span className="field-label">{t("ingest.upload")}</span>
              <span className="field-help">{t("ingest.uploadHelp", { extensions: (corpora.data?.extensions ?? []).join(" ") })}</span>
              <div className="row">
                <label className="button button-small">
                  {t("ingest.chooseFolder")}
                  <input
                    type="file"
                    className="visually-hidden"
                    multiple
                    // The non-standard folder picker (typed by @types/react since 19.3.3).
                    webkitdirectory=""
                    onChange={(e) => pickFiles(e.target.files)}
                  />
                </label>
                <label className="button button-small">
                  {t("ingest.chooseFiles")}
                  <input type="file" className="visually-hidden" multiple onChange={(e) => pickFiles(e.target.files)} />
                </label>
                {files.length || skipped ? (
                  <span className="muted">
                    {[...(files.length ? [t("ingest.picked", { count: files.length })] : []), ...(skipped ? [t("ingest.unsupported", { count: skipped })] : [])].join(" · ")}
                  </span>
                ) : null}
              </div>
              <div className="row" style={{ width: "100%" }}>
                <label className="field" style={{ flex: "1 1 220px" }}>
                  <span className="field-label">{t("ingest.uploadName")}</span>
                  <input className="input mono" value={uploadName} onChange={(e) => setUploadName(e.target.value)} placeholder="my-corpus" />
                </label>
                <button className="button" style={{ alignSelf: "end" }} disabled={!files.length || !uploadName.trim() || uploading} onClick={() => void sendUpload()}>
                  {uploading ? t("ingest.uploading") : t("ingest.uploadButton")}
                </button>
              </div>
            </div>
          </Sheet>
          <Sheet title={t("ingest.methodologies")}>
            <div className="stack" style={{ gap: 10 }}>
              <span className="field-help">{t("ingest.methodologiesHelp")}</span>
              {holds && held.data ? (
                <span className="field-help">
                  {t("ingest.namespaceHolds", { namespace: held.data.namespace, methodologies: joinList(holds.map((m) => t(`methodology.${m}`)), t) })}
                </span>
              ) : null}
              <div className="stack" role="group" aria-label={t("ingest.methodologies")} style={{ gap: 6 }}>
                {METHODOLOGIES.map((name) => (
                  <label key={name} className="check">
                    <input
                      type="checkbox"
                      checked={chosen.includes(name)}
                      onChange={(e) => setMethodologies(e.target.checked ? [...chosen, name] : chosen.filter((m) => m !== name))}
                    />
                    <span>
                      <strong>{t(`methodology.${name}`)}</strong> <span className="field-help">{t(`methodology.help.${name}`)}</span>
                    </span>
                  </label>
                ))}
              </div>
              <details>
                <summary className="field-help">{t("ingest.advanced")}</summary>
                <div className="stack" style={{ marginTop: 10, gap: 10 }}>
                  <label className="field">
                    <span className="field-label">{t("ingest.indexValue")}</span>
                    <input className="input mono" value={indexValue} placeholder={namespace ?? status?.namespace ?? "default"} onChange={(e) => setIndexValue(e.target.value)} />
                    <span className="field-help">{t("ingest.indexValueHelp")}</span>
                  </label>
                  <label className="check">
                    <input type="checkbox" checked={reset} onChange={(e) => setReset(e.target.checked)} />
                    <span>
                      {t("ingest.reset")} <span className="field-help">{t("ingest.resetHelp")}</span>
                    </span>
                  </label>
                  <label className="check">
                    <input type="checkbox" checked={forceRebuild} onChange={(e) => setForceRebuild(e.target.checked)} />
                    <span>
                      {t("ingest.forceRebuild")} <span className="field-help">{t("ingest.forceRebuildHelp")}</span>
                    </span>
                  </label>
                  <label className="check">
                    <input type="checkbox" checked={confirmReset} onChange={(e) => setConfirmReset(e.target.checked)} />
                    <span>
                      {t("ingest.confirmReset")} <span className="field-help">{t("ingest.confirmResetHelp")}</span>
                    </span>
                  </label>
                  <label className="check">
                    <input type="checkbox" checked={confirmDeletions} onChange={(e) => setConfirmDeletions(e.target.checked)} />
                    <span>
                      {t("ingest.confirmDeletions")} <span className="field-help">{t("ingest.confirmDeletionsHelp")}</span>
                    </span>
                  </label>
                  <label className="check">
                    <input type="checkbox" checked={confirmIntegrity} onChange={(e) => setConfirmIntegrity(e.target.checked)} />
                    <span>
                      {t("ingest.confirmIntegrity")} <span className="field-help">{t("ingest.confirmIntegrityHelp")}</span>
                    </span>
                  </label>
                </div>
              </details>
              {!chosen.length ? <Notice tone="warn">{t("ingest.noMethodology")}</Notice> : null}
              {dropped.length && chosen.length && held.data ? (
                <Notice tone="warn" title={t("ingest.narrowingTitle", { namespace: held.data.namespace })}>
                  <p style={{ margin: "0 0 8px" }}>
                    {t("ingest.narrowingHelp", { namespace: held.data.namespace, methodologies: joinList(dropped.map((m) => t(`methodology.${m}`)), t) })}
                  </p>
                  <label className="check">
                    <input type="checkbox" checked={confirmNarrowing} onChange={(e) => setConfirmNarrowing(e.target.checked)} />
                    <span>{t("ingest.narrowingConfirm", { methodologies: joinList(dropped.map((m) => t(`methodology.${m}`)), t) })}</span>
                  </label>
                </Notice>
              ) : null}
              {held.data?.rebuild?.length ? (
                <Notice tone="warn" title={t("ingest.rebuildTitle", { namespace: held.data.namespace })}>
                  <ul style={{ margin: 0, paddingLeft: 18 }}>
                    {held.data.rebuild.map((reason) => (
                      <li key={`${reason.kind}-${reason.remedy}-${reason.settings.join(",")}`} title={reason.detail}>
                        {joinSentences([reasonText(reason, t), t(remedyKey(reason), { option: t("ingest.reset"), section: t("ingest.advanced") })], t)}
                        {reason.settings.length && !NAMES_ITS_ARTIFACT.has(reason.kind) ? <span className="field-help"> {reason.settings.join(", ")}</span> : null}
                      </li>
                    ))}
                  </ul>
                </Notice>
              ) : null}
              {error ? <Notice tone="bad">{errorMessage(t, error)}</Notice> : null}
              <div>
                <button className="button button-primary" disabled={!corpus || !chosen.length || !!active || (dropped.length > 0 && !confirmNarrowing)} onClick={() => void start()}>
                  {t("ingest.start")}
                </button>
                {!corpus ? <span className="field-help" style={{ marginLeft: 12 }}>{t("ingest.pickFirst")}</span> : null}
                {active ? <span className="field-help" style={{ marginLeft: 12 }}>{t("ingest.oneAtATime")}</span> : null}
              </div>
            </div>
          </Sheet>
        </div>
        <div className="stack">
          <Sheet title={t("ingest.run")}>
            {shownJob ? (
              <JobPanel
                key={shownJob}
                jobId={shownJob}
                onEnded={() => {
                  onJobsChanged();
                  void jobs.reload();
                  void held.reload();
                }}
              >
                {(job) => (
                  <>
                    {job.confirmation && job.status === "failed" ? (
                      <Notice tone="warn" title={t(questionTitle(job))}>
                        <p style={{ margin: "0 0 8px" }}>{t(`ingest.question.${job.confirmation}Help`)}</p>
                        <button className="button button-primary button-small" disabled={!!active} onClick={() => void start({ job, flag: `confirm_${job.confirmation}` })}>
                          {t(`ingest.answer.${job.confirmation}`)}
                        </button>
                      </Notice>
                    ) : null}
                    <BudgetNotice job={job} disabled={!!active} onResume={() => void start({ job })} />
                    <ResetAdvice job={job} disabled={!!active} onReset={() => void start({ job, flag: "reset" })} />
                    <IngestResult job={job} />
                  </>
                )}
              </JobPanel>
            ) : (
              <Empty title={t("ingest.noRunTitle")}>{t("ingest.noRun")}</Empty>
            )}
          </Sheet>
          <Sheet title={t("ingest.history")}>
            {!jobs.data ? (
              <Loading />
            ) : ingestJobs.length ? (
              <div className="table-wrap" tabIndex={0}>
                <table className="table">
                  <thead>
                    <tr>
                      <th>{t("job.started")}</th>
                      <th>{t("ingest.corpus")}</th>
                      <th>{t("job.statusLabel")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ingestJobs.slice(0, 12).map((job) => (
                      <tr key={job.id} aria-selected={job.id === shownJob}>
                        <td>
                          <button className="link-button" onClick={() => setJobId(job.id)}>
                            {date(job.created)}
                          </button>
                        </td>
                        <td className="mono">{String(job.params.corpus ?? "")}</td>
                        <td>
                          <span className="row" style={{ gap: 4 }}>
                            <JobStatusBadge job={job} />
                            <RunFlags job={job} />
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty title={t("ingest.noHistory")}>{t("ingest.noHistoryHelp")}</Empty>
            )}
          </Sheet>
        </div>
      </div>
    </>
  );
}

/** The reasons a reset applies that a finished ingestion reported for the
 * namespaces it wrote (its result's `rebuild_due`), one per kind. */
export function resetReasons(job: Pick<JobRecord, "result">): RebuildReason[] {
  const due = job.result?.rebuild_due;
  if (!due || typeof due !== "object") return [];
  const kinds = new Map<string, RebuildReason>();
  for (const reasons of Object.values(due as Record<string, unknown>)) {
    if (!Array.isArray(reasons)) continue;
    for (const reason of reasons as RebuildReason[]) {
      if (reason?.remedy === "reset" && !kinds.has(reason.kind)) kinds.set(reason.kind, reason);
    }
  }
  return [...kinds.values()];
}

/** The reasons whose next-run remedy has a sentence of its own: outdated
 * reports are written again by the next run (report_refresh), not by
 * "extracting or rebuilding". Those the stores cannot write again come with
 * remedy reset and take its sentence. */
const OWN_REMEDY = new Set<RebuildReason["kind"]>(["outdated_reports"]);
/** The reasons whose `settings` is the artifact their sentence names (the
 * community reports), not a setting to show. */
const NAMES_ITS_ARTIFACT = new Set<RebuildReason["kind"]>(["outdated_reports", "community_depths"]);

/** The catalog key of what applies `reason`. */
function remedyKey(reason: RebuildReason): string {
  return OWN_REMEDY.has(reason.kind) && reason.remedy === "next_run" ? `ingest.rebuildRemedy.${reason.kind}` : `ingest.rebuildRemedy.${reason.remedy}`;
}

/** Why `reason` is due, in the page's language; a kind this page has no
 * sentence for (a newer server's) by the server's own detail. */
function reasonText(reason: RebuildReason, t: (key: string) => string): string {
  const key = `ingest.rebuild.${reason.kind}`;
  const text = t(key);
  return text === key ? reason.detail : text;
}

/** A finished run that left its namespace due for a rebuild only a reset
 * applies: its reasons, and a button that starts it again with the
 * rebuild. Nothing for a run that was the rebuild. */
export function ResetAdvice({ job, disabled, onReset }: { job: Pick<JobRecord, "status" | "params" | "result">; disabled: boolean; onReset: () => void }) {
  const { t } = useI18n();
  const reasons = resetReasons(job);
  if (job.status !== "succeeded" || job.params?.reset || !reasons.length) return null;
  return (
    <Notice tone="warn" title={t("ingest.resetAdvisedTitle")}>
      <ul style={{ margin: "0 0 8px", paddingLeft: 18 }}>
        {reasons.map((reason) => (
          <li key={reason.kind} title={reason.detail}>
            {reasonText(reason, t)}
          </li>
        ))}
      </ul>
      <p style={{ margin: "0 0 8px" }}>{t("ingest.resetAdvised")}</p>
      <button className="button button-small" disabled={disabled} onClick={onReset}>
        {t("ingest.reset")}
      </button>
    </Notice>
  );
}

/** A run stopped at its budget (processing.max_run_model_calls or
 * processing.max_run_usd: error class limit_exceeded) kept its finished
 * stages and answered calls: running it again (the same corpus and
 * namespace, so the same pipeline id) resumes it. */
export function BudgetNotice({ job, disabled, onResume }: { job: Pick<JobRecord, "kind" | "status" | "result">; disabled: boolean; onResume: () => void }) {
  const { t } = useI18n();
  if (!isBudgetStop(job)) return null;
  return (
    <Notice tone="warn" title={t("ingest.budget.title")}>
      <p style={{ margin: "0 0 8px" }}>{t("ingest.budget.help")}</p>
      <button className="button button-primary button-small" disabled={disabled} onClick={onResume}>
        {t("ingest.budget.resume")}
      </button>
    </Notice>
  );
}

/** Documents processed, no entity extracted: none of them is in a graph. */
const REASON_KEYS = { settings: "Settings", corpus: "Corpus", cache: "Cache" } as const;

/** The title key of the question a failed ingestion stopped at: the
 * integrity question's names its reason (a record saved without one, the
 * generic title). */
export function questionTitle(job: Pick<JobRecord, "confirmation" | "confirmation_reason">): string {
  const reason = job.confirmation === "integrity" && job.confirmation_reason ? REASON_KEYS[job.confirmation_reason] : "";
  return `ingest.question.${job.confirmation ?? ""}${reason}`;
}

function extractedNothing(result: Record<string, unknown> | null): boolean {
  return !!result && Number(result.documents_processed ?? 0) > 0 && result.entities_extracted === 0;
}

/** An ended run's warn badges in Earlier runs: its warnings and an empty
 * extraction, so they show without opening the run. */
export function RunFlags({ job }: { job: JobRecord }) {
  const { t, number } = useI18n();
  if (job.status === "running") return null;
  const count = job.warnings?.count ?? 0;
  return (
    <>
      {extractedNothing(job.result) ? <span className="badge badge-warn">{t("ingest.result.noEntitiesTitle")}</span> : null}
      {count ? <span className="badge badge-warn">{`${t("ingest.result.warnings")} ${number(count)}`}</span> : null}
    </>
  );
}

/** A run's model calls: its result's usage, else (a run that stopped
 * before its result, as at its budget) the sum of its stages' calls, a
 * restored stage's being an earlier run's; undefined when none says. */
export function runModelCalls(job: Pick<JobRecord, "result" | "progress">): number | undefined {
  const usage = job.result?.token_usage as Record<string, number> | undefined;
  if (usage?.llm_calls != null) return usage.llm_calls;
  const stages = (job.progress?.stages ?? []).filter((s) => s.status !== "restored" && s.llm_calls != null);
  return stages.length ? stages.reduce((sum, s) => sum + (s.llm_calls ?? 0), 0) : undefined;
}

export function IngestResult({ job }: { job: JobRecord }) {
  const { t } = useI18n();
  const result = job.result as Record<string, unknown> | null;
  if (!result || job.status === "running") return null;
  const usage = (result.token_usage ?? {}) as Record<string, number>;
  const warnings = job.warnings ?? { count: 0, lines: [] };
  const noEntities = extractedNothing(result);
  return (
    <>
      {noEntities ? <Notice tone="warn" title={t("ingest.result.noEntitiesTitle")}>{t("ingest.result.noEntities")}</Notice> : null}
      <IngestCounts result={result} usage={{ ...usage, llm_calls: runModelCalls(job) as number }} cost={job.cost_usd ?? null} warnings={warnings.count} pipelineId={job.pipeline_id} />
      {warnings.lines.length ? (
        <details>
          <summary>{t("ingest.result.showWarnings")}</summary>
          <ul className="mono warnings-list">
            {warnings.lines.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </details>
      ) : null}
    </>
  );
}

function IngestCounts({
  result,
  usage,
  cost,
  warnings,
  pipelineId,
}: {
  result: Record<string, unknown>;
  usage: Record<string, number>;
  cost: number | null;
  warnings: number;
  pipelineId: string | null;
}) {
  const { t, number, usd } = useI18n();
  return (
    <dl className="kv">
      <dt>{t("ingest.result.pipeline")}</dt>
      <dd className="mono">{String(result.pipeline_id ?? pipelineId)}</dd>
      <dt>{t("ingest.result.failedDocuments")}</dt>
      <dd>{number(result.failed_documents as number)}</dd>
      <dt>{t("ingest.result.excluded")}</dt>
      <dd>{number(result.documents_excluded as number)}</dd>
      <dt>{t("ingest.result.calls")}</dt>
      <dd>{number(usage.llm_calls)}</dd>
      <dt>{t("ingest.result.tokens")}</dt>
      <dd>
        {number(usage.input_tokens)} / {number(usage.output_tokens)}
      </dd>
      {cost != null ? (
        <>
          <dt>{t("ingest.result.cost")}</dt>
          <dd>{usd(cost)}</dd>
        </>
      ) : null}
      <dt>{t("ingest.result.warnings")}</dt>
      <dd>{number(warnings)}</dd>
    </dl>
  );
}

/** Whether ingestion skips the file at `path` (relative to the folder
 * picked, its first segment): a segment that starts with "." or is
 * __pycache__, the loader's rule (is_excluded_source_path). */
export function hidden(path: string): boolean {
  return path
    .split("/")
    .slice(1)
    .some((part) => part.startsWith(".") || part === "__pycache__");
}

/** The ``files`` ingestion reads: not hidden, and with an extension in
 * ``extensions`` (any extension before the list loads). */
export function readable<T extends { name: string; webkitRelativePath?: string }>(files: T[], extensions: string[] | undefined): T[] {
  const known = new Set((extensions ?? []).map((e) => e.toLowerCase()));
  return files.filter((file) => {
    if (hidden(file.webkitRelativePath || `/${file.name}`)) return false;
    if (!known.size) return true;
    const dot = file.name.lastIndexOf(".");
    return dot > 0 && known.has(file.name.slice(dot).toLowerCase());
  });
}

// What one upload request carries at most (under the server's limits).
const BATCH_FILES = 500;
const BATCH_BYTES = 100 * 1024 * 1024;

/** ``files`` in batches of at most BATCH_FILES files and BATCH_BYTES. */
export function batches<T extends { size: number }>(files: T[]): T[][] {
  const out: T[][] = [];
  let current: T[] = [];
  let bytes = 0;
  for (const file of files) {
    if (current.length && (current.length >= BATCH_FILES || bytes + file.size > BATCH_BYTES)) {
      out.push(current);
      current = [];
      bytes = 0;
    }
    current.push(file);
    bytes += file.size;
  }
  if (current.length) out.push(current);
  return out;
}
