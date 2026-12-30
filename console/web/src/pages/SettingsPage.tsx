// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { useMemo, useState } from "react";
import { ErrorText, Loading, Notice, PageHead, Sheet } from "../components/ui";
import { catalogOf, joinList, useI18n } from "../i18n/i18n";
import { errorMessage, get, send } from "../lib/api";
import { fieldsOf, flatten, parseValue, valueAt, type JsonSchema, type SchemaField } from "../lib/schema";
import { useApi } from "../lib/useApi";

/** A deprecated key a config sets: loaded into its replacements, unless it
 * disagrees with one the config also sets (``conflicts``: the load fails). */
interface DeprecatedKey {
  key: string;
  replacements: string[];
  conflicts?: string[];
  /** Each replacement's value with the key moved into it (a mapping merged
   * under the replacement's own entries), as the file loads. */
  values?: Record<string, unknown>;
  message: string;
  /** The release that removes the key. */
  removed_in: string;
}

/** A removed key a config sets, ignored (the reason in English). */
interface RemovedKey {
  key: string;
  reason: string;
  /** The reason's message, `settings.removedReason.<id>`. */
  reason_id?: string;
  message: string;
}

/** The page's wording of why a removed key is gone, else the server's
 * English (a reason a newer server adds). */
function removedReason(r: RemovedKey, t: (key: string) => string): { text: string; english: boolean } {
  const key = `settings.removedReason.${r.reason_id ?? ""}`;
  return r.reason_id && key in (catalogOf("en") ?? {}) ? { text: t(key), english: false } : { text: r.reason, english: true };
}

interface ConfigView {
  path: string | null;
  writable: boolean;
  sha: string;
  text: string | null;
  data: Record<string, unknown>;
  secrets_in_file: string[];
  parse_error: string | null;
  load_error: string | null;
  effective: Record<string, unknown> | null;
  methodologies: string[];
  tracing_environment: Record<string, boolean>;
  otel_installed: boolean;
  /** The deprecated and removed keys the file sets, shown on load. */
  deprecated_keys?: DeprecatedKey[];
  removed_keys?: RemovedKey[];
  /** The keys an environment variable sets (key -> variable): its value
   * wins over the file's. */
  environment_keys?: Record<string, string>;
  /** The variables that only fill a key the file leaves unset. */
  environment_fallbacks?: string[];
}

interface Preview {
  text: string;
  diff: string;
  changed: boolean;
  comments_dropped: boolean;
  valid: boolean;
  errors: string[];
  warnings: string[];
  unknown_keys: string[];
  deprecated_keys?: DeprecatedKey[];
  removed_keys?: RemovedKey[];
  endpoint_changes: { path: string; from: unknown; to: unknown }[];
  directory_changes?: { path: string; from: unknown; to: unknown }[];
  /** The changed keys an environment variable sets: no effect while it is. */
  environment_overrides?: { path: string; variable: string }[];
  environment_fills?: { path: string; variable: string }[];
}

/** A preview with the edits it was made from, of the YAML or the fields. */
interface Reviewed extends Preview {
  changes: Record<string, Change>;
  yaml: string | null;
  ofText: boolean;
}

interface Change {
  path: string;
  value?: unknown;
  unset?: boolean;
}

type Tab = "fields" | "yaml" | "methodologies" | "observability" | "effective";

export function SettingsPage({ onSaved }: { onSaved: () => void }) {
  const { t } = useI18n();
  const view = useApi(() => get<ConfigView>("config"), []);
  const schema = useApi(() => get<JsonSchema>("config/schema"), []);
  const [tab, setTab] = useState<Tab>("fields");
  const [changes, setChanges] = useState<Record<string, Change>>({});
  const [yaml, setYaml] = useState<string | null>(null);
  const [reviewed, setReviewed] = useState<Reviewed | null>(null);
  // Shown, and saved, only while those edits still stand.
  const preview = reviewed?.changes === changes && reviewed.yaml === yaml ? reviewed : null;
  const [previewing, setPreviewing] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saved, setSaved] = useState(false);
  const [endpointsConfirmed, setEndpointsConfirmed] = useState(false);
  const [directoriesConfirmed, setDirectoriesConfirmed] = useState(false);
  const fields = useMemo(() => (schema.data ? fieldsOf(schema.data) : []), [schema.data]);

  const setChange = (change: Change | null, path: string) =>
    setChanges((all) => {
      const next = { ...all };
      if (change) next[path] = change;
      else delete next[path];
      return next;
    });

  async function review(useText: boolean) {
    setPreviewing(true);
    setError(null);
    setSaved(false);
    setEndpointsConfirmed(false);
    setDirectoriesConfirmed(false);
    try {
      const made = await send<Preview>("config/preview", useText ? { text: yaml ?? view.data?.text ?? "" } : { changes: Object.values(changes) });
      setReviewed({ ...made, changes, yaml, ofText: useText });
    } catch (e) {
      setReviewed(null);
      setError(e);
    } finally {
      setPreviewing(false);
    }
  }

  async function save() {
    if (!preview || !view.data) return;
    setError(null);
    try {
      await send("config/save", {
        text: preview.text,
        base_sha: view.data.sha,
        confirm_endpoints: endpointsConfirmed ? (preview.endpoint_changes ?? []).map((c) => c.path) : [],
        confirm_directories: directoriesConfirmed ? (preview.directory_changes ?? []).map((c) => c.path) : [],
      });
      setSaved(true);
      // Only what it wrote is done: not the other tab's edits, nor one made meanwhile.
      if (preview.ofText) setYaml((now) => (now === preview.yaml ? null : now));
      else setChanges((now) => (now === preview.changes ? {} : now));
      setReviewed(null);
      await view.reload();
      onSaved();
    } catch (e) {
      setError(e);
    }
  }

  if (view.error || !view.data || !schema.data)
    return (
      <>
        <PageHead title={t("settings.title")} />
        {view.error ? <ErrorText error={view.error} /> : <Loading />}
      </>
    );
  const data = view.data;
  const pending = Object.keys(changes).length;
  // A deprecated or removed key a pending change unsets is removed, not reset.
  const goneKeys = new Set([...(data.deprecated_keys ?? []), ...(data.removed_keys ?? [])].map((k) => k.key));

  return (
    <>
      <PageHead
        title={t("settings.title")}
        lede={data.path ? t("settings.lede", { path: data.path }) : t("settings.ledeNoFile")}
      />
      {data.load_error ? (
        <Notice tone="bad" title={t("settings.loadError")}>
          {data.load_error}
        </Notice>
      ) : null}
      {data.secrets_in_file.length ? (
        <Notice tone="warn" title={t("settings.credentialsTitle")}>
          {t("settings.credentials", { keys: joinList(data.secrets_in_file, t) })}
        </Notice>
      ) : null}
      {saved ? <Notice tone="good" title={t("settings.saved")}>{t("settings.savedHelp")}</Notice> : null}
      <GoneKeys preview={data} pending={changes} onRemove={data.writable ? (key) => setChange({ path: key, unset: true }, key) : undefined} />
      <div className="grid-2" style={{ marginTop: 16 }}>
        <section className="sheet">
          <div className="tabs" role="tablist" aria-label={t("settings.sections")}>
            {(["fields", "yaml", "methodologies", "observability", "effective"] as Tab[]).map((name) => (
              <button key={name} role="tab" className="tab" aria-selected={tab === name} id={`settings-tab-${name}`} aria-controls="settings-panel" onClick={() => setTab(name)}>
                {t(`settings.tab.${name}`)}
              </button>
            ))}
          </div>
          <div className="sheet-body" role="tabpanel" id="settings-panel" aria-labelledby={`settings-tab-${tab}`}>
            {tab === "fields" ? <FieldsEditor fields={fields} data={data} changes={changes} setChange={setChange} /> : null}
            {tab === "yaml" ? (
              data.text === null ? (
                <Notice tone="warn">{t("settings.yamlHidden")}</Notice>
              ) : (
                <div className="stack">
                  <label className="visually-hidden" htmlFor="yaml">
                    {t("settings.tab.yaml")}
                  </label>
                  <textarea id="yaml" className="textarea mono" rows={22} spellCheck={false} value={yaml ?? data.text} onChange={(e) => setYaml(e.target.value)} />
                  <div className="row">
                    <button className="button button-primary" disabled={!data.writable || previewing} onClick={() => void review(true)}>
                      {t("settings.review")}
                    </button>
                    <span className="field-help">{t("settings.yamlHelp")}</span>
                  </div>
                </div>
              )
            ) : null}
            {tab === "methodologies" ? <MethodologyPanel data={data} changes={changes} setChange={setChange} /> : null}
            {tab === "observability" ? <ObservabilityPanel data={data} changes={changes} setChange={setChange} /> : null}
            {tab === "effective" ? (
              <div className="stack">
                <p className="field-help" style={{ margin: 0 }}>
                  {t("settings.effectiveHelp")}
                </p>
                <pre className="diff" tabIndex={0}>{JSON.stringify(data.effective, null, 2)}</pre>
              </div>
            ) : null}
          </div>
        </section>
        <div className="stack">
          <Sheet title={t("settings.pending")} aside={pending ? <span className="badge badge-trace">{t("settings.changes", { count: pending })}</span> : null}>
            {pending ? (
              <ul className="list-plain">
                {Object.values(changes).map((c) => (
                  <li key={c.path} className="row" style={{ justifyContent: "space-between" }}>
                    <span className="mono">{c.path}</span>
                    <span className="mono muted">{c.unset ? (goneKeys.has(c.path) ? t("settings.removeKey") : t("settings.unset")) : JSON.stringify(c.value)}</span>
                    <button className="link-button" onClick={() => setChange(null, c.path)}>
                      {t("settings.undo")}
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="muted" style={{ margin: 0 }}>
                {t("settings.noChanges")}
              </p>
            )}
            <div className="row" style={{ marginTop: 12 }}>
              <button className="button button-primary" disabled={!pending || previewing || !data.writable} onClick={() => void review(false)}>
                {t("settings.review")}
              </button>
              {!data.writable ? <span className="field-help">{t("settings.notWritable")}</span> : null}
            </div>
          </Sheet>
          {error ? <Notice tone="bad" title={t("settings.refused")}>{errorMessage(t, error)}</Notice> : null}
          {preview ? (
            <Sheet title={t("settings.diff")}>
              <div className="stack">
                {preview.valid ? (
                  <Notice tone="good" title={t("settings.valid")} />
                ) : (
                  <Notice tone="bad" title={t("settings.invalid")}>
                    <ul style={{ margin: 0, paddingLeft: 18 }}>
                      {preview.errors.map((e) => (
                        <li key={e}>{e}</li>
                      ))}
                    </ul>
                  </Notice>
                )}
                {preview.warnings.length ? (
                  <Notice tone="warn" title={t("settings.warnings")}>
                    <ul style={{ margin: 0, paddingLeft: 18 }}>
                      {preview.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  </Notice>
                ) : null}
                <GoneKeys preview={preview} />
                {(preview.environment_overrides ?? []).length ? (
                  <Notice tone="warn" title={t("settings.environmentOverridesTitle")}>
                    <ul style={{ margin: "0 0 8px", paddingLeft: 18 }}>
                      {(preview.environment_overrides ?? []).map((o) => (
                        <li key={o.path} className="mono">
                          {o.path} ({o.variable})
                        </li>
                      ))}
                    </ul>
                    <p style={{ margin: 0 }}>{t("settings.environmentOverridesHelp")}</p>
                  </Notice>
                ) : null}
                {(preview.environment_fills ?? []).length ? (
                  <Notice tone="warn" title={t("settings.environmentFillsTitle")}>
                    <ul style={{ margin: "0 0 8px", paddingLeft: 18 }}>
                      {(preview.environment_fills ?? []).map((o) => (
                        <li key={o.path} className="mono">
                          {o.path} ({o.variable})
                        </li>
                      ))}
                    </ul>
                    <p style={{ margin: 0 }}>{t("settings.environmentFillsHelp")}</p>
                  </Notice>
                ) : null}
                {preview.comments_dropped ? <Notice tone="warn">{t("settings.commentsDropped")}</Notice> : null}
                {(preview.endpoint_changes ?? []).length ? (
                  <Notice tone="warn" title={t("settings.endpointsTitle")}>
                    <ul style={{ margin: "0 0 8px", paddingLeft: 18 }}>
                      {(preview.endpoint_changes ?? []).map((c) => (
                        <li key={c.path} className="mono">
                          {c.path}: {JSON.stringify(c.from ?? null)} → {JSON.stringify(c.to ?? null)}
                        </li>
                      ))}
                    </ul>
                    <label className="check">
                      <input type="checkbox" checked={endpointsConfirmed} onChange={(e) => setEndpointsConfirmed(e.target.checked)} />
                      <span>{t("settings.endpointsConfirm")}</span>
                    </label>
                  </Notice>
                ) : null}
                {(preview.directory_changes ?? []).length ? (
                  <Notice tone="warn" title={t("settings.directoriesTitle")}>
                    <ul style={{ margin: "0 0 8px", paddingLeft: 18 }}>
                      {(preview.directory_changes ?? []).map((c) => (
                        <li key={c.path} className="mono">
                          {c.path}: {JSON.stringify(c.from ?? null)} → {JSON.stringify(c.to ?? null)}
                        </li>
                      ))}
                    </ul>
                    <p style={{ margin: "0 0 8px" }}>{t("settings.directoriesHelp")}</p>
                    <label className="check">
                      <input type="checkbox" checked={directoriesConfirmed} onChange={(e) => setDirectoriesConfirmed(e.target.checked)} />
                      <span>{t("settings.directoriesConfirm")}</span>
                    </label>
                  </Notice>
                ) : null}
                <Diff text={preview.diff} />
                <div className="row">
                  <button
                    className="button button-primary"
                    disabled={
                      !preview.valid ||
                      !preview.changed ||
                      ((preview.endpoint_changes ?? []).length > 0 && !endpointsConfirmed) ||
                      ((preview.directory_changes ?? []).length > 0 && !directoriesConfirmed)
                    }
                    onClick={() => void save()}
                  >
                    {t("settings.save", { file: data.path?.split("/").pop() ?? "config" })}
                  </button>
                  <button className="button" onClick={() => setReviewed(null)}>
                    {t("settings.keepEditing")}
                  </button>
                </div>
              </div>
            </Sheet>
          ) : null}
        </div>
      </div>
    </>
  );
}

function Diff({ text }: { text: string }) {
  const { t } = useI18n();
  if (!text) return <p className="muted">{t("settings.noDiff")}</p>;
  return (
    <pre className="diff" tabIndex={0} aria-label={t("settings.diff")}>
      {text.split("\n").map((line, i) => {
        const cls = line.startsWith("+++") || line.startsWith("---") ? "hunk" : line.startsWith("+") ? "add" : line.startsWith("-") ? "del" : line.startsWith("@@") ? "hunk" : undefined;
        return (
          <span key={i} className={cls}>
            {line}
            {"\n"}
          </span>
        );
      })}
    </pre>
  );
}

function FieldsEditor({
  fields,
  data,
  changes,
  setChange,
}: {
  fields: SchemaField[];
  data: ConfigView;
  changes: Record<string, Change>;
  setChange: (c: Change | null, path: string) => void;
}) {
  const { t } = useI18n();
  const [query, setQuery] = useState("");
  const all = useMemo(() => flatten(fields), [fields]);
  const q = query.trim().toLowerCase();
  const matches = q ? all.filter((f) => f.path.toLowerCase().includes(q) || f.description.toLowerCase().includes(q)).slice(0, 60) : [];
  return (
    <div className="stack">
      <label className="field">
        <span className="field-label">{t("settings.find")}</span>
        <input className="input" type="search" value={query} placeholder="search.top_k, rerank, language…" onChange={(e) => setQuery(e.target.value)} />
      </label>
      <div className="config-tree" tabIndex={0} aria-label={t("settings.tab.fields")}>
        {q ? (
          matches.length ? (
            matches.map((f) => <FieldEditor key={f.path} field={f} data={data} change={changes[f.path]} setChange={setChange} showPath />)
          ) : (
            <p className="muted">{t("settings.noMatch")}</p>
          )
        ) : (
          fields.map((f) => <Node key={f.path} field={f} data={data} changes={changes} setChange={setChange} />)
        )}
      </div>
    </div>
  );
}

function Node({ field, data, changes, setChange }: { field: SchemaField; data: ConfigView; changes: Record<string, Change>; setChange: (c: Change | null, path: string) => void }) {
  const [open, setOpen] = useState(false);
  if (field.kind !== "section") return <FieldEditor field={field} data={data} change={changes[field.path]} setChange={setChange} />;
  const changed = Object.keys(changes).some((p) => p.startsWith(`${field.path}.`));
  return (
    <details className="config-section" onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary title={field.description}>
        {field.key}
        {changed ? " •" : ""}
      </summary>
      {open ? field.children.map((child) => <Node key={child.path} field={child} data={data} changes={changes} setChange={setChange} />) : null}
    </details>
  );
}

function display(value: unknown): string {
  if (value === undefined) return "";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function FieldEditor({
  field,
  data,
  change,
  setChange,
  showPath = false,
}: {
  field: SchemaField;
  data: ConfigView;
  change?: Change;
  setChange: (c: Change | null, path: string) => void;
  showPath?: boolean;
}) {
  const { t } = useI18n();
  const inFile = valueAt(data.data, field.path);
  const effective = valueAt(data.effective, field.path);
  // A deprecated key the file sets loads into this field: the value in force
  // is its value (merged under the field's own entries for a mapping), not
  // the default or the field's entries alone, so the field starts from it and
  // an edit saves what the file loads.
  const feeder = (data.deprecated_keys ?? []).find((d) => d.replacements.includes(field.path));
  const fromFile = feeder?.values && field.path in feeder.values ? feeder.values[field.path] : inFile;
  const current = change ? (change.unset ? undefined : change.value) : fromFile;
  // An environment variable that sets this field, or a key of its mapping,
  // wins over the file.
  const variable = Object.entries(data.environment_keys ?? {}).find(([key]) => key === field.path || key.startsWith(`${field.path}.`))?.[1];
  const [text, setText] = useState(display(current ?? effective));
  const [problem, setProblem] = useState<string | null>(null);
  const id = `field-${field.path}`;

  const commit = (value: unknown) => {
    if (JSON.stringify(value) === JSON.stringify(fromFile)) setChange(null, field.path);
    else setChange({ path: field.path, value }, field.path);
  };

  let editor;
  if (field.kind === "secret") {
    editor = <span className="field-help">{t("settings.credentialField")}</span>;
  } else if (field.kind === "boolean") {
    editor = (
      <label className="check">
        <input id={id} type="checkbox" checked={Boolean(current ?? effective)} onChange={(e) => commit(e.target.checked)} />
        <span>{current ?? effective ? t("settings.on") : t("settings.off")}</span>
      </label>
    );
  } else if (field.kind === "enum") {
    editor = (
      <select id={id} className="select" value={display(current ?? effective)} onChange={(e) => commit(field.options.find((o) => display(o) === e.target.value) ?? e.target.value)}>
        {field.nullable ? <option value="">{t("settings.none")}</option> : null}
        {field.options.map((o) => (
          <option key={display(o)} value={display(o)}>
            {display(o)}
          </option>
        ))}
      </select>
    );
  } else {
    editor = (
      <input
        id={id}
        className="input mono"
        value={text}
        aria-invalid={problem ? true : undefined}
        aria-describedby={problem ? `${id}-error` : undefined}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => {
          if (text === display(current ?? effective)) return;
          const parsed = parseValue(field, text);
          if (parsed.error) setProblem(parsed.error);
          else {
            setProblem(null);
            commit(parsed.value);
          }
        }}
      />
    );
  }

  return (
    <div className={`config-field${change ? " changed" : ""}`}>
      <label className="config-key" htmlFor={id}>
        {showPath ? field.path : field.key}
      </label>
      {editor}
      {problem ? (
        <span className="field-help" id={`${id}-error`} style={{ color: "var(--bad)" }}>
          {t(problem)}
        </span>
      ) : null}
      {field.description ? <span className="field-help">{field.description}</span> : null}
      <span className="id">
        {[inFile !== undefined ? t("settings.inFile") : null, feeder ? t("settings.setByDeprecated", { key: feeder.key }) : null].filter(Boolean).join(" · ") || t("settings.fromDefault")}
        {variable ? ` · ${t((data.environment_fallbacks ?? []).includes(variable) ? "settings.setByEnvironmentFallback" : "settings.setByEnvironment", { variable })}` : ""}
        {field.hasDefault ? ` · ${t("settings.default", { value: display(field.defaultValue) || "∅" })}` : ""}
        {/* A field only a deprecated key feeds is reset too: the server
            retires the key, else its value stayed in force. */}
        {(inFile !== undefined || feeder) && field.kind !== "secret" ? (
          <>
            {" · "}
            <button className="link-button" onClick={() => setChange({ path: field.path, unset: true }, field.path)}>
              {t("settings.reset")}
            </button>
          </>
        ) : null}
      </span>
    </div>
  );
}

function MethodologyPanel({ data, changes, setChange }: { data: ConfigView; changes: Record<string, Change>; setChange: (c: Change | null, path: string) => void }) {
  const { t } = useI18n();
  const path = "indexing.methodologies";
  const inFile = valueAt(data.data, path) as string[] | undefined;
  const current = (changes[path]?.value as string[] | undefined) ?? inFile ?? (valueAt(data.effective, path) as string[] | undefined) ?? [];
  return (
    <div className="stack">
      <p className="field-help" style={{ margin: 0 }}>
        {t("settings.methodologiesHelp")}
      </p>
      {data.methodologies.map((m) => {
        return (
          <label key={m} className="check">
            <input
              type="checkbox"
              checked={current.includes(m)}
              onChange={(e) => {
                const next = e.target.checked ? [...current, m] : current.filter((x) => x !== m);
                if (JSON.stringify(next) === JSON.stringify(inFile)) setChange(null, path);
                else setChange({ path, value: next }, path);
              }}
            />
            <span>
              <strong>{t(`methodology.${m}`)}</strong> <span className="field-help">{t(`methodology.help.${m}`)}</span>
            </span>
          </label>
        );
      })}
      <Notice>{t("settings.methodologyRebuild")}</Notice>
    </div>
  );
}

function ObservabilityPanel({ data, changes, setChange }: { data: ConfigView; changes: Record<string, Change>; setChange: (c: Change | null, path: string) => void }) {
  const { t } = useI18n();
  const value = (key: string) => (changes[`observability.${key}`]?.value ?? valueAt(data.data, `observability.${key}`) ?? valueAt(data.effective, `observability.${key}`)) as unknown;
  const set = (key: string, v: unknown) => {
    const path = `observability.${key}`;
    if (JSON.stringify(v) === JSON.stringify(valueAt(data.data, path))) setChange(null, path);
    else setChange({ path, value: v }, path);
  };
  return (
    <div className="stack">
      <p className="field-help" style={{ margin: 0 }}>
        {t("settings.observabilityHelp")}
      </p>
      {!data.otel_installed ? <Notice tone="warn">{t("settings.otelMissing")}</Notice> : null}
      <label className="check">
        <input type="checkbox" checked={Boolean(value("enabled"))} onChange={(e) => set("enabled", e.target.checked)} />
        <span>{t("settings.tracingOn")}</span>
      </label>
      <label className="field">
        <span className="field-label">{t("settings.backend")}</span>
        <select className="select" value={String(value("backend") ?? "none")} onChange={(e) => set("backend", e.target.value)}>
          {["none", "otlp", "langfuse", "phoenix"].map((b) => (
            <option key={b}>{b}</option>
          ))}
        </select>
      </label>
      <label className="check">
        <input type="checkbox" checked={Boolean(value("capture_content"))} onChange={(e) => set("capture_content", e.target.checked)} />
        <span>
          {t("settings.captureContent")} <span className="field-help">{t("settings.captureContentHelp")}</span>
        </span>
      </label>
      <div>
        <h3 className="field-label" style={{ margin: "8px 0" }}>
          {t("settings.environment")}
        </h3>
        <table className="table">
          <tbody>
            {Object.entries(data.tracing_environment).map(([name, set]) => (
              <tr key={name}>
                <td className="mono">{name}</td>
                <td>{set ? <span className="badge badge-good">{t("settings.envSet")}</span> : <span className="badge">{t("settings.envUnset")}</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="field-help">{t("settings.environmentHelp")}</p>
      </div>
    </div>
  );
}

/** The deprecated and removed keys a config sets (the file on load, or a
 * previewed edit), in the page's language: the loader warns of them only in
 * the server log. */
export function GoneKeys({
  preview,
  pending = {},
  onRemove,
}: {
  preview: Pick<Preview, "deprecated_keys" | "removed_keys">;
  /** The pending changes, by key: a key being removed has no Remove. */
  pending?: Record<string, Change>;
  /** Remove a key (a deprecated one's value moves into its replacements,
   * on the server); none in a review. */
  onRemove?: (key: string) => void;
}) {
  const { t } = useI18n();
  const deprecated = preview.deprecated_keys ?? [];
  const removed = preview.removed_keys ?? [];
  if (!deprecated.length && !removed.length) return null;
  return (
    <Notice tone="warn" title={t("settings.goneKeysTitle")}>
      <ul style={{ margin: 0, paddingLeft: 18 }}>
        {deprecated.map((d) => (
          <li key={d.key}>
            {t("settings.deprecatedKey", {
              key: d.key,
              replacements: joinList(d.replacements, t),
              removedIn: d.removed_in,
              count: d.replacements.length,
            })}
            {d.conflicts?.length ? (
              <>
                {t("common.sentenceSeparator")}
                <strong>{t("settings.deprecatedConflict", { key: d.key, conflicts: joinList(d.conflicts, t) })}</strong>
              </>
            ) : null}
            <RemoveKey keyPath={d.key} label={t("settings.removeDeprecatedLabel", { key: d.key })} pending={pending} onRemove={onRemove} />
          </li>
        ))}
        {removed.map((r) => {
          const reason = removedReason(r, t);
          return (
          <li key={r.key}>
            {t("settings.removedKey", { key: r.key })}{" "}
            <span className="muted" lang={reason.english ? "en" : undefined}>
              {reason.text}
            </span>
            <RemoveKey keyPath={r.key} label={t("settings.removeRemovedLabel", { key: r.key })} pending={pending} onRemove={onRemove} />
          </li>
          );
        })}
      </ul>
    </Notice>
  );
}

function RemoveKey({ keyPath, label, pending, onRemove }: { keyPath: string; label: string; pending: Record<string, Change>; onRemove?: (key: string) => void }) {
  const { t } = useI18n();
  if (!onRemove || pending[keyPath]) return null;
  return (
    <>
      {" "}
      <button className="link-button" aria-label={label} title={label} onClick={() => onRemove(keyPath)}>
        {t("settings.removeKey")}
      </button>
    </>
  );
}
