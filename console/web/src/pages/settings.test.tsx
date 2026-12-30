// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { I18nProvider } from "../i18n/i18n";
import { SettingsPage } from "./SettingsPage";

/** A file of two numbers. A review's text is the request it was made from,
 * so what a save writes names the edits it holds. */
let saved: string[];
let hold: { preview?: Promise<void>; save?: Promise<void> };

beforeEach(async () => {
  saved = [];
  hold = {};
  const schema = { type: "object", properties: { alpha: { type: "integer", default: 1 }, beta: { type: "integer", default: 1 } } };
  const view = { path: "c.yaml", writable: true, sha: "s", text: "alpha: 1\n", data: {}, secrets_in_file: [], parse_error: null, load_error: null, effective: { alpha: 1, beta: 1 }, methodologies: [], tracing_environment: {}, otel_installed: false };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const body = init?.body ? JSON.parse(String(init.body)) : null;
      let answer: unknown = String(url).includes("config/schema") ? schema : view;
      if (String(url).includes("config/preview")) {
        await hold.preview;
        answer = { text: JSON.stringify(body), diff: "+b\n", changed: true, valid: true, errors: [], warnings: [], unknown_keys: [], endpoint_changes: [] };
      } else if (String(url).includes("config/save")) {
        saved.push(body.text);
        await hold.save;
        answer = {};
      }
      return new Response(JSON.stringify(answer), { status: 200 });
    }),
  );
  render(
    <I18nProvider initial="en">
      <SettingsPage onSaved={() => undefined} />
    </I18nProvider>,
  );
  await screen.findByRole("textbox", { name: "alpha" });
});
afterEach(() => vi.unstubAllGlobals());

const set = (name: string, value: string) => {
  const input = screen.getByRole("textbox", { name });
  fireEvent.change(input, { target: { value } });
  fireEvent.blur(input);
};
const tab = (name: string) => fireEvent.click(screen.getByRole("tab", { name }));
const review = () => fireEvent.click(screen.getAllByRole("button", { name: "Review changes" }).at(0)!);
const save = async () => fireEvent.click(await screen.findByRole("button", { name: /^Save/ }));
const noSave = () => expect(screen.queryByRole("button", { name: /^Save/ })).not.toBeInTheDocument();
/** The pending fields the page lists. */
const pending = () => ["alpha", "beta"].filter((name) => screen.queryAllByText(name, { selector: ".list-plain .mono" }).length);

describe("an edit made after a review", () => {
  it("of a field needs a review of its own", async () => {
    set("alpha", "2");
    review();
    await screen.findByRole("button", { name: /^Save/ });
    set("beta", "3");
    noSave();
    review();
    await save();
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(saved).toEqual([JSON.stringify({ changes: [{ path: "alpha", value: 2 }, { path: "beta", value: 3 }] })]);
    expect(pending()).toEqual([]);
  });

  it("of the YAML needs a review of its own", async () => {
    tab("YAML");
    const box = screen.getByRole("textbox", { name: "YAML" });
    fireEvent.change(box, { target: { value: "alpha: 14\n" } });
    review();
    await screen.findByRole("button", { name: /^Save/ });
    fireEvent.change(box, { target: { value: "alpha: 16\n" } });
    noSave();
    review();
    await save();
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(saved).toEqual([JSON.stringify({ text: "alpha: 16\n" })]);
    expect(box).toHaveValue("alpha: 1\n"); // The file as it is read again.
  });

  it("while the review is on its way leaves nothing to save", async () => {
    let answer!: () => void;
    hold.preview = new Promise((resolve) => (answer = resolve));
    set("alpha", "2");
    review();
    set("beta", "3");
    await act(async () => answer());
    await waitFor(() => expect(screen.getByRole("button", { name: "Review changes" })).toBeEnabled());
    noSave();
    expect(pending()).toEqual(["alpha", "beta"]);
  });

  it("while the save is on its way stays pending", async () => {
    let answer!: () => void;
    hold.save = new Promise((resolve) => (answer = resolve));
    set("alpha", "2");
    review();
    await save();
    set("beta", "3");
    await act(async () => answer());
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(pending()).toContain("beta");
  });
});

describe("a save", () => {
  it("of the YAML keeps the fields' pending changes", async () => {
    set("beta", "3");
    tab("YAML");
    fireEvent.change(screen.getByRole("textbox", { name: "YAML" }), { target: { value: "alpha: 14\n" } });
    review();
    await save();
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(pending()).toEqual(["beta"]);
  });

  it("of the fields keeps the YAML as edited", async () => {
    tab("YAML");
    fireEvent.change(screen.getByRole("textbox", { name: "YAML" }), { target: { value: "alpha: 14\n" } });
    tab("Fields");
    set("beta", "3");
    review();
    await save();
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    tab("YAML");
    expect(screen.getByRole("textbox", { name: "YAML" })).toHaveValue("alpha: 14\n");
  });
});
