// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { I18nProvider } from "../i18n/i18n";
import { SettingsPage } from "./SettingsPage";

/** Two numbers the file leaves unset, a limit it sets to 9, and a choice;
 * the last two may also be null. A review's text is the request it was made from,
 * so what a save writes names the edits it holds. */
let saved: string[];
let bases: string[];
let hold: { preview?: Promise<void>; save?: Promise<void>; edited?: { sha: string; text: string } };

beforeEach(async () => {
  saved = [];
  bases = [];
  hold = {};
  const schema = {
    type: "object",
    properties: {
      alpha: { type: "integer", default: 1 },
      beta: { type: "integer", default: 1 },
      limit: { anyOf: [{ type: "integer" }, { type: "null" }], default: 4 },
      route: { anyOf: [{ enum: ["near", "far"], type: "string" }, { type: "null" }], default: "near" },
    },
  };
  const view = { path: "c.yaml", writable: true, sha: "s", text: "alpha: 1\n", data: { limit: 9 }, secrets_in_file: [], parse_error: null, load_error: null, effective: { alpha: 1, beta: 1, limit: 9, route: "near" }, methodologies: [], tracing_environment: {}, otel_installed: false };
  // The file as it is on disk: a save changes its digest.
  let sha = "s0";
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const body = init?.body ? JSON.parse(String(init.body)) : null;
      let answer: unknown = String(url).includes("config/schema") ? schema : { ...view, sha, ...hold.edited };
      if (String(url).includes("config/preview")) {
        await hold.preview;
        answer = { text: JSON.stringify(body), diff: "+b\n", changed: true, valid: true, errors: [], warnings: [], unknown_keys: [], endpoint_changes: [] };
      } else if (String(url).includes("config/save")) {
        saved.push(body.text);
        bases.push(body.base_sha);
        await hold.save;
        sha = `s${saved.length}`;
        answer = { sha };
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
const pending = () => ["alpha", "beta", "limit", "route"].filter((name) => screen.queryAllByText(name, { selector: ".list-plain .mono" }).length);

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

describe("a field", () => {
  it("shows the file's value again once its change is undone", async () => {
    set("alpha", "2");
    expect(pending()).toEqual(["alpha"]);
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    const input = screen.getByRole("textbox", { name: "alpha" });
    expect(input).toHaveValue("1");
    // Passing through it changes nothing.
    fireEvent.focus(input);
    fireEvent.blur(input);
    expect(pending()).toEqual([]);
  });

  it("drops what it said of a value once its change is undone", async () => {
    set("alpha", "2");
    set("alpha", "two");
    expect(screen.getByRole("textbox", { name: "alpha" })).toBeInvalid();
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(screen.getByRole("textbox", { name: "alpha" })).toHaveValue("1");
    expect(screen.getByRole("textbox", { name: "alpha" })).toBeValid();
  });

  it("shows the file's value again once its clearing is undone", () => {
    set("limit", "");
    expect(screen.getByRole("textbox", { name: "limit" })).toHaveValue("");
    expect(pending()).toEqual(["limit"]);
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    const input = screen.getByRole("textbox", { name: "limit" });
    expect(input).toHaveValue("9");
    fireEvent.focus(input);
    fireEvent.blur(input);
    expect(pending()).toEqual([]);
  });

  it("shows the default it is set back to", async () => {
    fireEvent.click(screen.getByRole("button", { name: "Use the default" }));
    const input = screen.getByRole("textbox", { name: "limit" });
    expect(input).toHaveValue("4");
    fireEvent.focus(input);
    fireEvent.blur(input);
    review();
    await save();
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(saved).toEqual([JSON.stringify({ changes: [{ path: "limit", unset: true }] })]);
  });

  it("sends null for the choice of none, and shows it", async () => {
    const choice = screen.getByRole("combobox", { name: "route" });
    fireEvent.change(choice, { target: { value: "" } });
    expect(choice).toHaveValue("");
    review();
    await save();
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(saved).toEqual([JSON.stringify({ changes: [{ path: "route", value: null }] })]);
  });
});

describe("a save", () => {
  it("of a YAML draft names the file the draft was started from", async () => {
    tab("YAML");
    fireEvent.change(screen.getByRole("textbox", { name: "YAML" }), { target: { value: "alpha: 14\n" } });
    tab("Fields");
    set("beta", "3");
    review();
    await save();
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    tab("YAML");
    review();
    await save();
    await waitFor(() => expect(bases).toEqual(["s0", "s0"])); // Not "s1": the server refuses it.
  });

  it("is not refused again once the YAML draft is undone", async () => {
    tab("YAML");
    const box = screen.getByRole("textbox", { name: "YAML" });
    expect(screen.queryByRole("button", { name: "Undo" })).not.toBeInTheDocument();
    fireEvent.change(box, { target: { value: "alpha: 14\n" } });
    hold.edited = { sha: "s7", text: "alpha: 7\n" }; // Edited outside the console.
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(box).toHaveValue("alpha: 7\n"));
    fireEvent.change(box, { target: { value: "alpha: 15\n" } });
    review();
    await save();
    await waitFor(() => expect(bases).toEqual(["s7"]));
  });

  it("of the YAML makes the saved file the base of what was typed meanwhile", async () => {
    let answer!: () => void;
    hold.save = new Promise((resolve) => (answer = resolve));
    tab("YAML");
    const box = screen.getByRole("textbox", { name: "YAML" });
    fireEvent.change(box, { target: { value: "alpha: 14\n" } });
    review();
    await save();
    fireEvent.change(box, { target: { value: "alpha: 15\n" } });
    await act(async () => answer());
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    review();
    await save();
    await waitFor(() => expect(bases).toEqual(["s0", "s1"]));
  });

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
