// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { I18nProvider } from "./i18n/i18n";
import { TrailProvider } from "./lib/trail";

// The step the top bar is at, set by each test (jsdom lays nothing out).
let step = 3;
vi.mock("./lib/useCompactNav", async (original) => ({
  ...(await original<typeof import("./lib/useCompactNav")>()),
  useCompactNav: () => step,
}));

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("the top bar's menu", () => {
  it("starts closed when the row folds again", () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ config_path: "c.yaml", namespace: "default", jobs: [], sample_questions: [], strategies: [] }), { status: 200 })),
    );
    const app = () => (
      <I18nProvider initial="en">
        <TrailProvider>
          <App />
        </TrailProvider>
      </I18nProvider>
    );
    step = 3;
    const { rerender } = render(app());
    const menu = screen.getByRole("button", { name: "Menu" });
    fireEvent.click(menu);
    expect(menu).toHaveAttribute("aria-expanded", "true");
    // Regression (rv27): unfolded, the hidden button kept the menu open,
    // and narrowing the window again reopened it.
    step = 0;
    rerender(app());
    step = 3;
    rerender(app());
    expect(screen.getByRole("button", { name: "Menu" })).toHaveAttribute("aria-expanded", "false");
  });
});

describe("the header's namespace picker", () => {
  it("offers the stores' namespaces and keeps the one picked", async () => {
    const fetched: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        fetched.push(String(url));
        const body = String(url).includes("/api/namespaces")
          ? { default: "default", namespaces: ["default", "v2"], listed: true }
          : String(url).includes("namespace/methodologies")
            ? { namespace: "v2", recorded: true, indexed: true, held: ["lightrag"], dropped: [], rebuild: [] }
            : { config_path: "c.yaml", namespace: "default", jobs: [], sample_questions: [], strategies: [] };
        return new Response(JSON.stringify(body), { status: 200 });
      }),
    );
    step = 0;
    render(
      <I18nProvider initial="en">
        <TrailProvider>
          <App />
        </TrailProvider>
      </I18nProvider>,
    );
    const picker = await screen.findByRole("combobox", { name: "Namespace" });
    await waitFor(() => expect(picker.querySelectorAll("option")).toHaveLength(2));
    expect(picker).toHaveValue("default");
    fireEvent.change(picker, { target: { value: "v2" } });
    expect(picker).toHaveValue("v2");
    expect(window.localStorage.getItem("console.namespace")).toBe("v2");
    await waitFor(() => expect(fetched.some((url) => url.includes("strategies?namespace=v2"))).toBe(true));
    // Picking the config's again forgets the choice.
    fireEvent.change(picker, { target: { value: "default" } });
    expect(window.localStorage.getItem("console.namespace")).toBeNull();
  });
});

describe("the conversation", () => {
  it("is kept while another page shows, with the answer that came meanwhile", async () => {
    let answer!: ReadableStreamDefaultController<Uint8Array>;
    const histories: unknown[] = [];
    const send = (event: object) => answer.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (String(url).endsWith("/api/ask")) {
          histories.push(JSON.parse(String(init?.body)).history);
          return new Response(new ReadableStream({ start: (controller) => void (answer = controller) }), { status: 200 });
        }
        if (String(url).includes("/api/config")) return new Response("{}", { status: 503 });
        const body = { config_path: "c.yaml", namespace: "default", jobs: [], sample_questions: ["Who ships parts?"], strategies: [], namespaces: ["default"], indexed: true };
        return new Response(JSON.stringify(body), { status: 200 });
      }),
    );
    step = 0;
    render(
      <I18nProvider initial="en">
        <TrailProvider>
          <App />
        </TrailProvider>
      </I18nProvider>,
    );
    fireEvent.click(await screen.findByText("Who ships parts?"));
    await waitFor(() => expect(histories).toEqual([null]));
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    expect(screen.queryByRole("heading", { level: 1, name: "Ask" })).not.toBeInTheDocument();
    send({ kind: "start", query_id: "q1", trace_id: null, trace_url: null });
    send({ kind: "result", answer: "Umbra Freight.", citations: [], unknown_citation_markers: [], sources: [], unpriced_models: [], processed_query: { entities: [] }, strategy: "local", namespace: "default", latency_seconds: 1 });
    answer.close();
    fireEvent.click(screen.getByRole("link", { name: "Ask" }));
    expect(await screen.findByText("Umbra Freight.")).toBeVisible();
    // A follow-up carries it.
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "And how fast?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    await waitFor(() => expect(histories).toHaveLength(2));
    expect(histories[1]).toEqual([
      { role: "user", content: "Who ships parts?" },
      { role: "assistant", content: "Umbra Freight." },
    ]);
  });
});

describe("the keyboard's place", () => {
  const place = () => document.activeElement as HTMLElement;
  const start = () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        // The answer never comes.
        if (String(url).endsWith("/api/ask")) return new Promise(() => undefined);
        const body = { config_path: "c.yaml", namespace: "default", jobs: [], sample_questions: ["Who ships parts?"], strategies: [], namespaces: ["default"], indexed: true };
        return new Response(JSON.stringify(body), { status: 200 });
      }),
    );
    window.history.pushState(null, "", "/ask");
    step = 0;
    render(
      <I18nProvider initial="en">
        <TrailProvider>
          <App />
        </TrailProvider>
      </I18nProvider>,
    );
  };
  const press = (control: HTMLElement) => {
    control.focus();
    fireEvent.click(control);
  };

  it("stays around a control its own action removes", async () => {
    start();
    const sample = await screen.findByRole("button", { name: "Who ships parts?" });
    press(sample);
    await waitFor(() => expect(sample).not.toBeInTheDocument());
    await waitFor(() => expect(place()).toHaveClass("thread"));
    // Then around the next one, not where the last was lost.
    press(screen.getByRole("button", { name: "New conversation" }));
    await waitFor(() => expect(place()).toHaveClass("page-head"));
  });

  it("stays around a control its own action disables", async () => {
    start();
    fireEvent.change(await screen.findByLabelText("Question"), { target: { value: "And how fast?" } });
    const ask = screen.getByRole("button", { name: "Ask" });
    press(ask);
    await waitFor(() => expect(ask).toBeDisabled());
    await waitFor(() => expect(place()).toContainElement(ask));
    expect(place()).toContainElement(screen.getByRole("button", { name: "Stop" }));
    expect(place()).not.toBe(document.body);
  });

  it("is left alone while the control is there", async () => {
    start();
    const box = await screen.findByLabelText("Question");
    box.focus();
    fireEvent.change(box, { target: { value: "And how fast?" } });
    fireEvent.keyDown(box, { key: "Enter" });
    await screen.findByRole("button", { name: "Stop" });
    expect(box).toHaveFocus();
  });
});
