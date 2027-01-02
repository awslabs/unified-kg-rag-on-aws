// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { higherIsBetter, MetricName } from "../components/charts";
import { I18nProvider } from "../i18n/i18n";
import { TrailProvider } from "../lib/trail";
import type { QuestionScores, Status, StrategyInfo } from "../lib/types";
import { EvaluatePage, outcomeOf, QuestionTable } from "./EvaluatePage";

const renderIn = (ui: ReactElement) => render(<I18nProvider initial="en">{ui}</I18nProvider>);

const view: QuestionScores = {
  metric: "answer_match/answer_contains",
  strategies: ["local", "mix"],
  questions: [
    { id: "q1", question: "Who ships parts?", ground_truth: "Vendor", scores: { local: 1, mix: 0 }, answers: { local: { text: "Vendor ships them.", error: null, declined: 0, repeats: 1 }, mix: { text: "Buyer.", error: null, declined: 0, repeats: 1 } } },
    { id: "q2", question: "Who pays?", ground_truth: "Buyer", scores: { local: 0, mix: 1 }, answers: { local: { text: "Nobody.", error: null, declined: 0, repeats: 1 }, mix: { text: "Buyer pays.", error: null, declined: 0, repeats: 1 } } },
    { id: "q3", question: "When?", ground_truth: "May", scores: { local: 1 }, answers: { local: { text: "In May.", error: null, declined: 0, repeats: 1 }, mix: { text: "", error: "timed out", declined: 0, repeats: 0 } } },
  ],
};

afterEach(() => vi.unstubAllGlobals());

describe("metric directions", () => {
  it("knows the rates where lower is better and the diagnostics", () => {
    expect(higherIsBetter("answer_match/token_f1")).toBe(true);
    expect(higherIsBetter("assertion/assertion_contradiction_rate")).toBe(false);
    expect(higherIsBetter("assertion/negative_assertion_violation_rate")).toBe(false);
    expect(higherIsBetter("retrieval/attributable_fraction")).toBeNull();
    expect(higherIsBetter("usage/cost_usd")).toBe(false);
  });

  it("describes a metric and its direction on hover", () => {
    const { container } = renderIn(<MetricName metric="retrieval/mrr" />);
    const name = container.querySelector(".metric-name") as HTMLElement;
    expect(name.title).toBe("Reciprocal rank of the first reference file among the reported sources. Higher is better.");
    expect(within(name).getByText("↑")).toBeInTheDocument();
  });

  it("calls a question's outcome by the metric's direction", () => {
    expect(outcomeOf("answer_match/token_f1", 0.5, 0.2)).toBe("win");
    expect(outcomeOf("assertion/assertion_contradiction_rate", 0.5, 0.2)).toBe("loss");
    expect(outcomeOf("answer_match/token_f1", 0.2, 0.2)).toBe("tie");
    expect(outcomeOf("answer_match/token_f1", undefined, 0.2)).toBeNull();
  });
});

describe("QuestionTable", () => {
  it("reads the questions once opened, filters by outcome and opens the answers side by side", async () => {
    const fetched = vi.fn(async (_url: string) => new Response(JSON.stringify(view), { status: 200 }));
    vi.stubGlobal("fetch", fetched);
    const { container } = renderIn(<QuestionTable refName="outputs:run" candidate="mix" baseline="local" />);
    expect(fetched).not.toHaveBeenCalled();
    const details = container.querySelector("details") as HTMLDetailsElement;
    details.open = true;
    fireEvent(details, new Event("toggle"));
    await waitFor(() => expect(screen.getByText("Who ships parts?")).toBeInTheDocument());
    expect(String(fetched.mock.calls[0]?.[0])).toContain("evaluations/questions?ref=outputs%3Arun");
    fireEvent.click(screen.getByRole("button", { name: "Loss 1" }));
    expect(screen.getByText("Who ships parts?")).toBeInTheDocument();
    expect(screen.queryByText("Who pays?")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "All 3" }));
    fireEvent.click(screen.getByRole("button", { name: "When?" }));
    expect(screen.getByText("In May.")).toBeInTheDocument();
    expect(screen.getByText("The answer failed: timed out")).toBeInTheDocument();
    expect(screen.getByText("May")).toBeInTheDocument();
  });

  it("reads a question marked unanswerable by whether each answer declined", async () => {
    const unanswerable: QuestionScores = {
      ...view,
      questions: [
        { id: "q4", question: "Who audits the moon?", ground_truth: "", unanswerable: true, scores: {}, answers: { local: { text: "I cannot tell.", error: null, declined: 1, repeats: 1 }, mix: { text: "The Vendor.", error: null, declined: 0, repeats: 1 } } },
      ],
    };
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(unanswerable), { status: 200 })));
    const { container } = renderIn(<QuestionTable refName="outputs:run" candidate="mix" baseline="local" />);
    const details = container.querySelector("details") as HTMLDetailsElement;
    details.open = true;
    fireEvent(details, new Event("toggle"));
    await waitFor(() => expect(screen.getByText("Who audits the moon?")).toBeInTheDocument());
    // The scores' cells say how each did instead of an empty dash.
    const cells = [...container.querySelectorAll("tbody tr td.num")].map((td) => td.textContent);
    expect(cells).toEqual(["declined", "did not decline"]);
    fireEvent.click(screen.getByRole("button", { name: "Who audits the moon?" }));
    expect(screen.getByText("Should decline: the question is marked unanswerable.")).toBeInTheDocument();
    expect(container.querySelectorAll(".answers-side .badge-good")).toHaveLength(1);
    expect(container.querySelectorAll(".answers-side .badge-bad")).toHaveLength(1);
    // Its outcome is read from the declines: mix declined less than local.
    expect(screen.getByRole("button", { name: "Loss 1" })).toBeInTheDocument();
  });

  it("reads declines over every repeat and compares their shares", async () => {
    const repeated: QuestionScores = {
      ...view,
      questions: [
        { id: "q5", question: "Who audits the sun?", ground_truth: "", unanswerable: true, scores: {}, answers: { local: { text: "The Vendor.", error: null, declined: 1, repeats: 3 }, mix: { text: "The Buyer.", error: null, declined: 2, repeats: 3 } } },
      ],
    };
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(repeated), { status: 200 })));
    const { container } = renderIn(<QuestionTable refName="outputs:run" candidate="mix" baseline="local" />);
    const details = container.querySelector("details") as HTMLDetailsElement;
    details.open = true;
    fireEvent(details, new Event("toggle"));
    await waitFor(() => expect(screen.getByText("Who audits the sun?")).toBeInTheDocument());
    const cells = [...container.querySelectorAll("tbody tr td.num")].map((td) => td.textContent);
    expect(cells).toEqual(["declined 1/3", "declined 2/3"]);
    expect(screen.getByRole("button", { name: "Win 1" })).toBeInTheDocument();
  });
});

describe("the strategies an evaluation starts with", () => {
  const info = (name: string, methodology: string, available: boolean) => ({ name, methodology, routable: true, available, reason: available ? null : "not indexed" });
  // A namespace without graphrag (indexing.methodologies: [lightrag, hipporag]).
  const noGraphrag = [
    { name: "auto", methodology: null, routable: false, available: true, reason: null },
    info("local", "graphrag", false),
    info("global", "graphrag", false),
    info("mix", "lightrag", true),
    info("naive", "lightrag", true),
    info("ppr", "hipporag", true),
  ];
  const both = [info("local", "graphrag", true), info("mix", "lightrag", true), info("naive", "lightrag", true)];
  const status = { config_path: "c.yaml", namespace: "default", jobs: [] } as unknown as Status;

  function serve(byNamespace: Record<string, StrategyInfo[]>) {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (init?.method === "POST") return new Response(JSON.stringify({ id: "j1", kind: "evaluate", status: "running" }), { status: 200 });
        const [path, query] = String(url).replace(/^\/api\//, "").split("?");
        const answers: Record<string, unknown> = {
          datasets: { datasets: [{ ref: "dataset:a", name: "a", items: 1 }] },
          "datasets/preview": { items: 1, unanswerable: 0, feeds: {}, sample: [] },
          evaluations: { runs: [] },
          jobs: { jobs: [] },
          strategies: { strategies: byNamespace[new URLSearchParams(query).get("namespace") ?? ""] ?? [] },
        };
        return new Response(JSON.stringify(answers[path!] ?? {}), { status: 200 });
      }),
    );
  }
  const pressed = () => screen.getAllByRole("button", { pressed: true }).map((b) => b.textContent);
  const sent = () =>
    (fetch as unknown as { mock: { calls: [string, RequestInit?][] } }).mock.calls
      .filter(([, init]) => init?.method === "POST")
      .map(([, init]) => JSON.parse(String(init!.body)) as { strategies: string[] });
  const page = (namespace: string) => (
    <I18nProvider initial="en">
      <TrailProvider>
        <EvaluatePage status={status} namespace={namespace} onJobsChanged={() => undefined} />
      </TrailProvider>
    </I18nProvider>
  );
  async function startAndSend() {
    const start = await screen.findByRole("button", { name: "Start evaluation" });
    await waitFor(() => expect(start).toBeEnabled());
    fireEvent.click(start);
    await waitFor(() => expect(sent()).toHaveLength(1));
    return sent()[0]!.strategies;
  }

  it("keeps local and mix when the namespace serves both", async () => {
    serve({ a: both });
    render(page("a"));
    await waitFor(() => expect(pressed()).toEqual(["local", "mix"]));
    expect(await startAndSend()).toEqual(["local", "mix"]);
  });

  it("starts with the first two the namespace serves, never one it cannot", async () => {
    serve({ b: noGraphrag });
    render(page("b"));
    await waitFor(() => expect(pressed()).toEqual(["mix", "naive"]));
    expect(await startAndSend()).toEqual(["mix", "naive"]);
  });

  it("drops a picked strategy the next namespace cannot serve", async () => {
    serve({ a: both, b: noGraphrag });
    const { rerender } = render(page("a"));
    await waitFor(() => expect(pressed()).toEqual(["local", "mix"]));
    fireEvent.click(screen.getByRole("button", { name: "naive" }));
    expect(pressed()).toEqual(["local", "mix", "naive"]);
    rerender(page("b"));
    await waitFor(() => expect(pressed()).toEqual(["mix", "naive"]));
    expect(await startAndSend()).toEqual(["mix", "naive"]);
  });

  it("takes the next namespace's default while nothing was picked", async () => {
    serve({ a: both, b: [noGraphrag[0]!, info("ppr", "hipporag", true), info("tree", "raptor", true)] });
    const { rerender } = render(page("a"));
    await waitFor(() => expect(pressed()).toEqual(["local", "mix"]));
    rerender(page("b"));
    await waitFor(() => expect(pressed()).toEqual(["ppr", "tree"]));
    expect(await startAndSend()).toEqual(["ppr", "tree"]);
  });
});

describe("starting an evaluation", () => {
  const info = (value: string) => ({ value, methodology: "graphrag", available: true }) as unknown as StrategyInfo;
  const status = { config_path: "c.yaml", namespace: "default", jobs: [] } as unknown as Status;

  async function start(job: Record<string, unknown>, budget: string) {
    const posted: Record<string, unknown>[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        const [path] = String(url).replace(/^\/api\//, "").split("?");
        if (init?.method === "POST") {
          posted.push(JSON.parse(String(init.body)));
          return new Response(JSON.stringify({ ...job, status: "running", result: null }), { status: 200 });
        }
        const answers: Record<string, unknown> = {
          datasets: { datasets: [{ ref: "dataset:a", name: "a", items: 1 }] },
          "datasets/preview": { items: 1, unanswerable: 0, feeds: {}, sample: [] },
          evaluations: { runs: [] },
          jobs: { jobs: [] },
          strategies: { strategies: [info("local"), info("mix")] },
          "jobs/j1": job,
        };
        return new Response(JSON.stringify(answers[path!] ?? {}), { status: 200 });
      }),
    );
    render(
      <I18nProvider initial="en">
        <TrailProvider>
          <EvaluatePage status={status} namespace="default" onJobsChanged={() => undefined} />
        </TrailProvider>
      </I18nProvider>,
    );
    const button = await screen.findByRole("button", { name: "Start evaluation" });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.change(screen.getByPlaceholderText("1.0"), { target: { value: budget } });
    fireEvent.click(button);
    await waitFor(() => expect(posted.length).toBe(1));
    return posted[0]!;
  }

  const failed = {
    id: "j1", kind: "evaluate", status: "failed", namespace: "default", command: [], created: 0, started: 1, ended: 2,
    exit_code: 1, error: "store unreachable", pipeline_id: null, output_directory: null, plan: [], total_runs: 2,
    params: { fail_if: ["answer_match/token_f1:ci_high<-0.02"] }, result: { status: "failed", exit_code: 1 },
  };

  it.each([["0,05", 0.05], ["5%", 0.05], [" 5 % ", 0.05], ["0.2", 0.2], ["%", "%"], ["abc", "abc"]])("reads the failure budget %s", async (typed, rate) => {
    expect((await start(failed, typed)).max_failure_rate).toBe(rate);
  });

  it("does not say the gate passed for a run that compared nothing", async () => {
    await start(failed, "");
    await screen.findByText(/store unreachable/, {}, { timeout: 4000 });
    expect(screen.queryByText(/gate passed/i)).toBeNull();
  });
});
