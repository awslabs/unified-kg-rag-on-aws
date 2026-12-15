// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { render } from "@testing-library/react";
import Tooltip from "float-tooltip";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { I18nProvider } from "../i18n/i18n";
import type { GraphData } from "../lib/types";
import { GraphCanvas } from "./GraphCanvas";

// jsdom has no canvas, so `force-graph` cannot find the hovered node (it
// reads the pixel at the pointer from a shadow canvas). The test replaces the
// graph with a stub that keeps the props that GraphCanvas gives it. The test
// then gives the hovered node's label to `float-tooltip` as `force-graph`
// does (`state.tooltip.content(nodeLabel(node))`), and `float-tooltip` sets
// a string as HTML.
const passed = vi.hoisted(() => ({
  props: null as null | { nodeLabel: (node: unknown) => string; graphData: { nodes: { name: string; type: string | null }[] } },
}));
vi.mock("react-force-graph-2d", () => ({
  default: (props: NonNullable<typeof passed.props>) => {
    passed.props = props;
    return null;
  },
}));

function graph(name: string, type: string | null): GraphData {
  const node = { id: "n1", name, type, description: null, community_id: null, text_unit_ids: [], source_kinds: [], iri: null, type_iri: null, in_schema: null, degree: 1 };
  return { nodes: [node], others: [], edges: [], layout: { n1: [0, 0] }, communities: [], stats: {} as GraphData["stats"] };
}

/** The tooltip element of a hover on the one node named `name`. */
async function hovered(name: string, type: string | null = "product"): Promise<HTMLElement> {
  render(
    <I18nProvider initial="en">
      <GraphCanvas data={graph(name, type)} colorOf={() => "#000"} selected={null} highlighted={null} traced={new Set()} tracedEdge={null} onSelect={() => undefined} legend={[]} />
    </I18nProvider>,
  );
  const props = passed.props;
  if (!props) throw new Error("GraphCanvas did not render the graph");
  const container = document.createElement("div");
  new Tooltip(container).content(props.nodeLabel(props.graphData.nodes[0]));
  // `float-tooltip` applies its content at its next update (a debounce of 1 ms).
  await new Promise((resolve) => setTimeout(resolve, 10));
  return container.querySelector(".float-tooltip-kap") as HTMLElement;
}

describe("the graph's node tooltip", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
  });
  afterEach(() => {
    passed.props = null;
    vi.unstubAllGlobals();
  });

  // Each name has characters that HTML reads as markup (a tag, a character
  // reference, quotation marks), and shows as written.
  it.each(["vector<int>", "Map<String, List<Integer>>", "<b>Acme</b>", "AT&T", "AT&amp;T", "&lt;b&gt;", `"quoted" 'name'`])(
    "shows the name %s as written",
    async (name) => {
      const tooltip = await hovered(name);
      expect(tooltip.textContent).toBe(`${name} (product) · Connections 1`);
      expect(tooltip.children).toHaveLength(0);
    },
  );

  it("adds no element from a name or a type", async () => {
    const tooltip = await hovered('<span title="Acme &amp; Co">Acme</span>', "<i>product</i>");
    expect(tooltip.textContent).toBe('<span title="Acme &amp; Co">Acme</span> (<i>product</i>) · Connections 1');
    expect(tooltip.children).toHaveLength(0);
  });

  it("leaves the name that the canvas labels draw unescaped", async () => {
    await hovered("vector<int>");
    expect(passed.props?.graphData.nodes[0]?.name).toBe("vector<int>");
  });
});
