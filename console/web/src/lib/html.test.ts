// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from "vitest";
import { escapeHtml } from "./html";

describe("escapeHtml", () => {
  it("writes each character HTML reads as markup as its reference", () => {
    expect(escapeHtml(`<a title="x" lang='y'>AT&T</a>`)).toBe("&lt;a title=&quot;x&quot; lang=&#39;y&#39;&gt;AT&amp;T&lt;/a&gt;");
    // A character reference in the input is text too: escapeHtml escapes its `&`.
    expect(escapeHtml("&amp;")).toBe("&amp;amp;");
    expect(escapeHtml("Vendor (product) · Connections 1")).toBe("Vendor (product) · Connections 1");
  });
});
