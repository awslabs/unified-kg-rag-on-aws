// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * Text for a string that a library sets as HTML (the graph library sets a
 * string tooltip as `innerHTML`). escapeHtml writes each character that HTML
 * reads as markup, in text or in an attribute value, as its character
 * reference. The text then shows as written (`vector<int>`, `AT&amp;T`) and
 * adds no element.
 */
const REFERENCES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

export function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => REFERENCES[c] ?? c);
}
