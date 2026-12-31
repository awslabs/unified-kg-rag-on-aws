// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { useEffect } from "react";

/**
 * Keep the keyboard's place when the control that holds the focus goes: a
 * button removed by its own action, or disabled while its request runs. The
 * browser then leaves the focus on the page's body, silent to a screen
 * reader. It moves to the nearest element around the control that is still
 * on the page, so Tab goes on from there (WCAG 2.2 2.4.3 Focus Order).
 */
export function useKeptFocus(): void {
  useEffect(() => {
    // The focused element, then those around it: taken while it is on the page.
    let path: HTMLElement[] = [];
    const remember = (event: FocusEvent) => {
      path = event.composedPath().filter((node) => node instanceof HTMLElement);
    };
    const observer = new MutationObserver(() => {
      const [held, ...around] = path;
      if (!held || (held.isConnected && !held.matches(":disabled"))) return;
      const place = around.find((node) => node.isConnected);
      if (place && !place.hasAttribute("tabindex")) place.tabIndex = -1;
      place?.focus({ preventScroll: true });
    });
    document.addEventListener("focusin", remember);
    observer.observe(document.body, { subtree: true, childList: true, attributeFilter: ["disabled"] });
    return () => {
      document.removeEventListener("focusin", remember);
      observer.disconnect();
    };
  }, []);
}
