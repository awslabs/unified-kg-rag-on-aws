// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import { useEffect, type RefObject } from "react";

/**
 * Publish ``element``'s measured height (its border box) as the CSS custom
 * property ``variable`` on the root element, again whenever it resizes, and
 * remove it on unmount. The sticky bars use it for the page's scroll
 * padding, so what keyboard focus scrolls to stays clear of them (WCAG 2.2
 * 2.4.11 Focus Not Obscured): the top bar's height follows its border, an
 * opened menu and the zoom, the composer's its question, so neither is a
 * fixed number.
 */
export function usePublishedHeight(element: RefObject<HTMLElement | null>, variable: `--${string}`): void {
  useEffect(() => {
    const target = element.current;
    if (!target || typeof ResizeObserver === "undefined") return;
    const root = document.documentElement;
    const observer = new ResizeObserver(() => root.style.setProperty(variable, `${target.offsetHeight}px`));
    observer.observe(target);
    return () => {
      observer.disconnect();
      root.style.removeProperty(variable);
    };
  }, [element, variable]);
}
