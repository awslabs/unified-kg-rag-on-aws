// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Self-hosted fonts (SIL OFL 1.1), bundled by the build: no request leaves
// the host. Pretendard is the vendor's own variable font and its own
// dynamic-subset stylesheet, unmodified (its Reserved Font Name stays
// valid); one file per slice carries every weight, and a browser fetches a
// slice only for the characters a page shows. Pretendard JP loads with the
// Japanese page only (lib/scriptFonts.ts). Atkinson Hyperlegible Next and
// Mono, and JetBrains Mono's Cyrillic: fonts.css, which
// scripts/gen-fonts.mjs writes (npm run fonts).
import "pretendard/dist/web/variable/pretendardvariable-dynamic-subset.css";
import "./styles/fonts.css";
import "./styles/tokens.css";
import "./styles/app.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { I18nProvider, loadCatalog, startLocale } from "./i18n/i18n";
import { TrailProvider } from "./lib/trail";

const root = document.getElementById("root");
if (root) {
  // The first render waits for the start locale's catalog (a chunk of its
  // own), so a page in another language never shows in English first.
  const locale = startLocale();
  void loadCatalog(locale).then(() =>
    createRoot(root).render(
      <StrictMode>
        <I18nProvider initial={locale}>
          <TrailProvider>
            <App />
          </TrailProvider>
        </I18nProvider>
      </StrictMode>,
    ),
  );
}
