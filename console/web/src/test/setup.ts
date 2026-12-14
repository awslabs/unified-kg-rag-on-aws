// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
import "@testing-library/jest-dom/vitest";
import { loadAllCatalogs } from "../i18n/i18n";

// The non-English catalogs load on demand in the console; the tests render
// any locale at once.
await loadAllCatalogs();
