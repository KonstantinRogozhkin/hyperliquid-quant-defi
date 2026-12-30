/**
 * Entry point of the SPA's API types: import them from `./types`, never from the files below.
 *
 * - `types.generated.ts` comes from the backend's OpenAPI schema (`make update-api-types`), do not edit it.
 * - `types/*.ts` are hand-written: payloads without a response model yet, and details a model does not describe.
 */
export type * from "./types.generated";
export type * from "./types/activity";
export type * from "./types/alphaPool";
export type * from "./types/analytics";
export type * from "./types/arena";
export type * from "./types/auth";
export type * from "./types/autopilot";
export type * from "./types/diagnostics";
export type * from "./types/live";
export type * from "./types/marketMaking";
export type * from "./types/nmrHedge";
export type * from "./types/overview";
export type * from "./types/payback";
export type * from "./types/portfolio";
export type * from "./types/scanner";
export type * from "./types/strategies";
export type * from "./types/system";
export type * from "./types/testnet";
export type * from "./types/trades";
