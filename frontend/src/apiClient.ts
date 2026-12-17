/**
 * Thin client for every same-origin call to the desk backend (`/api/v1/*`, `/build-info.json`).
 *
 * - Defaults: `credentials: "same-origin"` and `cache: "no-store"`. Callers may still pass their own
 *   `signal`, `headers` (e.g. `If-None-Match`, `Authorization`) and `method`.
 * - `json` serialises a request body and sets `Content-Type: application/json`.
 * - `apiJson` parses the body and turns a non-2xx response into an `ApiError`.
 *
 * The URL is always passed to `fetch` as a plain string and `fetch` is resolved at call time, so test spies
 * on `globalThis.fetch` keep seeing exactly the URL the component built.
 */

export const API_FETCH_DEFAULTS = {
  credentials: "same-origin",
  cache: "no-store",
} as const satisfies RequestInit;

export interface ApiRequestInit extends RequestInit {
  /** Serialised with `JSON.stringify` into the body; adds `Content-Type: application/json`. */
  json?: unknown;
}

/** Non-2xx response. `message` stays `HTTP <status>`; the FastAPI `detail` string, if any, is in `detail`. */
export class ApiError extends Error {
  readonly status: number;
  readonly url: string;
  readonly detail: string | null;

  constructor(status: number, url: string, detail: string | null) {
    super(`HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.url = url;
    this.detail = detail;
  }
}

function buildInit(init: ApiRequestInit): RequestInit {
  const { json, ...rest } = init;
  const out: RequestInit = { ...API_FETCH_DEFAULTS, ...rest };
  if (json !== undefined) {
    out.body = JSON.stringify(json);
    out.headers = { "Content-Type": "application/json", ...(rest.headers as Record<string, string> | undefined) };
  }
  return out;
}

/** `fetch` with the desk defaults. Resolves with the raw `Response` (no status check) for callers that need
 * `304`/`401`/`404` handling or response headers. */
export function apiFetch(url: string, init: ApiRequestInit = {}): Promise<Response> {
  return fetch(url, buildInit(init));
}

async function readDetail(res: Response): Promise<string | null> {
  try {
    const body = (await res.json()) as { detail?: unknown } | null;
    return body && typeof body.detail === "string" && body.detail ? body.detail : null;
  } catch {
    return null;
  }
}

/** Throw an `ApiError` (with the parsed `detail`, if any) unless the response is 2xx. */
export async function ensureOk(res: Response, url: string): Promise<Response> {
  if (res.ok) return res;
  throw new ApiError(res.status, url, await readDetail(res));
}

/** Fetch + status check + JSON parse. */
export async function apiJson<T>(url: string, init: ApiRequestInit = {}): Promise<T> {
  const res = await apiFetch(url, init);
  await ensureOk(res, url);
  return (await res.json()) as T;
}

/** The backend's `detail` for an `ApiError`, else the error message. */
export function apiErrorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.detail || err.message;
  return err instanceof Error ? err.message : String(err);
}

export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}
