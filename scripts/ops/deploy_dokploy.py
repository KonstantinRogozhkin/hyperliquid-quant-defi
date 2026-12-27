#!/usr/bin/env python3
"""Deploy an immutable tested SHA release to a Dokploy Docker Compose stack and verify live probes.

All infrastructure coordinates and credentials come from environment variables so this script
stays safe and portable in a public repository:

Required env:
  DOKPLOY_API_URL        Base URL ending in ``/api`` (e.g. ``https://dokploy.example.com/api``)
  DOKPLOY_API_KEY        Dokploy API token (sent via ``x-api-key`` header)
  DOKPLOY_COMPOSE_ID     Target Dokploy Compose ID

Optional env:
  DOKPLOY_PUBLIC_URL     Public HTTPS origin (e.g. ``https://hl.example.com``) for post-deploy checks (required in CI)
  DOKPLOY_SHA_VAR        Env var name in Dokploy Compose (default: ``DEPLOY_SHA``)
  DOKPLOY_ALLOW_AUTO_DEPLOY  Set ``true`` to skip the ``autoDeploy == false`` safety check
  DOKPLOY_DEPLOY_TIMEOUT_S   Max seconds to wait for Dokploy deployment completion (default: 600)
  DOKPLOY_VERIFY_TIMEOUT_S   Max seconds to poll live probes, and for a rollback to wait for a timed-out deploy (default: 180)
"""

from __future__ import annotations

from contextlib import suppress
from functools import partial
import json
import os
import re
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SHA_PATTERN = re.compile(r"^[0-9a-f]{40}\Z")


def _require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


_SECRET_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}|\bsk-[A-Za-z0-9_-]{12,}|\bAIza[A-Za-z0-9_-]{16,}")
_SECRET_AUTH_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+|\bhlro_[A-Za-z0-9._-]+")
_SECRET_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")


def _redact_snippet(text: str) -> str:
    return _SECRET_HEX64_RE.sub("0x[REDACTED_KEY]", _SECRET_AUTH_RE.sub("[REDACTED]", _SECRET_TOKEN_RE.sub("[REDACTED]", text)))


def upsert_env_var(env_text: str, key: str, value: str) -> str:
    """Replace ``KEY=...`` in Dokploy dotenv text or append it cleanly without touching other keys."""
    pattern = re.compile(rf"(?m)^[ \t]*(?:export[ \t]+)?{re.escape(key)}[ \t]*=[^\r\n]*$")
    line = f"{key}={value}"
    matches = list(pattern.finditer(env_text))
    if matches:
        replaced = False
        out_lines: list[str] = []
        for raw_ln in env_text.splitlines(keepends=True):
            stripped = raw_ln.rstrip("\r\n")
            eol = raw_ln[len(stripped) :]
            if pattern.fullmatch(stripped):
                if not replaced:
                    out_lines.append(f"{line}{eol}")
                    replaced = True
            else:
                out_lines.append(raw_ln)
        return "".join(out_lines)
    if env_text and not env_text.endswith("\n"):
        return f"{env_text}\n{line}\n"
    return f"{env_text}{line}\n"


def extract_env_var(env_text: str, key: str) -> str | None:
    matches = list(re.finditer(rf"(?m)^[ \t]*(?:export[ \t]+)?{re.escape(key)}[ \t]*=[ \t]*(.*)$", env_text or ""))
    if not matches:
        return None
    raw = matches[-1].group(1).strip()
    if not raw:
        return ""
    if raw[0] in ('"', "'"):
        quote = raw[0]
        end_idx = raw.find(quote, 1)
        if end_idx != -1:
            return raw[1:end_idx].strip()
        raw = raw[1:]
    raw = raw.split("#", 1)[0].strip()
    return raw.strip("\"'").strip()


class DokployClient:
    def __init__(self, api_url: str, api_key: str, *, timeout_s: int = 20) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def request(self, endpoint: str, payload: dict[str, Any] | None = None) -> Any:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = Request(
            f"{self.api_url}/{endpoint.lstrip('/')}",
            data=body,
            headers={
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
                "User-Agent": "hyperliquid-quant-defi-deploy/1.0",
            },
            method="GET" if body is None else "POST",
        )
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read()
            return json.loads(raw) if raw else {}
        except HTTPError as exc:
            # Never echo request payload: compose env contains deployment secrets.
            endpoint_name = endpoint.split("?", 1)[0]
            snippet = ""
            try:
                err_body = exc.read()
                if err_body:
                    snippet = _redact_snippet(
                        err_body.decode("utf-8", errors="replace").strip().replace("\n", " ")[:200]
                    )
            except Exception:
                snippet = ""
            detail = f"HTTP {exc.code}" + (f": {snippet}" if snippet else "")
            raise RuntimeError(f"Dokploy API call '{endpoint_name}' failed ({detail})") from exc
        except (URLError, ValueError, OSError) as exc:
            # Never echo request payload: compose env contains deployment secrets.
            endpoint_name = endpoint.split("?", 1)[0]
            raise RuntimeError(f"Dokploy API call '{endpoint_name}' failed: {type(exc).__name__}") from exc

    def get_compose(self, compose_id: str) -> dict[str, Any]:
        row = self.request(f"compose.one?{urlencode({'composeId': compose_id})}")
        if not isinstance(row, dict) or row.get("composeId") != compose_id:
            raise RuntimeError("Dokploy compose.one returned an unexpected compose record")
        return row

    def update_compose_env(self, compose_id: str, env_text: str) -> None:
        self.request("compose.update", {"composeId": compose_id, "env": env_text})

    def list_deployments(self, compose_id: str) -> list[dict[str, Any]]:
        rows = self.request(f"deployment.allByCompose?{urlencode({'composeId': compose_id})}")
        return rows if isinstance(rows, list) else []

    def trigger_deploy(self, compose_id: str, title: str = "Automated Dokploy deploy") -> None:
        self.request("compose.deploy", {"composeId": compose_id, "title": title})


def fetch_json(url: str, *, timeout_s: int = 10) -> dict[str, Any]:
    req = Request(
        url,
        headers={
            "Cache-Control": "no-cache",
            "User-Agent": "hyperliquid-quant-defi-verify/1.0",
        },
    )
    with urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read())
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object from {url}")
    return data


def wait_for_latest_deployment(
    client: DokployClient,
    *,
    compose_id: str,
    before_ids: set[str],
    deploy_timeout_s: int,
    poll_interval_s: float,
) -> str | None:
    deadline = time.monotonic() + deploy_timeout_s
    tracked_id: str | None = None
    while time.monotonic() < deadline:
        try:
            rows = client.list_deployments(compose_id)
        except RuntimeError as exc:
            print(f"[deploy] transient poll error, retrying: {exc}", flush=True)
            time.sleep(poll_interval_s)
            continue

        if tracked_id is None:
            fresh = [item for item in rows if str(item.get("deploymentId")) not in before_ids]
            if len(fresh) > 1:
                raise RuntimeError("Multiple concurrent Dokploy deployments detected; refusing to guess")
            if fresh:
                tracked_id = str(fresh[0].get("deploymentId"))
                print(f"[deploy] tracking Dokploy deployment {tracked_id}", flush=True)

        current = next((item for item in rows if tracked_id and str(item.get("deploymentId")) == tracked_id), None)
        if current is not None:
            status = str(current.get("status") or "").lower()
            if status == "done":
                print(f"[deploy] Dokploy deployment {tracked_id} finished cleanly", flush=True)
                return tracked_id
            if status in {"error", "failed", "cancelled"}:
                raise RuntimeError(f"Dokploy deployment {tracked_id} ended with status='{status}'")
        time.sleep(poll_interval_s)
    raise RuntimeError(f"Dokploy deployment timed out after {deploy_timeout_s}s")


def _worker_heartbeat_is_fresh(raw_ts: object, *, max_age_s: float = 300.0) -> bool:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return False
    from datetime import datetime, timezone

    s = raw_ts.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M UTC"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            age_s = (datetime.now(tz=timezone.utc) - dt).total_seconds()
            return -60.0 <= age_s <= max_age_s
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_s = (datetime.now(tz=timezone.utc) - dt).total_seconds()
        return -60.0 <= age_s <= max_age_s
    except ValueError:
        return False


def verify_live_probes(
    public_url: str,
    *,
    expected_sha: str,
    verify_timeout_s: int = 180,
    poll_interval_s: float = 10.0,
) -> dict[str, Any]:
    if not public_url:
        return {}
    base = public_url.rstrip("/")
    checks = {
        "frontend_build": f"{base}/build-info.json",
        "backend_build": f"{base}/api/v1/build-info.json",
        "backend_health": f"{base}/api/v1/healthz",
        "scheduler_status": f"{base}/api/v1/scheduler/status",
    }
    verify_deadline = time.monotonic() + verify_timeout_s
    last_err = ""
    while time.monotonic() < verify_deadline:
        try:
            fe = fetch_json(checks["frontend_build"])
            be = fetch_json(checks["backend_build"])
            hz = fetch_json(checks["backend_health"])
            sc = fetch_json(checks["scheduler_status"])
            sc_build = sc.get("build_info")
            sc_sha = sc_build.get("sha") if isinstance(sc_build, dict) else None
            ws = sc.get("worker_status")
            ws_sha = ws.get("build_sha") if isinstance(ws, dict) else None
            ws_hb_ok = _worker_heartbeat_is_fresh(ws.get("heartbeat_utc")) if isinstance(ws, dict) else False
            ws_valid = isinstance(ws, dict) and ws_sha == expected_sha and ws_hb_ok
            if (
                fe.get("sha") == expected_sha
                and be.get("sha") == expected_sha
                and hz.get("status") == "ok"
                and sc_sha == expected_sha
                and ws_valid
            ):
                verified = {"frontend": fe, "backend": be, "health": hz, "scheduler": sc}
                print(f"[deploy] live verification passed for sha={expected_sha[:12]}", flush=True)
                return verified
            last_err = (
                f"mismatch fe={fe.get('sha')} be={be.get('sha')} "
                f"health={hz.get('status')} sched_sha={sc_sha} ws_sha={ws_sha} ws_hb_ok={ws_hb_ok}"
            )
        except Exception as exc:
            last_err = str(exc)
        time.sleep(min(poll_interval_s, 5.0))
    raise RuntimeError(f"Post-deploy verification failed after {verify_timeout_s}s ({last_err})")


def deploy_sha_to_dokploy(
    client: DokployClient,
    *,
    compose_id: str,
    sha: str,
    sha_var: str = "DEPLOY_SHA",
    public_url: str = "",
    allow_auto_deploy: bool = False,
    deploy_timeout_s: int = 600,
    verify_timeout_s: int = 180,
    poll_interval_s: float = 10.0,
) -> dict[str, Any]:
    """Pin ``DEPLOY_SHA``, trigger a Dokploy compose deploy, wait for completion, and verify live probes."""
    if not SHA_PATTERN.match(sha):
        raise ValueError(f"Expected full 40-char lowercase Git SHA, got: {sha!r}")

    row = client.get_compose(compose_id)
    if not allow_auto_deploy and row.get("autoDeploy") is True:
        raise RuntimeError(
            "Dokploy compose has autoDeploy enabled; disable Git auto-deploy so CI controls tested SHA releases "
            "(or set DOKPLOY_ALLOW_AUTO_DEPLOY=true)."
        )

    old_env = row.get("env") or ""
    previous_sha = extract_env_var(old_env, sha_var)
    new_env = upsert_env_var(old_env, sha_var, sha)

    wait = partial(wait_for_latest_deployment, client, compose_id=compose_id, poll_interval_s=poll_interval_s)
    before_ids: set[str] = set()
    deploy_triggered = False
    try:
        # Inside ``try``: a lost reply may still have stored the new SHA, and the next release would roll back to it.
        client.update_compose_env(compose_id, new_env)
        refreshed = client.get_compose(compose_id)
        if extract_env_var(refreshed.get("env") or "", sha_var) != sha:
            raise RuntimeError(f"Dokploy did not persist {sha_var}={sha}")
        before_ids = {str(item.get("deploymentId")) for item in client.list_deployments(compose_id)}
        client.trigger_deploy(compose_id, title=f"CI tested release {sha[:12]}")
        deploy_triggered = True
        tracked_id = wait(before_ids=before_ids, deploy_timeout_s=deploy_timeout_s)
        verified = verify_live_probes(
            public_url,
            expected_sha=sha,
            verify_timeout_s=verify_timeout_s,
            poll_interval_s=poll_interval_s,
        )
        return {
            "compose_id": compose_id,
            "deployment_id": tracked_id,
            "previous_sha": previous_sha,
            "deployed_sha": sha,
            "verified": verified,
        }
    except Exception:
        if previous_sha != sha:
            try:
                # Only the SHA goes back: the owner may have edited other variables while the deploy was running.
                stored_sha: str | None = sha
                with suppress(RuntimeError):
                    old_env = client.get_compose(compose_id).get("env") or old_env
                    stored_sha = extract_env_var(old_env, sha_var)
                if stored_sha not in {sha, previous_sha}:
                    # Another release has pinned its own SHA meanwhile: it is not ours to undo.
                    print(f"[deploy] {sha_var} was changed by someone else, leaving it", flush=True)
                    raise RuntimeError(f"{sha_var} changed during the deploy")
                client.update_compose_env(compose_id, upsert_env_var(old_env, sha_var, previous_sha or ""))
                print(f"[deploy] rolled back {sha_var} to previous={previous_sha!r} after failure", flush=True)
                if deploy_triggered and previous_sha:
                    with suppress(RuntimeError):  # after a timeout the failed deploy may still be running: let it end
                        wait(before_ids=before_ids, deploy_timeout_s=verify_timeout_s)
                    rb_before = {str(item.get("deploymentId")) for item in client.list_deployments(compose_id)}
                    client.trigger_deploy(compose_id, title=f"Rollback to {previous_sha[:12]}")
                    wait(before_ids=rb_before, deploy_timeout_s=deploy_timeout_s)
                    verify_live_probes(public_url, expected_sha=previous_sha, verify_timeout_s=verify_timeout_s)
                    print(f"[deploy] redeployed previous {sha_var}={previous_sha[:12]} cleanly", flush=True)
            except Exception as rb_exc:
                print(f"[deploy] warning: failed to roll back {sha_var}: {rb_exc}", flush=True)
        raise


def _env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if val <= 0:
        raise ValueError(f"Environment variable {name} must be > 0, got {val}")
    return val


def main(argv: list[str]) -> int:
    prog = argv[0] if argv else "deploy_dokploy.py"
    if len(argv) == 2 and argv[1].strip() in {"-h", "--help"}:
        doc = (__doc__ or "").strip()
        print(f"Usage: {prog} <40-char-git-sha>\n\n{doc}")
        return 0
    if len(argv) != 2:
        print(f"Usage: {prog} <40-char-git-sha>", file=sys.stderr)
        return 2
    sha = argv[1].strip()
    if not SHA_PATTERN.match(sha):
        print(f"Error: expected 40-char lowercase hex git SHA, got {sha!r}", file=sys.stderr)
        return 2
    try:
        deploy_timeout_s = _env_positive_int("DOKPLOY_DEPLOY_TIMEOUT_S", 600)
        verify_timeout_s = _env_positive_int("DOKPLOY_VERIFY_TIMEOUT_S", 180)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    # Without the URL nothing is verified: a CI release must not report success for a stack that did not start.
    public_url = _require_env("DOKPLOY_PUBLIC_URL") if os.environ.get("CI") else os.environ.get("DOKPLOY_PUBLIC_URL", "")
    client = DokployClient(api_url=_require_env("DOKPLOY_API_URL"), api_key=_require_env("DOKPLOY_API_KEY"))
    result = deploy_sha_to_dokploy(
        client,
        compose_id=_require_env("DOKPLOY_COMPOSE_ID"),
        sha=sha,
        sha_var=os.environ.get("DOKPLOY_SHA_VAR", "DEPLOY_SHA").strip() or "DEPLOY_SHA",
        public_url=public_url.strip(),
        allow_auto_deploy=os.environ.get("DOKPLOY_ALLOW_AUTO_DEPLOY", "false").strip().lower() in {"1", "true", "yes"},
        deploy_timeout_s=deploy_timeout_s,
        verify_timeout_s=verify_timeout_s,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
