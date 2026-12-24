"""Pure-httpx REST client for CrowdCent Challenge API (zero external SDK dependency).

Security invariants:
- Reads ``CROWDCENT_API_KEY`` from ``os.environ`` when not passed explicitly.
- Never includes the API key in ``__repr__``, logs, or exception messages.
- Sends ``Authorization: Api-Key ...`` strictly to ``base_url``; redirected downloads
  (e.g. pre-signed S3 URLs) use a clean request without the ``Authorization`` header.
- Writes downloaded files atomically and verifies ``PAR1`` markers on ``.parquet`` files.
"""

from __future__ import annotations

import io
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from hl_quant.apps.crowdcent.config import DEFAULT_BASE_URL, DEFAULT_CHALLENGE_SLUG
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.http import make_client

__all__ = [
    "API_KEY_ENV_VAR",
    "CrowdCentAPIError",
    "CrowdCentAuthError",
    "CrowdCentClient",
    "CrowdCentNotFoundError",
]

API_KEY_ENV_VAR = "CROWDCENT_API_KEY"
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_TRANSIENT_STATUSES = frozenset({429, 502, 503, 504})


class CrowdCentAPIError(RuntimeError):
    """Base error for CrowdCent API failures (never contains credentials)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CrowdCentAuthError(CrowdCentAPIError):
    """Raised on missing credentials or HTTP 401/403 authentication failures."""


class CrowdCentNotFoundError(CrowdCentAPIError):
    """Raised on HTTP 404 resource-not-found responses."""


def _is_valid_parquet_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 8:
        return False
    with path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(-4, os.SEEK_END)
        tail = fh.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def _extract_error_detail(response: httpx.Response, *, secret: str) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            parts = [str(payload.get(k)) for k in ("detail", "error", "message", "code") if payload.get(k)]
            detail = " | ".join(parts) if parts else str(payload)
        else:
            detail = str(payload)
    except Exception:
        detail = response.text or response.reason_phrase or ""
    detail = detail.replace("\r", " ").replace("\n", " ").strip()[:400]
    if secret and secret in detail:
        detail = detail.replace(secret, "[REDACTED]")
    return detail


class CrowdCentClient:
    """Thin, testable HTTP client for CrowdCent's Challenge REST endpoints."""

    def __init__(
        self,
        challenge_slug: str = DEFAULT_CHALLENGE_SLUG,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        http_client: httpx.Client | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        resolved_key = (api_key if api_key is not None else env_str(API_KEY_ENV_VAR)).strip()
        if not resolved_key:
            raise CrowdCentAuthError(f"Missing {API_KEY_ENV_VAR} in environment.")
        self._api_key = resolved_key
        self.challenge_slug = challenge_slug
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client if http_client is not None else make_client(timeout=timeout)
        self._timeout = float(timeout)
        self._max_retries = max(0, int(max_retries))
        self._retry_delay = max(0.0, float(retry_delay))

    def __repr__(self) -> str:
        return f"CrowdCentClient(challenge_slug={self.challenge_slug!r}, base_url={self.base_url!r})"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> CrowdCentClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Api-Key {self._api_key}"}

    def _url(self, endpoint: str) -> str:
        return f"{self.base_url}/{endpoint.lstrip('/')}"

    def _raise_for_status(self, response: httpx.Response, *, context: str) -> None:
        status = response.status_code
        if 200 <= status < 300:
            return
        detail = _extract_error_detail(response, secret=self._api_key)
        msg = f"{context} failed (HTTP {status})" + (f": {detail}" if detail else "")
        if status in (401, 403):
            raise CrowdCentAuthError(msg, status_code=status)
        if status == 404:
            raise CrowdCentNotFoundError(msg, status_code=status)
        raise CrowdCentAPIError(msg, status_code=status)

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: Mapping[str, Any] | None = None,
        data: Mapping[str, str] | None = None,
        files: Mapping[str, tuple[str, bytes, str]] | None = None,
        follow_redirects: bool = True,
    ) -> httpx.Response:
        url = self._url(endpoint)
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.request(
                    method,
                    url,
                    headers=self._auth_headers(),
                    params=params,
                    data=data,
                    files=files,
                    follow_redirects=follow_redirects,
                    timeout=self._timeout,
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise CrowdCentAPIError(f"{method} {endpoint} network error: {type(exc).__name__}") from exc
                time.sleep(self._retry_delay * (2**attempt))
                continue

            if response.status_code in _TRANSIENT_STATUSES and attempt < self._max_retries:
                time.sleep(self._retry_delay * (2**attempt))
                continue
            return response

        raise CrowdCentAPIError(f"{method} {endpoint} failed after retries: {type(last_exc).__name__}")

    def _download_file(self, endpoint: str, dest_path: Path, *, label: str) -> Path:
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}")

        try:
            init_resp = self._request("GET", endpoint, follow_redirects=False)
            if init_resp.status_code in _REDIRECT_STATUSES:
                location = init_resp.headers.get("Location")
                if not location:
                    raise CrowdCentAPIError(f"Redirect without Location while downloading {label}")
                # Strip Authorization header on redirected URL (e.g. pre-signed S3)
                with self._client.stream(
                    "GET",
                    location,
                    follow_redirects=True,
                    timeout=max(self._timeout, 120.0),
                ) as dl_resp:
                    self._raise_for_status(dl_resp, context=f"Download {label}")
                    with tmp.open("wb") as fh:
                        for chunk in dl_resp.iter_bytes(chunk_size=1 << 16):
                            if chunk:
                                fh.write(chunk)
            else:
                self._raise_for_status(init_resp, context=f"Download {label}")
                tmp.write_bytes(init_resp.content)

            if dest.suffix.lower() == ".parquet" and not _is_valid_parquet_file(tmp):
                raise CrowdCentAPIError(f"Downloaded {label} is not a valid parquet file (missing PAR1 markers)")
            tmp.replace(dest)
            return dest
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError as exc:
                    note_degraded(__name__, "tmp_unlink", exc)

    def get_challenge(self) -> dict[str, Any]:
        resp = self._request("GET", f"/challenges/{self.challenge_slug}/")
        self._raise_for_status(resp, context="get_challenge")
        return dict(resp.json())

    def list_training_datasets(self) -> list[dict[str, Any]]:
        resp = self._request("GET", f"/challenges/{self.challenge_slug}/training_data/")
        self._raise_for_status(resp, context="list_training_datasets")
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def resolve_download_url(self, endpoint: str, *, label: str) -> str:
        """Resolve a CrowdCent download endpoint to its presigned redirect URL without auth header leakage."""
        init_resp = self._request("GET", endpoint, follow_redirects=False)
        if init_resp.status_code in _REDIRECT_STATUSES:
            location = init_resp.headers.get("Location")
            if not location:
                raise CrowdCentAPIError(f"Redirect without Location while resolving {label}")
            return str(location)
        self._raise_for_status(init_resp, context=f"Resolve {label}")
        raise CrowdCentAPIError(f"Expected redirect for {label}, got HTTP {init_resp.status_code}")

    def resolve_training_download_url(self, version: str) -> str:
        ver = version
        if ver == "latest":
            resp = self._request("GET", f"/challenges/{self.challenge_slug}/training_data/latest/")
            self._raise_for_status(resp, context="get_training_dataset(latest)")
            ver = str(resp.json()["version"])
        endpoint = f"/challenges/{self.challenge_slug}/training_data/{ver}/download/"
        return self.resolve_download_url(endpoint, label=f"training data v{ver}")

    def resolve_meta_model_download_url(self) -> str:
        endpoint = f"/challenges/{self.challenge_slug}/meta_model/download/"
        return self.resolve_download_url(endpoint, label="meta-model")

    def resolve_inference_download_url(self, release_date: str = "current") -> tuple[str, str]:
        if release_date == "current":
            try:
                url = self.resolve_download_url(
                    f"/challenges/{self.challenge_slug}/inference_data/current/download/",
                    label="inference data (current)",
                )
                return url, "current"
            except CrowdCentNotFoundError:
                latest_info = self.get_inference_data("latest")
                resolved = str(latest_info["release_date"]).split("T")[0]
                url = self.resolve_download_url(
                    f"/challenges/{self.challenge_slug}/inference_data/{resolved}/download/",
                    label=f"inference data ({resolved})",
                )
                return url, "latest"

        resolved = release_date
        if resolved == "latest":
            latest_info = self.get_inference_data("latest")
            resolved = str(latest_info["release_date"]).split("T")[0]
        endpoint = f"/challenges/{self.challenge_slug}/inference_data/{resolved}/download/"
        return self.resolve_download_url(endpoint, label=f"inference data ({resolved})"), release_date

    def download_training_dataset(self, version: str, dest_path: Path) -> Path:
        ver = version
        if ver == "latest":
            resp = self._request("GET", f"/challenges/{self.challenge_slug}/training_data/latest/")
            self._raise_for_status(resp, context="get_training_dataset(latest)")
            ver = str(resp.json()["version"])
        endpoint = f"/challenges/{self.challenge_slug}/training_data/{ver}/download/"
        return self._download_file(endpoint, dest_path, label=f"training data v{ver}")

    def list_inference_data(self) -> list[dict[str, Any]]:
        resp = self._request("GET", f"/challenges/{self.challenge_slug}/inference_data/")
        self._raise_for_status(resp, context="list_inference_data")
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def get_inference_data(self, release_date: str) -> dict[str, Any]:
        if release_date == "current":
            resp = self._request("GET", f"/challenges/{self.challenge_slug}/inference_data/current/")
            self._raise_for_status(resp, context="get_inference_data(current)")
            return dict(resp.json())

        resolved = release_date
        if resolved == "latest":
            periods = self.list_inference_data()
            if not periods:
                raise CrowdCentNotFoundError("No inference data periods found for challenge")
            latest = max(periods, key=lambda p: str(p.get("release_date", "")))
            resolved = str(latest["release_date"]).split("T")[0]

        resp = self._request("GET", f"/challenges/{self.challenge_slug}/inference_data/{resolved}/")
        self._raise_for_status(resp, context=f"get_inference_data({resolved})")
        return dict(resp.json())

    def download_inference_data(self, release_date: str, dest_path: Path) -> Path:
        if release_date == "current":
            endpoint = f"/challenges/{self.challenge_slug}/inference_data/current/download/"
            return self._download_file(endpoint, dest_path, label="inference data (current)")

        resolved = release_date
        if resolved == "latest":
            latest_info = self.get_inference_data("latest")
            resolved = str(latest_info["release_date"]).split("T")[0]
        endpoint = f"/challenges/{self.challenge_slug}/inference_data/{resolved}/download/"
        return self._download_file(endpoint, dest_path, label=f"inference data ({resolved})")

    def download_meta_model(self, dest_path: Path) -> Path:
        endpoint = f"/challenges/{self.challenge_slug}/meta_model/download/"
        return self._download_file(endpoint, dest_path, label="meta-model")

    def list_submissions(self, period: str | None = None) -> list[dict[str, Any]]:
        params = {"period": period} if period else None
        resp = self._request("GET", f"/challenges/{self.challenge_slug}/submissions/", params=params)
        self._raise_for_status(resp, context="list_submissions")
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def submit_predictions(
        self,
        df_or_path: pd.DataFrame | Path | str,
        *,
        slot: int = 1,
        queue_next: bool = True,
        is_experimental: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        if isinstance(df_or_path, pd.DataFrame):
            buf = io.BytesIO()
            df_or_path.to_parquet(buf, index=False)
            payload = buf.getvalue()
            filename = "predictions.parquet"
        else:
            path = Path(df_or_path)
            payload = path.read_bytes()
            filename = path.name or "predictions.parquet"

        files = {"prediction_file": (filename, payload, "application/octet-stream")}
        data = {
            "slot": str(int(slot)),
            "also_queue_next": str(bool(queue_next)).lower(),
            "is_experimental": str(bool(is_experimental)).lower(),
            "notes": notes[:2000],
        }
        resp = self._request(
            "POST",
            f"/challenges/{self.challenge_slug}/submissions/",
            files=files,
            data=data,
        )
        self._raise_for_status(resp, context=f"submit_predictions(slot={slot})")
        body = resp.json()
        result = dict(body) if isinstance(body, dict) else {"response": body}
        result.setdefault("http_status", resp.status_code)
        return result
