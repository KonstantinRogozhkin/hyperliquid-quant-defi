"""Minimal read/submit GraphQL client for Numerai Crypto (tournament=12, 0 NMR stake only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from hl_quant.common.env import env_str
from hl_quant.common.http import make_client

__all__ = [
    "NUMERAI_CRYPTO_TOURNAMENT",
    "NUMERAI_GRAPHQL_URL",
    "NumeraiCryptoClient",
    "NumeraiCryptoError",
]

NUMERAI_GRAPHQL_URL = "https://api-tournament.numer.ai"
NUMERAI_CRYPTO_TOURNAMENT = 12


class NumeraiCryptoError(RuntimeError):
    """Raised when a Numerai GraphQL query, dataset download, or upload fails."""


def _resolve_api_token(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    combined = env_str("NUMERAI_API_TOKEN", "").strip()
    if combined:
        return combined
    pub = env_str("NUMERAI_PUBLIC_ID", "").strip()
    sec = env_str("NUMERAI_SECRET_KEY", "").strip()
    if pub and sec:
        return f"{pub}${sec}"
    return ""


class NumeraiCryptoClient:
    """Thin GraphQL client restricted to Numerai Crypto read & CSV submission (no staking)."""

    def __init__(
        self,
        *,
        api_token: str | None = None,
        tournament: int = NUMERAI_CRYPTO_TOURNAMENT,
        graphql_url: str = NUMERAI_GRAPHQL_URL,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.tournament = int(tournament)
        self.graphql_url = graphql_url
        self._api_token = _resolve_api_token(api_token)
        self._owns_http = http_client is None
        self._http = (
            http_client
            if http_client is not None
            else make_client(timeout=timeout, retries=2, user_agent="hl-quant-numerai-crypto/1.0")
        )

    def __enter__(self) -> NumeraiCryptoClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def graphql(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        *,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if require_auth:
            if not self._api_token:
                raise NumeraiCryptoError(
                    "Numerai API credentials missing. Set NUMERAI_API_TOKEN or "
                    "NUMERAI_PUBLIC_ID + NUMERAI_SECRET_KEY in environment / .env."
                )
            headers["Authorization"] = f"Token {self._api_token}"
        elif self._api_token:
            headers["Authorization"] = f"Token {self._api_token}"

        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables

        resp = self._http.post(self.graphql_url, json=payload, headers=headers)
        if resp.status_code >= 400:
            raise NumeraiCryptoError(f"Numerai GraphQL HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        if not isinstance(body, dict):
            raise NumeraiCryptoError("Numerai GraphQL returned a non-object response")
        errors = body.get("errors")
        if errors:
            raise NumeraiCryptoError(f"Numerai GraphQL error: {errors}")
        data = body.get("data")
        if not isinstance(data, dict):
            raise NumeraiCryptoError("Numerai GraphQL response missing 'data' object")
        return data

    def get_current_round(self) -> dict[str, Any]:
        query = """
        query ($tournament: Int!) {
          rounds(tournament: $tournament, limit: 1) {
            number
            openTime
            closeTime
            closeStakingTime
            resolveTime
            resolvedGeneral
            resolvedStaking
            payoutFactor
          }
        }
        """
        data = self.graphql(query, {"tournament": self.tournament}, require_auth=False)
        rounds = data.get("rounds") or []
        if not rounds:
            raise NumeraiCryptoError(f"No rounds returned for tournament={self.tournament}")
        return dict(rounds[0])

    def resolve_dataset_url(self, filename: str) -> str:
        query = """
        query ($tournament: Int!, $filename: String!) {
          dataset(tournament: $tournament, filename: $filename)
        }
        """
        data = self.graphql(
            query,
            {"tournament": self.tournament, "filename": filename},
            require_auth=False,
        )
        url = data.get("dataset")
        if not isinstance(url, str) or not url.startswith("http"):
            raise NumeraiCryptoError(f"Invalid dataset URL for {filename}")
        return url

    def download_dataset(self, filename: str, dest: Path) -> Path:
        url = self.resolve_dataset_url(filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with self._http.stream("GET", url) as resp:
            if resp.status_code >= 400:
                raise NumeraiCryptoError(f"Dataset download HTTP {resp.status_code} for {filename}")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
        tmp.replace(dest)
        return dest

    def list_crypto_models(self) -> list[dict[str, Any]]:
        query = """
        query {
          account {
            username
            models {
              id
              name
              tournament
              latestSubmission {
                id
                filename
                insertedAt
              }
            }
          }
        }
        """
        data = self.graphql(query, require_auth=True)
        account = data.get("account") or {}
        models = account.get("models") or []
        return [dict(m) for m in models if int(m.get("tournament") or 0) == self.tournament]

    def submit_predictions(self, csv_path: Path, *, model_id: str) -> dict[str, Any]:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Submission CSV not found: {csv_path}")

        auth_query = """
        query ($filename: String!, $modelId: ID!, $tournament: Int!) {
          submissionUploadSignalsAuth(
            filename: $filename
            modelId: $modelId
            tournament: $tournament
          ) {
            filename
            url
          }
        }
        """
        auth_data = self.graphql(
            auth_query,
            {
                "filename": csv_path.name,
                "modelId": model_id,
                "tournament": self.tournament,
            },
            require_auth=True,
        )
        auth = auth_data.get("submissionUploadSignalsAuth") or {}
        upload_url = auth.get("url")
        remote_filename = auth.get("filename")
        if not isinstance(upload_url, str) or not isinstance(remote_filename, str):
            raise NumeraiCryptoError("submissionUploadSignalsAuth returned incomplete upload metadata")

        raw_bytes = csv_path.read_bytes()
        put_resp = self._http.put(upload_url, content=raw_bytes, headers={"Content-Type": "text/csv"})
        if put_resp.status_code >= 400:
            raise NumeraiCryptoError(f"CSV upload PUT failed HTTP {put_resp.status_code}: {put_resp.text[:240]}")

        create_mutation = """
        mutation ($filename: String!, $modelId: ID!, $tournament: Int!) {
          createSignalsSubmission(
            filename: $filename
            modelId: $modelId
            tournament: $tournament
          ) {
            id
            filename
          }
        }
        """
        created_data = self.graphql(
            create_mutation,
            {
                "filename": remote_filename,
                "modelId": model_id,
                "tournament": self.tournament,
            },
            require_auth=True,
        )
        created = created_data.get("createSignalsSubmission") or {}
        sub_id = created.get("id")
        if not sub_id:
            raise NumeraiCryptoError("createSignalsSubmission did not return a submission id")

        return {
            "id": str(sub_id),
            "filename": str(created.get("filename") or remote_filename),
            "model_id": model_id,
            "tournament": self.tournament,
        }
