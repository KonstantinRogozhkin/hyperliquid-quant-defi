"""Access settings of the API: a value that cannot be read closes access, only an unset one keeps the default."""

from __future__ import annotations

import logging
from pathlib import Path

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi.testclient import TestClient
import pytest

from hl_quant.api.app import create_app
from hl_quant.live_desk import SiweAuthManager

SECRET = "unit-test-hmac-secret-32-bytes-ok"
HOST = "https://hl-quant.example.com"
OWNER = Account.create()
VISITOR = Account.create()


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(data_root=tmp_path, auth_manager=SiweAuthManager(secret=SECRET), warmup=False), base_url=HOST)


def _sign_in(client: TestClient, wallet: object) -> int:
    ch = client.get("/api/v1/auth/nonce").json()
    msg = (
        f"{ch['domain']} wants you to sign in with your Ethereum account:\n{wallet.address}\n\nSign in\n\n"  # type: ignore[attr-defined]
        f"URI: {ch['uri']}\nVersion: 1\nChain ID: {ch['chain_id']}\nNonce: {ch['nonce']}\n"
        f"Issued At: {ch['issued_at']}\nExpiration Time: {ch['expiration_time']}"
    )
    sig = Account.sign_message(encode_defunct(text=msg), wallet.key).signature.hex()  # type: ignore[attr-defined]
    body = {"address": wallet.address, "message": msg, "signature": sig}  # type: ignore[attr-defined]
    return client.post("/api/v1/auth/verify", json=body).status_code


@pytest.mark.parametrize(
    "value", [OWNER.address[:-1], OWNER.address[2:], ",", "none"], ids=["short", "no_prefix", "separator", "word"]
)
def test_a_wallet_list_nobody_can_read_admits_nobody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    monkeypatch.delenv("HL_ADMIN_WALLETS", raising=False)
    client = _client(tmp_path)
    assert _sign_in(client, VISITOR) == 200  # an unset list: every wallet sees its own account
    assert client.post("/api/v1/auth/api-token").status_code == 200

    monkeypatch.setenv("HL_ADMIN_WALLETS", value)
    with caplog.at_level(logging.ERROR, logger="hl_quant.live_desk"):
        assert client.get("/api/v1/auth/session").json()["authenticated"] is False  # the open session ends too
        assert client.post("/api/v1/auth/api-token").status_code == 401
        assert _sign_in(client, VISITOR) == 403
        assert _sign_in(client, OWNER) == 403
        assert client.get("/api/v1/auth/session").json()["admin_lock_enabled"] is True
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and "HL_ADMIN_WALLETS" in messages[0]  # reported once, not on every request
    assert OWNER.address[2:-1] not in messages[0]


def test_a_readable_part_of_the_wallet_list_still_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HL_ADMIN_WALLETS", f"{OWNER.address}, {VISITOR.address[:-1]}")
    client = _client(tmp_path)
    with caplog.at_level(logging.ERROR, logger="hl_quant.live_desk"):
        assert _sign_in(client, VISITOR) == 403
        assert _sign_in(client, OWNER) == 200
    assert client.get("/api/v1/auth/session").json()["is_admin"] is True
    assert ["1 of 2" in r.getMessage() for r in caplog.records] == [True]


@pytest.mark.parametrize("value", ["ture", "enabled", "y", "2"])
def test_an_unreadable_metrics_auth_flag_requires_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("HL_REQUIRE_METRICS_AUTH", value)
    assert _client(tmp_path).get("/metrics").status_code == 403


@pytest.mark.parametrize("value", ["", " ", "false", "False", "0", "no", "off", None])
def test_metrics_stay_open_when_auth_is_off_or_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("HL_REQUIRE_METRICS_AUTH", raising=False)
    if value is not None:
        monkeypatch.setenv("HL_REQUIRE_METRICS_AUTH", value)
    assert _client(tmp_path).get("/metrics").status_code == 200
