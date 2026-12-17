"""Uvicorn trusts X-Forwarded-* from exactly the networks nginx trusts (no wildcard)."""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def _uvicorn_trusted() -> set[str]:
    text = (ROOT / "docker" / "backend.Dockerfile").read_text(encoding="utf-8")
    cmd = next(line for line in text.splitlines() if line.startswith("CMD") and "uvicorn" in line)
    args = json.loads(cmd[len("CMD"):].strip())
    return set(args[args.index("--forwarded-allow-ips") + 1].split(","))


def _nginx_trusted() -> set[str]:
    text = (ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")
    return set(re.findall(r"set_real_ip_from\s+([0-9./]+);", text))


def test_backend_never_trusts_forwarded_headers_from_anywhere() -> None:
    trusted = _uvicorn_trusted()
    assert "*" not in trusted
    for entry in trusted:
        net = ipaddress.ip_network(entry if "/" in entry else f"{entry}/32")
        assert net.is_private or net.is_loopback, entry


def test_uvicorn_and_nginx_trust_the_same_networks() -> None:
    norm = lambda nets: {str(ipaddress.ip_network(n if "/" in n else f"{n}/32")) for n in nets}  # noqa: E731
    assert norm(_uvicorn_trusted()) == norm(_nginx_trusted())
