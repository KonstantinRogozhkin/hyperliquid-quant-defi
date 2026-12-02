#!/usr/bin/env python3
"""Run one read-only Micro-Alpha Paper Sleeve (:00 Settlement + H2 Liq-Wall Bounce) tick."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_micro_alpha_paper as mapaper  # noqa: E402
from hl_quant import hl_spot_perp_arb as sparb  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k and not os.environ.get(k):
            os.environ[k] = v.strip().strip('"').strip("'")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _fetch_live_hl_marks_and_funding() -> tuple[dict[str, float], dict[str, float]]:
    """Fetch live HyperCore markPx and hourly funding (bps) via metaAndAssetCtxs, with allMids mark-only fallback."""
    marks: dict[str, float] = {}
    funding_bps: dict[str, float] = {}
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post("https://api.hyperliquid.xyz/info", json={"type": "metaAndAssetCtxs"})
            if resp.status_code == 200 and isinstance(resp.json(), list) and len(resp.json()) >= 2:
                meta, ctxs = resp.json()[0], resp.json()[1]
                for u, ctx in zip((meta or {}).get("universe") or [], ctxs or [], strict=False):
                    if not isinstance(u, dict) or not isinstance(ctx, dict) or u.get("isDelisted"):
                        continue
                    coin = str(u.get("name") or "").strip().upper()
                    if not coin:
                        continue
                    try:
                        mk = float(ctx.get("markPx") or 0.0)
                        if mk > 0.0:
                            marks[coin] = mk
                    except (TypeError, ValueError):
                        pass
                    try:
                        if ctx.get("funding") is not None:
                            fh = float(ctx["funding"])
                            funding_bps[coin] = fh * 1e4
                    except (TypeError, ValueError):
                        pass
                if marks:
                    return marks, funding_bps

            resp_mids = client.post("https://api.hyperliquid.xyz/info", json={"type": "allMids"})
            if resp_mids.status_code == 200 and isinstance(resp_mids.json(), dict):
                for k, v in resp_mids.json().items():
                    try:
                        fv = float(v)
                        if fv > 0.0:
                            marks[str(k).strip().upper()] = fv
                    except (TypeError, ValueError):
                        continue
    except Exception:
        pass
    return marks, funding_bps


def _fetch_settled_funding_bps_for_open_positions(
    state_dir: Path,
    now_ms: int,
    default_hedge_coin: str = "BTC",
) -> dict[str, float]:
    """Fetch realized HyperCore ``fundingHistory`` rate sums (in bps) across crossed ``:00`` boundaries."""
    state_path = state_dir / "state.json"
    if not state_path.is_file():
        return {}
    try:
        st = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    raw_spos = st.get("settlement_positions") if isinstance(st, dict) else None
    if not isinstance(raw_spos, dict) or not raw_spos:
        return {}
    coins_by_start_ms: dict[int, set[str]] = {}
    now_hour = now_ms // 3_600_000
    for coin_k, spos in raw_spos.items():
        if not isinstance(spos, dict):
            continue
        opened_ms = int(spos.get("opened_ms") or 0)
        if opened_ms <= 0 or now_hour <= (opened_ms // 3_600_000):
            continue
        start_bucket_ms = ((opened_ms // 3_600_000) * 3_600_000) + 1
        c_u = str(spos.get("coin") or coin_k).strip().upper()
        if c_u:
            coins_by_start_ms.setdefault(start_bucket_ms, set()).add(c_u)
        if bool(spos.get("beta_hedged", False)):
            h_u = str(spos.get("hedge_coin") or default_hedge_coin).strip().upper()
            if h_u:
                coins_by_start_ms.setdefault(start_bucket_ms, set()).add(h_u)
    if not coins_by_start_ms:
        return {}
    settled_bps: dict[str, float] = {}
    try:
        with httpx.Client(timeout=8.0) as client:
            for start_ms, coins in coins_by_start_ms.items():
                rates = sparb.fetch_settled_funding_sum(client, sorted(coins), start_ms, now_ms)
                for c_sym, rate_dec in rates.items():
                    settled_bps[str(c_sym).strip().upper()] = float(rate_dec) * 1e4
    except Exception:
        pass
    return settled_bps


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_micro_alpha_paper", help="Append-only paper ledger directory"),
    snapshot_path: Path | None = typer.Option(None, help="Optional hl_liq_funding/latest.json or snapshot.json path"),
    max_slots: int = typer.Option(6, help="Max concurrent H2 bounce orders / settlement slots"),
    settlement_min_oi_usd: float = typer.Option(10_000_000.0, help="Min OI ($) for :00 settlement capture"),
    settlement_min_capture_1m_bps: float = typer.Option(5.0, help="Min 1m net capture (bps) for :00 settlement"),
    settlement_min_capture_5m_bps: float = typer.Option(5.0, help="Min 5m net capture (bps) for :00 settlement"),
    h2_min_wall_usd: float = typer.Option(25_000_000.0, help="Min liquidation wall ($) within 3% of mark"),
    settlement_max_hold_minutes: float = typer.Option(8.0, help="Hard timeout (minutes) for :00 settlement directional holds (t-5m -> t+3m)"),
    settlement_post_hour_max_minutes: float = typer.Option(5.0, help="Max post-:00 minutes allowed before mandatory settlement exit"),
    min_tick_interval_ms: int = typer.Option(120_000, help="Minimum sub-hourly spacing (ms) between :58 entry and :03 exit ticks"),
    enforce_settlement_entry_window: bool = typer.Option(True, "--enforce-entry-window/--no-enforce-entry-window", help="Restrict :00 settlement opens to UTC :55..:59"),
    settlement_beta_hedge: bool = typer.Option(True, "--beta-hedge/--no-beta-hedge", help="Hedge :00 settlement directional beta via BTC/ETH perp"),
    exit_only: bool = typer.Option(False, "--exit-only", help="Manage open orders/positions without new entries"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    cfg = mapaper.MicroAlphaPaperConfig(
        max_slots=max_slots,
        settlement_min_oi_usd=settlement_min_oi_usd,
        settlement_min_capture_1m_bps=settlement_min_capture_1m_bps,
        settlement_min_capture_5m_bps=settlement_min_capture_5m_bps,
        settlement_max_hold_minutes=settlement_max_hold_minutes,
        settlement_post_hour_max_minutes=settlement_post_hour_max_minutes,
        min_tick_interval_ms=min_tick_interval_ms,
        enforce_settlement_entry_window=enforce_settlement_entry_window,
        settlement_beta_hedge=settlement_beta_hedge,
        h2_min_wall_usd=h2_min_wall_usd,
    )
    now_ms = int(time.time() * 1000)
    live_marks, live_funding_bps = _fetch_live_hl_marks_and_funding()
    settled_funding_bps = _fetch_settled_funding_bps_for_open_positions(
        state_dir,
        now_ms=now_ms,
        default_hedge_coin=cfg.settlement_hedge_coin,
    )
    res = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        snapshot_path=snapshot_path,
        live_marks=live_marks or None,
        live_funding_hourly_bps=live_funding_bps or None,
        settled_funding_hourly_bps=settled_funding_bps or None,
        exit_only=exit_only,
    )
    if res.get("status") == "duplicate_hour_skipped":
        typer.echo(json.dumps({"status": "duplicate_hour_skipped", "ts_ms": res["tick"]["ts_ms"]}))
        return

    md = mapaper.format_micro_alpha_paper_markdown(res)
    _write_text_atomic(state_dir / "report.md", md)
    if report_path is not None:
        _write_text_atomic(report_path, md)

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials((ROOT / ".env",))
        if token and chat_id:
            try:
                rich = mapaper.format_micro_alpha_paper_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
