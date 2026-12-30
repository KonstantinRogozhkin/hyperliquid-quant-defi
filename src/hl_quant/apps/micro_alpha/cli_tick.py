"""One micro-alpha tick as the CLI runs it: clamp the flags, fetch the live inputs, run the tick, write the report.

Former body of ``main()`` in ``scripts/analytics/run_hl_micro_alpha_paper_tick.py``. The helpers are looked up in
this module, so tests stub them with ``tests.micro_alpha_patching.patch_micro_alpha``.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import typer

from hl_quant import hl_payback as pb
from hl_quant import paper_tracker as pt
from hl_quant.apps.micro_alpha.config import MicroAlphaPaperConfig
from hl_quant.apps.micro_alpha.live_inputs import (
    _extract_snapshot_coins,
    _fetch_live_betas,
    _fetch_live_hl_market_context,
    _fetch_live_settlement_micro_rows,
    _fetch_resting_bounce_candle_ranges,
    _fetch_settled_funding_bps_for_open_positions,
    _resolve_live_l1_bbo_spreads,
)
from hl_quant.apps.micro_alpha.reports import (
    format_micro_alpha_paper_markdown,
    format_micro_alpha_paper_telegram_rich_html,
)
from hl_quant.apps.micro_alpha.tick import run_micro_alpha_paper_tick


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def resolve_cli_config(
    raw: MicroAlphaPaperConfig, *, state_dir: Path, idle_cash_lending_apr_pct: float | None
) -> MicroAlphaPaperConfig:
    """Clamp the CLI flags; without an explicit Tier-0 rate take the live reserve benchmark."""
    eff_tier0_apr = (
        float(idle_cash_lending_apr_pct)
        if idle_cash_lending_apr_pct is not None
        else float(pb.resolve_live_reserve_benchmark_apr(state_dir.parent, default_tier0_apr_pct=10.42)[0])
    )
    return replace(
        raw,
        settlement_max_hold_minutes=min(30.0, max(1.0, float(raw.settlement_max_hold_minutes))),
        settlement_post_hour_max_minutes=min(20.0, max(1.0, float(raw.settlement_post_hour_max_minutes))),
        idle_cash_lending_apr_pct=round(max(0.0, eff_tier0_apr), 4),
        use_live_reserve_benchmark=(idle_cash_lending_apr_pct is None),
        min_adaptive_clip_usd=max(50.0, float(raw.min_adaptive_clip_usd)),
        min_adaptive_clip_scale=max(0.05, min(1.0, float(raw.min_adaptive_clip_scale))),
        settlement_oi_scaled_min_oi_usd=max(0.0, float(raw.settlement_oi_scaled_min_oi_usd)),
        settlement_max_clip_oi_share=max(0.0, float(raw.settlement_max_clip_oi_share)),
        settlement_oi_scaled_max_slippage_bps=max(0.0, float(raw.settlement_oi_scaled_max_slippage_bps)),
        settlement_max_spread_bps=max(0.0, float(raw.settlement_max_spread_bps)),
        settlement_spread_ev_mult=max(0.0, float(raw.settlement_spread_ev_mult)),
        settlement_wide_spread_scale_bps=max(0.0, float(raw.settlement_wide_spread_scale_bps)),
        settlement_wide_spread_slot_scale=max(0.10, min(1.0, float(raw.settlement_wide_spread_slot_scale))),
    )


def gather_live_inputs(
    cfg: MicroAlphaPaperConfig,
    *,
    state_dir: Path,
    snapshot_path: Path | None,
    now_ms: int,
    exit_only: bool,
    enable_live_settlement_scan: bool,
) -> dict[str, Any]:
    """Fetch every live map of the tick; an empty map becomes ``None``. The scans run only in the entry window."""
    live_marks, live_funding_bps, live_oi_usd, live_impact_spread_bps = _fetch_live_hl_market_context()
    settled_funding_bps = _fetch_settled_funding_bps_for_open_positions(
        state_dir,
        now_ms=now_ms,
        default_hedge_coin=cfg.settlement_hedge_coin,
    )
    dt_utc = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
    sec_in_hour = dt_utc.minute * 60 + dt_utc.second
    in_entry_window = (not cfg.enforce_settlement_entry_window) or (
        cfg.settlement_entry_window_start_sec <= sec_in_hour <= cfg.settlement_entry_window_end_sec
    )
    eff_min_oi_scan = (
        cfg.settlement_tier2_min_oi_usd
        if (0.0 < cfg.settlement_tier2_min_oi_usd < cfg.settlement_min_oi_usd)
        else cfg.settlement_min_oi_usd
    )
    if cfg.enable_oi_scaled_clip_gate and cfg.settlement_oi_scaled_min_oi_usd > 0.0:
        eff_min_oi_scan = min(eff_min_oi_scan, float(cfg.settlement_oi_scaled_min_oi_usd))
    live_micro_rows: list[dict[str, Any]] = []
    if enable_live_settlement_scan and not exit_only and in_entry_window:
        live_micro_rows = _fetch_live_settlement_micro_rows(
            live_marks,
            live_funding_bps,
            live_oi_usd,
            now_ms=now_ms,
            min_abs_apr_pct=cfg.settlement_min_abs_apr_pct,
            min_pos_apr_pct=cfg.settlement_min_pos_apr_pct,
            min_oi_usd=eff_min_oi_scan,
            round_trip_maker_bps=cfg.effective_settlement_rt_cost_bps,
        )
    cand_coins = sorted(
        set(_extract_snapshot_coins(state_dir, snapshot_path))
        | {str(r.get("coin") or "").strip().upper() for r in live_micro_rows if r.get("coin")}
    )
    live_bbo_spread_bps, live_bbo_source_by_coin, live_l2_books = _resolve_live_l1_bbo_spreads(
        data_root=state_dir.parent,
        live_funding_bps=live_funding_bps,
        live_oi_usd=live_oi_usd,
        impact_spread_bps=live_impact_spread_bps,
        cand_coins=cand_coins,
        now_ms=now_ms,
        min_abs_apr_pct=min(
            x
            for x in (cfg.settlement_min_abs_apr_pct, cfg.settlement_min_pos_apr_pct)
            if x > 0.0
        )
        if (cfg.settlement_min_abs_apr_pct > 0.0 or cfg.settlement_min_pos_apr_pct > 0.0)
        else 50.0,
        allow_network_l2=(not exit_only and in_entry_window),
    )
    live_residual_vols: dict[str, float] = {}
    live_betas = _fetch_live_betas(
        cand_coins,
        now_ms=now_ms,
        hedge_coin=cfg.settlement_hedge_coin,
        out_residual_vol_18m_bps=live_residual_vols,
        hedged=cfg.settlement_beta_hedge,
    )
    live_candle_ranges = _fetch_resting_bounce_candle_ranges(state_dir, now_ms=now_ms)
    return {
        "live_marks": live_marks or None,
        "live_funding_hourly_bps": live_funding_bps or None,
        "settled_funding_hourly_bps": settled_funding_bps or None,
        "live_betas": live_betas or None,
        "live_residual_vol_18m_bps": live_residual_vols or None,
        "live_funding_micro_rows": live_micro_rows or None,
        "live_oi_usd": live_oi_usd or None,
        "live_bbo_spread_bps": live_bbo_spread_bps or None,
        "live_impact_spread_bps": live_impact_spread_bps or None,
        "live_bbo_source_by_coin": live_bbo_source_by_coin or None,
        "live_candle_ranges": live_candle_ranges or None,
        "live_l2_books": live_l2_books or None,
    }


def _send_telegram(res: dict[str, Any], env_file: Path) -> None:
    token, chat_id, thread_id = pt.load_telegram_credentials((env_file,))
    if token and chat_id:
        try:
            rich = format_micro_alpha_paper_telegram_rich_html(res)
            tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            typer.echo(f"telegram={json.dumps(tg)}", err=True)
        except Exception as exc:
            typer.echo(f"telegram_warn={exc}", err=True)


def run_cli_tick(
    raw_cfg: MicroAlphaPaperConfig,
    *,
    state_dir: Path,
    idle_cash_lending_apr_pct: float | None,
    snapshot_path: Path | None,
    onchain_snapshot_path: Path | None,
    enable_live_settlement_scan: bool,
    exit_only: bool,
    report_path: Path | None,
    telegram: bool,
    env_file: Path,
) -> None:
    """Run one tick on live inputs, then print the report and store it next to the ledger."""
    cfg = resolve_cli_config(raw_cfg, state_dir=state_dir, idle_cash_lending_apr_pct=idle_cash_lending_apr_pct)
    now_ms = int(time.time() * 1000)
    live_inputs = gather_live_inputs(
        cfg,
        state_dir=state_dir,
        snapshot_path=snapshot_path,
        now_ms=now_ms,
        exit_only=exit_only,
        enable_live_settlement_scan=enable_live_settlement_scan,
    )
    res = run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        snapshot_path=snapshot_path,
        onchain_snapshot_path=onchain_snapshot_path,
        exit_only=exit_only,
        **live_inputs,
    )
    if res.get("status") == "duplicate_hour_skipped":
        typer.echo(json.dumps({"status": "duplicate_hour_skipped", "ts_ms": res["tick"]["ts_ms"]}))
        return

    md = format_micro_alpha_paper_markdown(res)
    _write_text_atomic(state_dir / "report.md", md)
    if report_path is not None:
        _write_text_atomic(report_path, md)
    if telegram:
        _send_telegram(res, env_file)
    typer.echo(md)
