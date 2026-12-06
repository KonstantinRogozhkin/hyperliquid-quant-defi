#!/usr/bin/env python3
"""Run one read-only live L2 Paper / Shadow tick for the Hyperliquid metamodel.

Fetches trailing 10-day 1h bars & funding for top liquid HL x Bybit/Binance coins,
pulls live HL L2 orderbooks for all active/traded coins, updates the paper ledger,
and prints a concise JSON status line. Zero orders placed.
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np
import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import alpha_families as af  # noqa: E402
from hl_quant import cex_perp_public as cex  # noqa: E402
from hl_quant import funding_arb as fa  # noqa: E402
from hl_quant import hyperliquid as hl  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402
from hl_quant import universe_selection as us  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_metamodel", help="Paper ledger directory"),
    max_coins: int = typer.Option(35, min=10, max=100, help="Top liquid HL x Bybit coins to track"),
    lookback_days: int = typer.Option(30, min=16, max=60, help="Trailing days (>=30 for full 30d liquidity window)"),
    starting_capital_usd: float = typer.Option(100_000.0),
    hl_fee_bps: float = typer.Option(
        5.0,
        help="All-in cost of one HL trade (bps). 5.0 = median measured passive ALO cost on portfolio coins "
        "(fill rate, adverse selection, taker fallback): docs/reports/2026-11-26/hl_alo_fill_portfolio_coins.md",
    ),
    hl_spread_fraction: float = typer.Option(0.0, help="Extra share of the live HL spread on top of --hl-fee-bps"),
    cex_fee_bps: float = typer.Option(2.0, help="CEX maker fee (bps); CEX execution was not measured"),
    cex_spread_fraction: float = typer.Option(0.5, help="Share of the live HL spread charged on the CEX leg"),
    rebalance_deadband: float = typer.Option(
        0.04,
        min=0.0,
        max=0.15,
        help="Minimum single-leg weight change required to rebalance an existing same-direction position (suppresses micro-turnover fee bleed)",
    ),
    min_position_weight: float = typer.Option(
        0.015,
        min=0.0,
        max=0.10,
        help="Minimum gross weight required to open a new coin leg (blocks sub-$1.5k micro-dust positions)",
    ),
    max_entry_l2_spread_bps: float = typer.Option(
        8.0,
        min=0.0,
        max=100.0,
        help="Maximum live HL L2 spread (bps) allowed when opening a new coin leg (blocks thin meme books)",
    ),
    max_adverse_xs_funding_apr_pct: float = typer.Option(
        25.0,
        min=0.0,
        max=200.0,
        help="Block unhedged HL-only XS entries paying worse than -N% trailing 24h funding APR",
    ),
    prune_legacy_positions: bool = typer.Option(
        True,
        help="Close already-held dust (<1.5%) or wide-spread (>8bps) unhedged legacy legs",
    ),
    xs_turnover_scale: float = typer.Option(
        0.0,
        min=0.0,
        max=1.0,
        help="Scale factor for high-turnover hl_xs_price_reversal_mom sleeves at 5.0 bps HL execution cost (0.0 = pure carry only)",
    ),
    max_tick_nav_jump_pct: float = typer.Option(
        8.0,
        min=0.0,
        max=50.0,
        help="Bounded NAV Sanity Guard single-tick MTM jump threshold (%)",
    ),
    attribution_json: Path = typer.Option(
        ROOT / "data/paper/hl_testnet_attribution/attribution.json",
        help="Optional live Testnet attribution JSON used when --apply-testnet-alo-throttle is enabled",
    ),
    apply_testnet_alo_throttle: bool = typer.Option(
        False,
        help="Throttle Mainnet paper reversal sleeves using Testnet ALO fill rate (off by default to keep Mainnet benchmark independent of thin Testnet books)",
    ),
    telegram: bool = typer.Option(False, help="Send HTML summary to Telegram on new tick"),
) -> None:
    now = hl.current_time_ms()
    floor_hour_ms = now - now % fa.HOUR_MS
    end_ms = floor_hour_ms - 1
    # Funding settlements occur ON the `:00:00.xxx` boundary (`floor_hour_ms` + sub-second engine jitter),
    # whereas `end_ms` is `XX:59:59.999` for completed candle opens; `collect_funding` includes `:00:00.xxx`
    # jitter for canonical settlement hour `<= fund_end_ms`.
    fund_end_ms = floor_hour_ms
    start_ms = end_ms + 1 - lookback_days * 24 * fa.HOUR_MS

    def _build_hl_only_panel(hl_funding: pd.DataFrame, hl_bars: pd.DataFrame) -> pd.DataFrame:
        b_start = int(hl_bars["open_time_ms"].min())
        b_end = int(hl_bars["open_time_ms"].max())
        grid = np.arange(b_start, b_end + 1, fa.HOUR_MS, dtype="int64")
        p = pd.DataFrame(index=pd.Index(grid, name="hour_ms"))
        clean_close = hl_bars.set_index("open_time_ms")["close"].astype(float).replace(0.0, np.nan)
        clean_close = clean_close[~clean_close.index.duplicated(keep="last")].reindex(grid)
        ff_close = clean_close.ffill()
        p["hl_close"] = clean_close
        p["hl_ret"] = (ff_close / ff_close.shift(1) - 1.0).where(clean_close.notna(), 0.0).fillna(0.0)
        vol = hl_bars.set_index("open_time_ms")["volume"].astype(float)
        vol = vol[~vol.index.duplicated(keep="last")].reindex(grid)
        p["hl_notional_usd"] = clean_close * vol
        settle = (hl_funding["time_ms"].astype("int64") // fa.HOUR_MS) * fa.HOUR_MS
        rates = pd.Series(hl_funding["funding_rate"].astype(float).to_numpy(), index=settle.to_numpy()).groupby(level=0).sum()
        p["hl_fund_next"] = rates.reindex(grid + fa.HOUR_MS).fillna(0.0).to_numpy()
        known = rates[rates.index <= grid[-1]]
        diffs_h = np.diff(known.index.to_numpy()) / fa.HOUR_MS if len(known) >= 2 else np.array([], dtype=float)
        pos_diffs = diffs_h[np.isfinite(diffs_h) & (diffs_h > 0)]
        def_int = float(np.median(pos_diffs)) if len(pos_diffs) >= 1 else 1.0
        int_h = pd.Series(np.diff(known.index.to_numpy(), prepend=np.nan) / fa.HOUR_MS, index=known.index).fillna(def_int).clip(lower=1.0)
        p["hl_rate_h"] = (known / int_h).reindex(grid, method="ffill", limit=24).to_numpy()
        p["hl_event_now"] = rates.reindex(grid).notna().to_numpy()
        for col in ("bybit_close", "bybit_ret", "bybit_notional_usd", "bybit_fund_next", "bybit_rate_h", "bybit_spread_h"):
            p[col] = np.nan
        p["bybit_event_now"] = False
        return p

    frames: list[pd.DataFrame] = []
    with (
        hl.HyperliquidInfoClient(request_delay_s=0.03) as hl_client,
        cex.default_client("bybit") as by_client,
        cex.default_client("binance") as bn_client,
        cex.default_client("okx") as okx_client,
    ):
        cands = us.discover_common_coins(hl_client, by_client, "bybit", min_prefilter_vol_usd=1_000_000.0, max_coins=max_coins)
        # Coins already held must always be refreshed, even after they drop out of the
        # current top-N by volume; otherwise the tracker cannot mark them to market.
        state_path = state_dir / "state.json"
        if state_path.exists():
            _st_raw = json.loads(state_path.read_text())
            _held_set = set(_st_raw.get("positions", {}))
            for _sw_map in (_st_raw.get("sleeve_hl_weights") or {}).values():
                if isinstance(_sw_map, dict):
                    _held_set.update(_sw_map.keys())
            held = sorted(_held_set)
        else:
            held = []
        known = {c.coin for c in cands}
        cands = cands + [
            us.CoinCandidate(coin=c, cex_symbol=us.cex_symbol(c), hl_day_notional_usd=0.0, hl_oi_usd=0.0)
            for c in held
            if c not in known
        ]
        try:
            bn_syms = us._binance_perp_symbols(bn_client)
        except Exception:  # noqa: BLE001
            bn_syms = set()
        cache_lock = threading.Lock()
        tick_cache: dict[tuple[str, str], Any] = {}

        def _cached(key: tuple[str, str], fn: Any) -> Any:
            with cache_lock:
                if key in tick_cache:
                    return tick_cache[key]
            val = fn()
            with cache_lock:
                tick_cache[key] = val
            return val

        def _fetch_coin_panel(cand: us.CoinCandidate) -> tuple[str, pd.DataFrame] | None:
            c, sym = cand.coin, cand.cex_symbol
            try:
                hl_f = _cached(
                    ("hl_f", c),
                    lambda: hl.collect_funding(hl_client, c, start_ms, fund_end_ms, now_ms=now).rows,
                )
                hl_b = _cached(
                    ("hl_b", c),
                    lambda: hl.collect_candles(hl_client, c, "1h", start_ms, end_ms, now_ms=now).rows,
                )
                if hl_f.empty or hl_b.empty:
                    return None
                try:
                    by_f = _cached(
                        ("bybit_f", sym),
                        lambda: cex.collect_funding(by_client, "bybit", sym, start_ms, fund_end_ms, now_ms=now).rows,
                    )
                    by_b = _cached(
                        ("bybit_b", sym),
                        lambda: cex.collect_klines_1h(by_client, "bybit", sym, start_ms, end_ms, now_ms=now).rows,
                    )
                except Exception:  # noqa: BLE001
                    by_f, by_b = pd.DataFrame(), pd.DataFrame()
                if not by_f.empty and not by_b.empty:
                    panel = fa.build_panel(hl_f, by_f, hl_b, by_b).rename(
                        columns={
                            "cex_close": "bybit_close",
                            "cex_ret": "bybit_ret",
                            "cex_notional_usd": "bybit_notional_usd",
                            "cex_fund_next": "bybit_fund_next",
                            "cex_rate_h": "bybit_rate_h",
                            "cex_event_now": "bybit_event_now",
                            "spread_h": "bybit_spread_h",
                        }
                    )
                else:
                    # Keep HL-only / Binance / OKX coins in WideMarket even when Bybit delists or lacks history.
                    panel = _build_hl_only_panel(hl_f, hl_b)
                if sym in bn_syms:
                    try:
                        bn_f = _cached(
                            ("binance_f", sym),
                            lambda: cex.collect_funding(bn_client, "binance", sym, start_ms, fund_end_ms, now_ms=now).rows,
                        )
                        bn_b = _cached(
                            ("binance_b", sym),
                            lambda: cex.collect_klines_1h(bn_client, "binance", sym, start_ms, end_ms, now_ms=now).rows,
                        )
                        if not bn_f.empty and not bn_b.empty:
                            p_bn = fa.build_panel(hl_f, bn_f, hl_b, bn_b)[
                                ["cex_close", "cex_ret", "cex_notional_usd", "cex_fund_next", "cex_rate_h", "spread_h"]
                            ].rename(
                                columns={
                                    "cex_close": "binance_close",
                                    "cex_ret": "binance_ret",
                                    "cex_notional_usd": "binance_notional_usd",
                                    "cex_fund_next": "binance_fund_next",
                                    "cex_rate_h": "binance_rate_h",
                                    "spread_h": "binance_spread_h",
                                }
                            )
                            panel = panel.join(p_bn, how="left")
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    okx_sym = cex.okx_symbol(c)
                    okx_f = _cached(
                        ("okx_f", okx_sym),
                        lambda: cex.collect_funding(okx_client, "okx", okx_sym, start_ms, fund_end_ms, now_ms=now).rows,
                    )
                    okx_b = _cached(
                        ("okx_b", okx_sym),
                        lambda: cex.collect_klines_1h(okx_client, "okx", okx_sym, start_ms, end_ms, now_ms=now, hl_coin=c).rows,
                    )
                    if not okx_f.empty and not okx_b.empty:
                        p_okx = fa.build_panel(hl_f, okx_f, hl_b, okx_b)[
                            ["cex_close", "cex_ret", "cex_notional_usd", "cex_fund_next", "cex_rate_h", "spread_h"]
                        ].rename(
                            columns={
                                "cex_close": "okx_close",
                                "cex_ret": "okx_ret",
                                "cex_notional_usd": "okx_notional_usd",
                                "cex_fund_next": "okx_fund_next",
                                "cex_rate_h": "okx_rate_h",
                                "spread_h": "okx_spread_h",
                            }
                        )
                        panel = panel.join(p_okx, how="left")
                except Exception:  # noqa: BLE001
                    pass
                for prefix in ("binance", "okx"):
                    for suffix in ("close", "ret", "notional_usd", "fund_next", "rate_h", "spread_h"):
                        col = f"{prefix}_{suffix}"
                        if col not in panel.columns:
                            panel[col] = np.nan
                panel["coin"] = c
                return c, panel.reset_index()
            except Exception:  # noqa: BLE001
                return None

        tracked_coins: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(_fetch_coin_panel, cand) for cand in cands]
            for fut in futures:
                res = fut.result()
                if res is not None:
                    coin_name, panel_df = res
                    frames.append(panel_df)
                    tracked_coins.append(coin_name)

        if not frames:
            raise typer.Exit(code=1)
        bundle = pd.concat(frames, ignore_index=True)
        market = af.build_wide_market(bundle)

        # Fetch synchronous live HL L2 quotes & CEX BBO mid prices concurrently using shared per-tick quote cache
        # so delta-neutral MTM does not mix `:07` HL prices with `:00` CEX candle closes.
        cex_sym_by_coin = {c: us.cex_symbol(c) for c in tracked_coins}
        okx_sym_by_coin = {c: cex.okx_symbol(c) for c in tracked_coins}
        cex_mid_prices: dict[str, dict[str, float]] = {"bybit": {}, "binance": {}, "okx": {}}

        def _fetch_venue_mids(venue_name: str, v_client: Any, sym_map: dict[str, str]) -> dict[str, float]:
            try:
                raw_mids = _cached(
                    ("live_mids", venue_name),
                    lambda: cex.fetch_live_mid_prices(v_client, venue_name, sym_map),
                )
                return {c: raw_mids[s] for c, s in sym_map.items() if s in raw_mids}
            except Exception:  # noqa: BLE001
                return {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as q_pool:
            hl_q_fut = q_pool.submit(
                lambda: _cached(("hl_quotes", ",".join(tracked_coins)), lambda: pt.fetch_l2_quotes(hl_client, tracked_coins))
            )
            venue_futs = {
                v_name: q_pool.submit(_fetch_venue_mids, v_name, v_client, sym_map)
                for v_name, v_client, sym_map in (
                    ("bybit", by_client, cex_sym_by_coin),
                    ("binance", bn_client, cex_sym_by_coin),
                    ("okx", okx_client, okx_sym_by_coin),
                )
            }
            quotes = hl_q_fut.result()
            for v_name, v_fut in venue_futs.items():
                cex_mid_prices[v_name] = v_fut.result()

    base_sleeves = pt.scale_high_turnover_sleeves(pt.default_frozen_metamodel(), xs_scale=xs_turnover_scale)
    sleeves = base_sleeves
    if apply_testnet_alo_throttle and attribution_json.is_file():
        try:
            obs_fill = json.loads(attribution_json.read_text()).get("real_alo_fill_rate_pct")
            if obs_fill is not None:
                sleeves = pt.apply_alo_fill_rate_throttle(base_sleeves, float(obs_fill))
        except Exception:  # noqa: BLE001
            pass

    result = pt.run_paper_tick(
        market,
        quotes,
        state_dir=state_dir,
        sleeves=sleeves,
        starting_capital_usd=starting_capital_usd,
        hl_fee_bps=hl_fee_bps,
        cex_fee_bps=cex_fee_bps,
        l2_spread_fraction=cex_spread_fraction,
        hl_spread_fraction=hl_spread_fraction,
        cex_mid_prices=cex_mid_prices,
        rebalance_deadband_weight=rebalance_deadband,
        min_position_weight=min_position_weight,
        max_entry_l2_spread_bps=max_entry_l2_spread_bps,
        max_adverse_xs_funding_apr_pct=max_adverse_xs_funding_apr_pct,
        prune_legacy_positions=prune_legacy_positions,
        max_tick_nav_jump_pct=max_tick_nav_jump_pct,
        config_sleeves=base_sleeves,
        static_config_overrides={
            "apply_testnet_alo_throttle": apply_testnet_alo_throttle,
            "xs_turnover_scale": xs_turnover_scale,
        },
    )
    if telegram and result.get("status") == "ok":
        state = json.loads((state_dir / "state.json").read_text())
        ticks_path = state_dir / "ticks.parquet"
        ticks_df = pd.read_parquet(ticks_path) if ticks_path.exists() else None
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich_html = pt.format_telegram_rich_html(result, state, ticks_df=ticks_df)
                tg = pt.send_telegram_rich_message(rich_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                result["telegram"] = tg
            except Exception as exc:  # noqa: BLE001
                result["telegram"] = {"ok": False, "error": str(exc)}
        else:
            result["telegram"] = {"ok": False, "reason": "missing_credentials"}
    typer.echo(json.dumps(result, default=str))
    if result.get("status") == "held_coins_missing":
        # Ledger left untouched; a non-zero exit makes the skipped tick visible in cron logs.
        raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
