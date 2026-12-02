#!/usr/bin/env python3
"""Hyperliquid Testnet ALO execution runner (dry-run by default, hard-pinned to Testnet).

Reads HL target weights from ``data/paper/hl_metamodel/state.json`` (or ``--targets``),
fetches live Hyperliquid Testnet metadata + L2 top-of-book, runs kill-switch checks,
and plans (or executes on Testnet if ``--execute-testnet`` + Testnet keys are set)
sliced post-only ``ALO`` child orders.
"""

from __future__ import annotations

import json
import math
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

from hl_quant import hl_post_trade_attribution as pta  # noqa: E402
from hl_quant import hl_testnet_executor as ex  # noqa: E402
from hl_quant import hl_testnet_risk as risk  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _strip_dotenv_value(raw_val: str) -> str:
    val = raw_val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return val[1:-1]
    for idx, ch in enumerate(val):
        if ch == "#" and (idx == 0 or val[idx - 1].isspace()):
            val = val[:idx].strip()
            break
    return val.strip('"').strip("'")


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        if k and not os.environ.get(k):
            os.environ[k] = _strip_dotenv_value(v)


def _env_float(name: str, fallback: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return fallback
    try:
        val = float(raw)
        return val if math.isfinite(val) else fallback
    except ValueError:
        return fallback


def _default_paper_root() -> Path:
    data_root = os.environ.get("HL_DATA_ROOT", "").strip()
    if data_root:
        return Path(data_root)
    data_dir = os.environ.get("HL_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir) / "paper"
    return ROOT / "data/paper"


_load_stat_arb_targets = ex.stat_arb_state_to_target_weights


def _load_h6_stressed_coins(onchain_events_json: Path | None) -> set[str]:
    """Return coins flagged with H6 mark/oracle or crowded-funding stress (block new entries)."""
    if onchain_events_json is None or not onchain_events_json.is_file():
        return set()
    try:
        doc = json.loads(onchain_events_json.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if not isinstance(doc, dict):
        return set()
    out: set[str] = set()
    for ev in doc.get("h6_events") or []:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip()
        if not coin:
            continue
        stress_type = str(ev.get("stress_type") or "").strip().upper()
        if bool(ev.get("alert")) or stress_type in ("CROWDED_FUNDING_BASIS", "ORACLE_DECOUPLING"):
            out.add(coin)
    return out


def _load_targets(
    state_json: Path | None,
    targets_str: str | None,
    *,
    signal_source: str | None = None,
    stat_arb_state_json: Path | None = None,
    spot_perp_state_json: Path | None = None,
) -> dict[str, float]:
    try:
        return ex.resolve_executor_target_weights(
            state_json,
            targets_str,
            signal_source=signal_source,
            stat_arb_state_json=stat_arb_state_json,
            spot_perp_state_json=spot_perp_state_json,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def main(
    state_json: Path | None = typer.Option(None, help="Metamodel paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)"),
    signal_source: str | None = typer.Option(
        None,
        help="Target signal source: 'stat_arb', 'spot_perp', 'spot_perp+stat_arb', or 'metamodel' (or HL_TESTNET_SIGNAL_SOURCE)",
    ),
    stat_arb_state_json: Path | None = typer.Option(
        None,
        help="Stat-Arb paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    spot_perp_state_json: Path | None = typer.Option(
        None,
        help="Spot-Perp paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    allow_coins: str | None = typer.Option(
        None,
        help="Optional comma-separated coin allowlist for new entries (default: HL_TESTNET_ALLOW_COINS or 'BTC,ETH,SOL,HYPE'; '*'/'ALL' disables)",
    ),
    blocked_coins: str | None = typer.Option(
        None,
        help="Comma-separated coins blocked from new entries (default: HL_TESTNET_BLOCKED_COINS or 'WLFI'; 'NONE'/'-' disables)",
    ),
    targets: str | None = typer.Option(None, help="Optional override, e.g. BTC=0.10,ETH=-0.10"),
    execute_testnet: bool = typer.Option(False, help="Submit live orders to Hyperliquid TESTNET (requires env keys)"),
    simulated_equity_usd: float = typer.Option(10_000.0, help="Equity used in dry-run when no Testnet account is set"),
    max_child_usd: float | None = typer.Option(None, help="Max USD per sliced ALO child order (default: HL_TESTNET_MAX_CHILD_USD or 1000)"),
    allow_only_isolated: bool = typer.Option(False, help="Allow opening exchange onlyIsolated/strictIsolated coins"),
    default_isolated_leverage: int = typer.Option(2, help="Safe leverage cap for isolated-only coins when enabled"),
    default_cross_leverage: int = typer.Option(3, help="Default cross-margin leverage applied before new entries"),
    max_capital_loss_pct: float | None = typer.Option(
        None,
        help="Flatten and stay halted once equity is this % below net deposited capital (default: HL_TESTNET_MAX_CAPITAL_LOSS_PCT or 10.0; 0 disables)",
    ),
    max_entry_spread_bps: float | None = typer.Option(
        None,
        help="Max BBO spread (bps) allowed when opening new exposure (default: HL_TESTNET_MAX_ENTRY_SPREAD_BPS or 10.0; 0 disables)",
    ),
    min_entry_top5_depth_usd: float | None = typer.Option(
        None,
        help="Min top-5 L2 USD depth per side required for new entries (default: HL_TESTNET_MIN_TOP5_DEPTH_USD or 1000.0)",
    ),
    min_entry_depth_order_mult: float = typer.Option(
        5.0,
        help="Require top-5 L2 depth per side >= N x planned entry order notional",
    ),
    max_entry_oracle_dev_pct: float | None = typer.Option(
        None,
        help="Max book-mid deviation (%) from oracle allowed for new entries (default: HL_TESTNET_MAX_ORACLE_DEV_PCT or 0.15)",
    ),
    max_alt_coin_weight: float | None = typer.Option(
        None,
        help="Max single-coin weight for non-major altcoins outside BTC/ETH/SOL/HYPE (default: HL_TESTNET_MAX_ALT_WEIGHT or 0.05)",
    ),
    max_exit_oracle_collar_pct: float | None = typer.Option(
        None,
        help="Passive ALO price collar (%) around oracle on reduce-only closes when margin is healthy (default: HL_TESTNET_MAX_EXIT_COLLAR_PCT or 3.0)",
    ),
    max_abs_funding_apr_pct: float | None = typer.Option(
        None,
        help="Max |funding APR %| allowed for new entries (default: HL_TESTNET_MAX_ABS_FUNDING_APR_PCT or 150.0; 0 disables)",
    ),
    max_abs_premium_bps: float | None = typer.Option(
        None,
        help="Max |mark-oracle premium bps| allowed for new entries (default: HL_TESTNET_MAX_ABS_PREMIUM_BPS or 25.0; 0 disables)",
    ),
    min_entry_day_vol_usd: float | None = typer.Option(
        None,
        help="Min 24h notional volume (USD) required for new entries (default: HL_TESTNET_MIN_ENTRY_DAY_VOL_USD or 50000000.0; 0 disables)",
    ),
    min_entry_oi_usd: float | None = typer.Option(
        None,
        help="Min open interest (USD) required for new entries (default: HL_TESTNET_MIN_ENTRY_OI_USD or 15000000.0; 0 disables)",
    ),
    max_coin_unrealized_loss_pct_equity: float | None = typer.Option(
        None,
        help="Per-coin unrealized loss stop-loss (% of equity; default: HL_TESTNET_MAX_COIN_UNREALIZED_LOSS_PCT_EQUITY or 1.0; 0 disables)",
    ),
    max_post_trade_net_delta_pct: float | None = typer.Option(
        None,
        help="Max post-trade net delta (% of perp equity) in EXEC-10 gate (default: HL_TESTNET_MAX_POST_TRADE_NET_DELTA_PCT or 3.0)",
    ),
    neutralize_net: bool = typer.Option(True, help="Re-center HL weights to dollar-neutral for single-venue Testnet"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
    audit_log: Path | None = typer.Option(
        None, help="Append-only execution audit log (default: data/paper/hl_testnet_audit.jsonl in live mode)"
    ),
    hwm_state: Path = typer.Option(
        ROOT / "data/paper/hl_testnet_hwm.json", help="Persisted equity high-water mark for the drawdown kill-switch"
    ),
    mm_audit_log: Path = typer.Option(
        ROOT / "data/paper/hl_mm_testnet/mm_audit.jsonl",
        help="MM order log; its order ids (and their coins) are excluded from executor cancels/closes",
    ),
    mm_coins: str | None = typer.Option(
        None, help="Comma-separated coins owned by the MM on this address (default: env HL_MM_COINS)"
    ),
    onchain_events_json: Path = typer.Option(
        ROOT / "data/paper/hl_onchain_events/latest_snapshot.json",
        help="Onchain events snapshot JSON; H6-stressed coins are blocked from new entries",
    ),
    leg_chase_timeout_s: float = typer.Option(
        30.0,
        help="Seconds to wait for opposing ALO leg in paired trades before IOC chase or reduce-only unwind",
    ),
    max_unhedged_leg_usd: float = typer.Option(
        25.0,
        help="Max unhedged paired leg imbalance (USD) before leg-risk guard triggers",
    ),
) -> None:
    _load_dotenv(ROOT / ".env")
    paper_root = _default_paper_root()
    eff_state_json = state_json if state_json is not None else (paper_root / "hl_metamodel/state.json")
    eff_stat_arb_json = (
        stat_arb_state_json if stat_arb_state_json is not None else (paper_root / "hl_stat_arb_paper/state.json")
    )
    eff_spot_perp_json = (
        spot_perp_state_json if spot_perp_state_json is not None else (paper_root / "hl_spot_perp_arb/state.json")
    )
    target_weights = _load_targets(
        eff_state_json,
        targets,
        signal_source=signal_source,
        stat_arb_state_json=eff_stat_arb_json,
        spot_perp_state_json=eff_spot_perp_json,
    )
    raw_allow = allow_coins if allow_coins is not None else os.getenv("HL_TESTNET_ALLOW_COINS", "")
    if not raw_allow.strip():
        raw_allow = "BTC,ETH,SOL,HYPE"
    allow_set = {c.strip().upper() for c in raw_allow.split(",") if c.strip()}
    if allow_set and "*" not in allow_set and "ALL" not in allow_set:
        target_weights = {c: w for c, w in target_weights.items() if c.upper() in allow_set}
    account_addr = os.getenv("HL_TESTNET_ACCOUNT_ADDRESS", "").strip()
    priv_key = os.getenv("HL_TESTNET_PRIVATE_KEY", "").strip()

    eff_max_child_usd = max_child_usd if max_child_usd is not None else _env_float("HL_TESTNET_MAX_CHILD_USD", 1_000.0)
    eff_cap_loss_pct = (
        max_capital_loss_pct
        if max_capital_loss_pct is not None
        else _env_float("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", 10.0)
    )
    eff_spread_bps = (
        max_entry_spread_bps
        if max_entry_spread_bps is not None
        else _env_float("HL_TESTNET_MAX_ENTRY_SPREAD_BPS", 10.0)
    )
    eff_top5_depth_usd = (
        min_entry_top5_depth_usd
        if min_entry_top5_depth_usd is not None
        else _env_float("HL_TESTNET_MIN_TOP5_DEPTH_USD", 1_000.0)
    )
    eff_oracle_dev_pct = (
        max_entry_oracle_dev_pct
        if max_entry_oracle_dev_pct is not None
        else _env_float("HL_TESTNET_MAX_ORACLE_DEV_PCT", 0.15)
    )
    eff_alt_weight = (
        max_alt_coin_weight
        if max_alt_coin_weight is not None
        else _env_float("HL_TESTNET_MAX_ALT_WEIGHT", 0.05)
    )
    eff_exit_collar_pct = (
        max_exit_oracle_collar_pct
        if max_exit_oracle_collar_pct is not None
        else _env_float("HL_TESTNET_MAX_EXIT_COLLAR_PCT", 3.0)
    )
    eff_max_fund_apr = (
        max_abs_funding_apr_pct
        if max_abs_funding_apr_pct is not None
        else _env_float("HL_TESTNET_MAX_ABS_FUNDING_APR_PCT", 150.0)
    )
    eff_max_prem_bps = (
        max_abs_premium_bps
        if max_abs_premium_bps is not None
        else _env_float("HL_TESTNET_MAX_ABS_PREMIUM_BPS", 25.0)
    )
    eff_min_day_vol = (
        min_entry_day_vol_usd
        if min_entry_day_vol_usd is not None
        else _env_float("HL_TESTNET_MIN_ENTRY_DAY_VOL_USD", 50_000_000.0)
    )
    eff_min_oi = (
        min_entry_oi_usd
        if min_entry_oi_usd is not None
        else _env_float("HL_TESTNET_MIN_ENTRY_OI_USD", 15_000_000.0)
    )
    eff_coin_sl_pct = (
        max_coin_unrealized_loss_pct_equity
        if max_coin_unrealized_loss_pct_equity is not None
        else _env_float("HL_TESTNET_MAX_COIN_UNREALIZED_LOSS_PCT_EQUITY", 1.0)
    )
    eff_net_delta_pct = (
        max_post_trade_net_delta_pct
        if max_post_trade_net_delta_pct is not None
        else _env_float("HL_TESTNET_MAX_POST_TRADE_NET_DELTA_PCT", 3.0)
    )

    raw_blocked = blocked_coins if blocked_coins is not None else os.getenv("HL_TESTNET_BLOCKED_COINS", "")
    if not raw_blocked.strip():
        raw_blocked = "WLFI"
    eff_blocked_coins = tuple(
        c.strip().upper()
        for c in raw_blocked.split(",")
        if c.strip() and c.strip().upper() not in {"NONE", "-", "OFF"}
    )

    limits = ex.RiskLimits(
        max_child_usd=eff_max_child_usd,
        allow_only_isolated=allow_only_isolated,
        default_isolated_leverage=default_isolated_leverage,
        default_cross_leverage=default_cross_leverage,
        max_capital_loss_pct=eff_cap_loss_pct,
        max_entry_spread_bps=eff_spread_bps,
        min_entry_top5_depth_usd=eff_top5_depth_usd,
        min_entry_depth_order_mult=min_entry_depth_order_mult,
        max_entry_oracle_dev_pct=eff_oracle_dev_pct,
        max_alt_coin_weight=eff_alt_weight,
        max_exit_oracle_collar_pct=eff_exit_collar_pct,
        max_abs_funding_apr_pct=eff_max_fund_apr,
        max_abs_premium_bps=eff_max_prem_bps,
        min_entry_day_vol_usd=eff_min_day_vol,
        min_entry_oi_usd=eff_min_oi,
        max_coin_unrealized_loss_pct_equity=eff_coin_sl_pct,
        max_post_trade_net_delta_pct=eff_net_delta_pct,
        blocked_coins=eff_blocked_coins,
        block_settlement_alo_blackout=True,
        use_kappa_alo_offset=True,
    )
    with httpx.Client(timeout=15.0) as client:
        meta = ex.fetch_testnet_meta(client)
        # Keep only coins listed on Hyperliquid Testnet (and skip isolated-only coins unless opted in)
        filtered_isolated = sorted(c for c in target_weights if c in meta and meta[c].only_isolated and not allow_only_isolated)
        valid_targets = {
            c: w
            for c, w in target_weights.items()
            if c in meta and (allow_only_isolated or not meta[c].only_isolated)
        }
        if account_addr:
            account = ex.fetch_testnet_account(client, account_addr)
        else:
            account = ex.AccountSnapshot(
                equity_usd=simulated_equity_usd,
                free_margin_usd=simulated_equity_usd,
                positions_sz={},
                open_orders=[],
                observed_at_ms=int(time.time() * 1000),
            )
        mm_order_oids = ex.load_logged_order_oids(mm_audit_log)
        mm_recent_min_ts = int(account.observed_at_ms or time.time() * 1000) - 6 * 3_600_000
        raw_mm_coins = mm_coins if mm_coins is not None else os.getenv("HL_MM_COINS", "")
        foreign_coin_set = (
            {c.strip() for c in raw_mm_coins.split(",") if c.strip()}
            | ex.load_logged_order_coins(mm_audit_log, min_ts_ms=mm_recent_min_ts)
            | {str(o.get("coin") or "") for o in account.open_orders if ex.safe_int(o.get("oid")) in mm_order_oids}
        )
        foreign_coin_set.discard("")
        if foreign_coin_set:
            valid_targets = {c: w for c, w in valid_targets.items() if c not in foreign_coin_set}
        coins_to_quote = sorted(set(valid_targets.keys()) | set(account.positions_sz.keys()))
        book_tops, book_depth_usd = ex.fetch_testnet_book_tops_and_depth(
            client, coins_to_quote, open_orders=account.open_orders
        )
        bbo = ex.two_sided_bbo(book_tops)
        try:
            # Oracle prices let the executor close positions whose Testnet book is one-sided/empty
            # and cap HWM ratcheting against thin-book mark spikes.
            asset_ctxs = risk.fetch_testnet_asset_ctxs(client)
            reference_px = {c: ctx.oracle_px for c, ctx in asset_ctxs.items()}
        except (httpx.HTTPError, ValueError):
            asset_ctxs = {}
            reference_px = {}
        skipped_unquoted: list[str] = []
        perp_eq = ex.effective_perp_equity_usd(account)
        mm_gross_w = (
            sum(
                abs(float(account.position_notional_usd.get(c, 0.0) or 0.0)) / perp_eq
                for c in foreign_coin_set
                if abs(float(account.positions_sz.get(c, 0.0) or 0.0)) > 1e-12
            )
            if perp_eq > 0
            else 0.0
        )
        base_max_gross = max(0.0, min(0.90, limits.max_gross_leverage) - mm_gross_w)
        # Neutralize/cap strategy intent across all valid coins first so orphan_target_weights is
        # dollar-centered and respects single-coin & altcoin caps instead of raw un-centered hl_weights.
        if targets is None and neutralize_net:
            intended_targets = ex.neutralize_target_weights(
                valid_targets,
                max_gross=base_max_gross,
                max_single_coin_weight=limits.max_single_coin_weight,
                max_alt_coin_weight=limits.max_alt_coin_weight,
            )
        else:
            intended_targets = {
                c: math.copysign(min(abs(w), limits.coin_weight_cap(c)), w)
                if limits.coin_weight_cap(c) > 0
                else w
                for c, w in valid_targets.items()
            }
        if targets is None:
            valid_targets, skipped_unquoted = ex.filter_unquoted_targets(
                valid_targets,
                bbo,
                max_missing_fraction=limits.max_unquoted_coin_fraction,
                book_tops=book_tops,
                blocked_coins=limits.blocked_coins,
            )
            if neutralize_net:
                orphan_net_w = 0.0
                orphan_gross_w = 0.0
                # Passive ALO unwinds on unquoted books do not fill immediately; reserve full residual exposure.
                residual_ntl = (
                    ex.orphan_residual_notional_usd(
                        account,
                        meta,
                        bbo,
                        book_tops,
                        reference_px,
                        limits=limits,
                        exclude_coins=foreign_coin_set,
                        target_weights=intended_targets,
                    )
                    if limits.unwind_unquoted_orphans
                    else {}
                )
                if perp_eq > 0:
                    for c, sz in account.positions_sz.items():
                        if abs(sz) <= 1e-12 or c in valid_targets:
                            continue
                        ntl = float(account.position_notional_usd.get(c, 0.0) or 0.0)
                        if c not in bbo:
                            kept = residual_ntl.get(c, ntl)
                            orphan_net_w += kept / perp_eq
                            orphan_gross_w += abs(kept) / perp_eq
                        elif c in foreign_coin_set:
                            # MM inventory stays on the book: reserve its gross, leave its net to the MM.
                            orphan_gross_w += abs(ntl) / perp_eq
                rem_gross = max(0.0, min(0.90, limits.max_gross_leverage) - orphan_gross_w)
                valid_targets = ex.neutralize_target_weights(
                    valid_targets,
                    max_gross=rem_gross,
                    max_single_coin_weight=limits.max_single_coin_weight,
                    max_alt_coin_weight=limits.max_alt_coin_weight,
                    fixed_net_weight=orphan_net_w,
                )
        funding_apr_by_coin = ex.fetch_testnet_funding_apr(client)

    adapter: ex.ExchangeAdapter
    if execute_testnet:
        if not (priv_key and account_addr):
            raise typer.BadParameter("HL_TESTNET_PRIVATE_KEY and HL_TESTNET_ACCOUNT_ADDRESS are required for --execute-testnet")
        adapter = ex.HyperliquidTestnetSDKAdapter(priv_key, account_addr)
    else:
        adapter = ex.DryRunAdapter()
    # Cap HWM ratcheting at oracle-adjusted equity so thin-book mark spikes cannot inflate HWM,
    # and never mutate persisted HWM or production audit log during dry-run executions.
    oracle_eq = risk.oracle_adjusted_equity_usd(account, asset_ctxs) if asset_ctxs else account.equity_usd
    cur_net_flow: float | None = None
    raw_prev_net_flow: float | None = None
    if account_addr:
        try:
            with httpx.Client(timeout=15.0) as ledger_client:
                ledger = pta.fetch_all_user_ledger_updates(ledger_client, account_addr)
            cur_net_flow = pta.net_external_usdc_flow_usd(ledger, account_addr)
            if cur_net_flow is None:
                cur_net_flow = 0.0  # ledger readable but no external flows yet
        except Exception:  # noqa: BLE001 - ledger outage: keep the stored HWM unchanged
            cur_net_flow = None
    with ex.hwm_file_lock(hwm_state):
        stored_hwm = ex.load_high_water_mark(hwm_state) if account_addr else 0.0
        if account_addr:
            raw_prev_net_flow = ex.load_hwm_net_flow(hwm_state)
            prev_last_eq = ex.load_hwm_last_equity(hwm_state)
            prev_net_flow = raw_prev_net_flow
            if prev_net_flow is None and cur_net_flow is not None and stored_hwm > 0:
                prev_net_flow = cur_net_flow  # first run with flow tracking: baseline, no adjustment
            stored_hwm = ex.flow_adjusted_high_water_mark(
                stored_hwm,
                prev_net_flow,
                cur_net_flow,
                current_equity_usd=oracle_eq,
                pre_flow_equity_usd=prev_last_eq,
            )
            reanchor_audit_path = audit_log if audit_log is not None else (hwm_state.parent / "hl_testnet_audit.jsonl")
            gross_ntl = ex.account_gross_notional_usd(account, reference_px=reference_px, bbo=bbo)
            stored_hwm, _ = ex.reanchor_hwm_after_flatten(
                hwm_state,
                reanchor_audit_path,
                stored_hwm=stored_hwm,
                oracle_equity_usd=oracle_eq,
                gross_notional_usd=gross_ntl,
                now_ms=account.observed_at_ms,
                net_external_flow_usd=cur_net_flow,
                persist=bool(execute_testnet and ex.hwm_persist_allowed(cur_net_flow, raw_prev_net_flow)),
            )
        # Capital-floor base: net external capital; on a ledger outage fall back to the last stored baseline.
        capital_base = cur_net_flow if cur_net_flow is not None else raw_prev_net_flow
        ratchet_eq = oracle_eq if (math.isfinite(oracle_eq) and oracle_eq > 0.0) else 0.0
        hwm = max(stored_hwm, ratchet_eq)
        if execute_testnet and account_addr and math.isfinite(account.equity_usd) and account.equity_usd > 0.0 and hwm > 0.0:
            if ex.hwm_persist_allowed(cur_net_flow, ex.load_hwm_net_flow(hwm_state)):
                ex.save_high_water_mark(
                    hwm_state, hwm, net_external_flow_usd=cur_net_flow, last_equity_usd=oracle_eq
                )
    eff_audit_log = audit_log if audit_log is not None else ((hwm_state.parent / "hl_testnet_audit.jsonl") if execute_testnet else None)
    h6_blocked = _load_h6_stressed_coins(onchain_events_json)
    result = ex.execute_rebalance_cycle(
        account,
        valid_targets,
        meta,
        bbo,
        adapter,
        limits=limits,
        high_water_mark_usd=hwm,
        audit_log_path=eff_audit_log,
        funding_apr_by_coin=funding_apr_by_coin,
        skipped_unquoted_coins=skipped_unquoted,
        book_tops=book_tops,
        reference_px=reference_px,
        foreign_order_oids=mm_order_oids,
        foreign_coins=foreign_coin_set,
        orphan_target_weights=intended_targets,
        oracle_equity_usd=oracle_eq,
        capital_base_usd=capital_base,
        book_depth_usd=book_depth_usd,
        blocked_entry_coins=h6_blocked,
        asset_ctxs=asset_ctxs,
    )
    leg_reconciliation: dict[str, object] | None = None
    has_paired_targets = any(w > 1e-9 for w in valid_targets.values()) and any(
        w < -1e-9 for w in valid_targets.values()
    )
    if execute_testnet and account_addr and result.get("placed_count", 0) > 0 and has_paired_targets:
        with httpx.Client(timeout=15.0) as leg_client:
            leg_reconciliation = ex.reconcile_unhedged_leg_imbalance(
                adapter,
                meta,
                valid_targets,
                fetch_account_fn=lambda: ex.fetch_testnet_account(leg_client, account_addr),
                fetch_bbo_fn=lambda cs: ex.two_sided_bbo(ex.fetch_testnet_book_tops(leg_client, cs)),
                fetch_reference_px_fn=lambda: {
                    c: ctx.oracle_px for c, ctx in risk.fetch_testnet_asset_ctxs(leg_client).items()
                },
                limits=limits,
                leg_chase_timeout_s=leg_chase_timeout_s,
                max_unhedged_leg_usd=max_unhedged_leg_usd,
                foreign_coins=foreign_coin_set,
            )
    tg_resp = None
    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich_html = ex.format_testnet_telegram_rich_html(account, result, bbo, hwm_usd=hwm)
                tg_resp = pt.send_telegram_rich_message(rich_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)
    typer.echo(
        json.dumps(
            {
                "mode": "testnet_live" if execute_testnet else "testnet_dry_run",
                "testnet_url": ex.TESTNET_API_URL,
                "equity_usd": account.equity_usd,
                "valid_target_coins": len(valid_targets),
                "filtered_isolated_coins": filtered_isolated,
                "quoted_coins": len(bbo),
                **{k: v for k, v in result.items() if k not in {"orders", "mode"}},
                "leg_reconciliation": leg_reconciliation,
                "telegram": tg_resp,
                "sample_orders": result["orders"][:5],
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    app()
