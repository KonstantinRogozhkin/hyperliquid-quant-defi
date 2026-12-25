"""Command builders: the argv each scheduled job runs in its subprocess.

``build_carry_sleeve_cmd`` is shared with ``scripts/analytics/run_hl_carry_risk_monitor.py``.
``job_command_builders`` returns the per-job builders that ``specs.build_job_specs`` wires into
the job table; they resolve value parameters through ``_param`` (env var, else the
``config/strategies/scheduler_defaults.yaml`` default) and are frozen by
``tests/test_scheduler_job_specs_golden.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from hl_quant.common.env import (
    crowdcent_slot,
    env_bool_strict,
    micro_alpha_adaptive_l2_clip,
    mm_testnet_session_sec,
    spot_perp_allow_baseline_carry,
    uw_max_tickers,
    xs_meta_include_promoted_pool,
    xsec_use_rl_ensemble,
)
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config
from hl_quant.domain.strategy_registry import carry_sleeve_ids
from hl_quant.scheduling.common import _env_flag


CARRY_SLEEVE_NAMES: tuple[str, ...] = carry_sleeve_ids()


def build_carry_sleeve_cmd(
    sleeve_name: str,
    root: Path,
    paper_dir: Path,
    *,
    telegram: bool = False,
    exit_only: bool = False,
    python_exe: str | None = None,
) -> list[str]:
    """Build the canonical CLI argv for one of the 4 paper carry sleeves.

    Shared single source of truth between :func:`build_job_specs` and
    ``scripts/analytics/run_hl_carry_risk_monitor.py`` so ``--exit-only`` risk
    passes always receive the exact same venue/policy/risk flags as full ticks.
    """
    py = python_exe or sys.executable
    if sleeve_name == "spot_perp_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_spot_perp_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_spot_perp_paper"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_SPOT_PERP_MIN_STREAK_SPACING_HOURS", "0.85"),
            "--min-payback-hold-mult",
            os.environ.get("HL_SPOT_PERP_MIN_PAYBACK_HOLD_MULT", "2.5"),
            "--hurdle-amortization-days",
            os.environ.get("HL_SPOT_PERP_HURDLE_AMORT_DAYS", "30.0"),
            "--locked-roe-buffer-apr-pct",
            os.environ.get("HL_SPOT_PERP_LOCKED_ROE_BUFFER_APR", "0.75"),
            "--max-payback-hours",
            os.environ.get("HL_SPOT_PERP_MAX_PAYBACK_HOURS", "360.0"),
            "--default-ueth-collateral-apr-pct",
            os.environ.get("HL_SPOT_PERP_UETH_COLLAT_APR", "0.0"),
            "--default-ubtc-collateral-apr-pct",
            os.environ.get("HL_SPOT_PERP_UBTC_COLLAT_APR", "0.0"),
            "--min-hold-hours-before-passive-uw-exit",
            os.environ.get("HL_SPOT_PERP_MIN_HOLD_PASSIVE_UW_H", "72.0"),
            "--enforce-alo-maker-fee-floor",
        ]
        sp_hlp_share = os.environ.get("HL_SPOT_PERP_HLP_RESERVE_SHARE", "").strip()
        if sp_hlp_share:
            cmd.extend(["--hlp-reserve-share", sp_hlp_share])
        sp_max_hlp = os.environ.get("HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE", "").strip()
        if sp_max_hlp:
            cmd.extend(["--max-hlp-reserve-share", sp_max_hlp])
        sp_idle_hlp = os.environ.get("HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE", "").strip()
        if sp_idle_hlp:
            cmd.extend(["--idle-sweep-max-hlp-share", sp_idle_hlp])
        if _env_flag("HL_SPOT_PERP_PORTFOLIO_MARGIN", True):
            cmd.append("--enable-portfolio-margin")
        if spot_perp_allow_baseline_carry(default=True):
            cmd.append("--allow-baseline-floor-carry")
        else:
            cmd.append("--no-allow-baseline-floor-carry")
        if telegram:
            cmd.append("--telegram")
    elif sleeve_name == "cross_dex_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_cross_dex_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_cross_dex_paper"),
            "--entry-apr-pct",
            os.environ.get("HL_CROSS_DEX_ENTRY_APR_PCT", "22.0"),
            "--min-other-oi-usd",
            os.environ.get("HL_CROSS_DEX_MIN_OTHER_OI_USD", "200000"),
            "--max-leg-oi-share",
            os.environ.get("HL_CROSS_DEX_MAX_LEG_OI_SHARE", "0.025"),
            "--margin-buffer-share",
            os.environ.get("HL_CROSS_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_CROSS_DEX_MIN_STREAK_SPACING_HOURS", "0.85"),
            "--min-payback-hold-mult",
            os.environ.get("HL_CROSS_DEX_MIN_PAYBACK_HOLD_MULT", "1.5"),
            "--max-book-mark-divergence-bps",
            os.environ.get("HL_CROSS_DEX_MAX_BOOK_MARK_DIV_BPS", "10.0"),
            "--adaptive-book-mark-div",
            "--use-passive-alo",
        ]
        cd_max_slots = os.environ.get("HL_CROSS_DEX_MAX_SLOTS", "").strip()
        if cd_max_slots:
            cmd.extend(["--max-slots", cd_max_slots])
        cd_slot_usd = os.environ.get("HL_CROSS_DEX_SLOT_NOTIONAL_USD", "").strip()
        if cd_slot_usd:
            cmd.extend(["--slot-notional-usd", cd_slot_usd])
        cd_per_leg_lev = os.environ.get("HL_CROSS_DEX_PER_LEG_LEVERAGE", "").strip()
        if cd_per_leg_lev:
            cmd.extend(["--per-leg-leverage", cd_per_leg_lev])
        if _env_flag("HL_CROSS_DEX_REQUIRE_7D_STABILITY", False):
            cmd.append("--require-7d-hl-funding-stability")
        else:
            cmd.append("--no-require-7d-hl-funding-stability")
        if _env_flag("HL_CROSS_DEX_ENABLE_PARADEX", False):
            cmd.append("--enable-paradex")
        else:
            cmd.append("--no-enable-paradex")
        if _env_flag("HL_CROSS_DEX_ENABLE_DYDX", False):
            cmd.append("--enable-dydx")
        else:
            cmd.append("--no-enable-dydx")
        if _env_flag("HL_CROSS_DEX_ENABLE_ASTER", True):
            cmd.append("--enable-aster")
        else:
            cmd.append("--no-enable-aster")
        if _env_flag("HL_CROSS_DEX_ENABLE_VARIATIONAL", True):
            cmd.append("--enable-variational")
        else:
            cmd.append("--no-enable-variational")
        if _env_flag("HL_CROSS_DEX_ENABLE_GRVT", True):
            cmd.append("--enable-grvt")
        else:
            cmd.append("--no-enable-grvt")
        if telegram:
            cmd.append("--telegram")
    elif sleeve_name == "hip3_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_hip3_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_hip3_paper"),
            "--frontier-summary",
            str(paper_dir / "hl_frontier_history/latest_summary.json"),
            "--max-slots",
            os.environ.get("HL_HIP3_MAX_SLOTS", "6"),
            "--slot-notional-usd",
            os.environ.get("HL_HIP3_SLOT_NOTIONAL_USD", "7500"),
            "--allowed-dexes",
            os.environ.get("HL_HIP3_ALLOWED_DEXES", "xyz,io,para,flx,km,vntl,hyna,mkts"),
            "--oracle-div-allowlist",
            os.environ.get("HL_HIP3_ORACLE_DIV_ALLOWLIST", ""),
            "--default-expected-half-life-hours",
            os.environ.get("HL_HIP3_DEFAULT_HALF_LIFE_HOURS", "36.0"),
            "--min-clean-streak",
            os.environ.get("HL_HIP3_MIN_CLEAN_STREAK", "2"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_HIP3_MIN_STREAK_SPACING_HOURS", "0.85"),
            "--min-exec-basis-bps",
            os.environ.get("HL_HIP3_MIN_EXEC_BASIS_BPS", "-5.0"),
            "--min-leg-oi-usd",
            os.environ.get("HL_HIP3_MIN_LEG_OI_USD", "150000"),
            "--max-leg-oi-share",
            os.environ.get("HL_HIP3_MAX_LEG_OI_SHARE", "0.025"),
            "--child-clip-usd",
            os.environ.get("HL_HIP3_CHILD_CLIP_USD", "2000"),
            "--alo-adverse-selection-half-spread-mult",
            os.environ.get("HL_HIP3_ALO_ADVERSE_HALF_SPREAD_MULT", "0.5"),
            "--margin-buffer-share",
            os.environ.get("HL_HIP3_MARGIN_BUFFER_SHARE", "0.0075"),
            "--payback-funding-only",
        ]
        if env_bool_strict("HL_HIP3_UNDERWATER_ROE_EXIT", True):  # risk exit: legacy strict parsing
            cmd.append("--underwater-roe-exit")
        else:
            cmd.append("--no-underwater-roe-exit")
        if _env_flag("HL_HIP3_CONCAVE_CHILD_SLICING", True):
            cmd.append("--concave-child-slicing")
        else:
            cmd.append("--cap-to-child-clip")
        if _env_flag("HL_HIP3_ALLOW_US_OVERNIGHT", True):
            cmd.append("--allow-liquid-us-overnight-entries")
        else:
            cmd.append("--no-allow-liquid-us-overnight-entries")
        if _env_flag("HL_HIP3_ENABLE_LIGHTER_RWA", True):
            cmd.append("--lighter-rwa")
        else:
            cmd.append("--no-lighter-rwa")
        if _env_flag("HL_HIP3_ENABLE_VARIATIONAL_RWA", True):
            cmd.append("--variational-rwa")
        else:
            cmd.append("--no-variational-rwa")
        if _env_flag("HL_HIP3_ALLOW_WEEKEND_EXTREME_CARRY", True):
            cmd.append("--allow-weekend-extreme-carry-entries")
        if telegram:
            cmd.append("--telegram")
    elif sleeve_name == "cex_dex_paper":
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_cex_dex_paper_tick.py"),
            "--state-dir",
            str(paper_dir / "hl_cex_dex_paper"),
            "--child-clip-usd",
            os.environ.get("HL_CEX_DEX_CHILD_CLIP_USD", "2500"),
            "--margin-buffer-share",
            os.environ.get("HL_CEX_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
            "--allow-calendar-normalized-squeeze",
            "--entry-mode",
            os.environ.get("HL_CEX_DEX_ENTRY_MODE", "maker_alo"),
            "--enabled-cex-venues",
            os.environ.get(
                "HL_CEX_DEX_VENUES",
                "okx,bybit,binance,gate,bitget,mexc,kraken_futures,deribit_usdc,phemex",
            ),
            "--cex-entry-blackout-min",
            os.environ.get("HL_CEX_DEX_ENTRY_BLACKOUT_MIN", "15.0"),
            "--cex-soft-exit-blackout-min",
            os.environ.get("HL_CEX_DEX_EXIT_BLACKOUT_MIN", "25.0"),
            "--kraken-min-persistence-ticks",
            os.environ.get("HL_CEX_DEX_KRAKEN_MIN_PERSISTENCE_TICKS", "2"),
            "--kraken-min-oi-usd",
            os.environ.get("HL_CEX_DEX_KRAKEN_MIN_OI_USD", "1000000"),
            "--min-streak-spacing-hours",
            os.environ.get("HL_CEX_DEX_MIN_STREAK_SPACING_HOURS", "1.35"),
            "--underwater-roe-exit-gap-apr-pct",
            os.environ.get("HL_CEX_DEX_UW_ROE_GAP_APR_PCT", "2.5"),
            "--require-ewma-6h-spot-ratio",
            os.environ.get("HL_CEX_DEX_REQUIRE_EWMA_6H_SPOT_RATIO", "0.55"),
        ]
        # Only raises the common entry hurdle (22%) for Kraken Futures: a lower value changes nothing.
        cx_kraken_apr = os.environ.get("HL_CEX_DEX_KRAKEN_ENTRY_APR_PCT", "").strip()
        if cx_kraken_apr:
            cmd.extend(["--kraken-entry-apr-pct", cx_kraken_apr])
        cx_max_slots = os.environ.get("HL_CEX_DEX_MAX_SLOTS", "12").strip()
        if cx_max_slots:
            cmd.extend(["--max-slots", cx_max_slots])
        cx_slot_usd = os.environ.get("HL_CEX_DEX_SLOT_NOTIONAL_USD", "12000").strip()
        if cx_slot_usd:
            cmd.extend(["--slot-notional-usd", cx_slot_usd])
        cx_per_leg_lev = os.environ.get("HL_CEX_DEX_PER_LEG_LEVERAGE", "3.0").strip()
        if cx_per_leg_lev:
            cmd.extend(["--per-leg-leverage", cx_per_leg_lev])
        if _env_flag("HL_CEX_DEX_STREAK_DECAY_HYSTERESIS", True):
            cmd.append("--streak-decay-hysteresis")
        else:
            cmd.append("--no-streak-decay-hysteresis")
        if _env_flag("HL_CEX_DEX_DISCRETE_SETTLEMENT", True):
            cmd.append("--use-discrete-settlement-accrual")
        else:
            cmd.append("--no-use-discrete-settlement-accrual")
        if _env_flag("HL_CEX_DEX_REALISTIC_ALO", True):
            cmd.append("--realistic-alo-execution")
        else:
            cmd.append("--no-realistic-alo-execution")
    else:
        raise ValueError(f"Unknown carry sleeve {sleeve_name!r}; expected one of {CARRY_SLEEVE_NAMES}")

    if exit_only:
        cmd.append("--exit-only")
    return cmd


def _env_toggle(
    name: str, default: bool, on_flag: str, off_flag: str | None = None, *, strict: bool = False
) -> list[str]:
    """``[on_flag]`` when the boolean env toggle is on, else ``[off_flag]`` (or nothing).

    ``strict=True`` (execution-plane and stop/exit/pause risk toggles) keeps the fail-closed
    ``env_bool_strict`` parsing, where a garbage value is always off.
    """
    if env_bool_strict(name, default) if strict else _env_flag(name, default):
        return [on_flag]
    return [off_flag] if off_flag else []


def _env_optional(flag: str, name: str) -> list[str]:
    """``[flag, value]`` only when the env var is set to a non-blank value (no default)."""
    raw = os.environ.get(name, "").strip()
    return [flag, raw] if raw else []


def job_command_builders(py: str, param_defaults: Mapping[str, str]) -> SimpleNamespace:
    """Per-job argv builders ``(root, data_dir, telegram) -> argv`` plus the ``_param*`` resolvers.

    ``py`` is the interpreter every job runs with; ``param_defaults`` maps each value parameter
    to its YAML default (``load_scheduler_param_defaults``).
    """

    def _param(name: str) -> str:
        try:
            default = param_defaults[name]
        except KeyError:
            raise KeyError(f"scheduler_param_default_missing:{name}") from None
        return os.environ.get(name, default)

    def _param_nonblank(name: str) -> str:
        """Like :func:`_param`, but a blank env value also falls back to the YAML default."""
        return _param(name).strip() or param_defaults[name]

    def _param_flags(*pairs: tuple[str, str]) -> list[str]:
        """Flatten ``(cli_flag, env_name)`` pairs into ``[flag, value, ...]`` in order."""
        out: list[str] = []
        for flag, env_name in pairs:
            out.extend((flag, _param(env_name)))
        return out

    def _onchain_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_onchain_event_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_onchain_events"),
        ]
        if tg:
            cmd.append("--telegram-on-alert")
        return cmd

    def _snapshot_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/collect_hyperliquid_market_data.py"),
            "snapshot",
            "--coins",
            _param("HL_SNAPSHOT_COINS"),
            "--no-trades",
            "--output-root",
            str(data_dir / "raw/hyperliquid"),
        ]

    def _metamodel_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_metamodel_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_metamodel"),
            "--attribution-json",
            str(data_dir / "paper/hl_testnet_attribution/attribution.json"),
            "--max-coins",
            _param("HL_PAPER_MAX_COINS"),
        ]
        if tg:
            cmd.append("--telegram")
        return cmd

    # Execution plane: HL_TESTNET_* defaults are deliberately kept in code (never YAML).
    default_testnet_src = "xs_funding_shock+xs_funding_vr+micro_alpha"
    default_top15_allow = "BTC,ETH,SOL,HYPE,XRP,DOGE,SUI,LINK,AVAX,BNB,AAVE,TAO,ADA,ARB,UNI"

    def _testnet_signal_source() -> str:
        return (
            os.environ.get("HL_TESTNET_SIGNAL_SOURCE", default_testnet_src).strip().lower()
            or default_testnet_src
        )

    def _testnet_allow_coins(signal_source: str) -> str:
        allow_coins = os.environ.get("HL_TESTNET_ALLOW_COINS", "").strip()
        if not allow_coins and ("xs_funding" in signal_source or "micro_alpha" in signal_source or signal_source == "xs_core"):
            allow_coins = default_top15_allow
        return allow_coins

    def _testnet_executor_base(root: Path, data_dir: Path, signal_source: str) -> list[str]:
        """Shared argv prefix of the testnet executor and its orphan watchdog."""
        return [
            py,
            str(root / "scripts/analytics/run_hl_testnet_executor.py"),
            "--state-json",
            str(data_dir / "paper/hl_metamodel/state.json"),
            "--signal-source",
            signal_source,
            "--stat-arb-state-json",
            str(data_dir / "paper/hl_stat_arb_paper/state.json"),
            "--spot-perp-state-json",
            str(data_dir / "paper/hl_spot_perp_paper/state.json"),
            "--xs-funding-shock-state-json",
            str(data_dir / "paper/hl_xs_funding_shock_paper/state.json"),
            "--xs-funding-vr-state-json",
            str(data_dir / "paper/hl_xs_funding_vr_paper/state.json"),
            "--micro-alpha-state-json",
            str(data_dir / "paper/hl_micro_alpha_paper/state.json"),
            "--xs-meta-combiner-state-json",
            str(data_dir / "paper/hl_xs_meta_combiner/state.json"),
            "--audit-log",
            str(data_dir / "paper/hl_testnet_audit.jsonl"),
            "--hwm-state",
            str(data_dir / "paper/hl_testnet_hwm.json"),
            # Orders of an MM sharing the executor's address. Deliberately NOT ``hl_mm_testnet_live/``:
            # the live MM runs on its own account, and its coins must not leave the executor's targets.
            "--mm-audit-log",
            str(data_dir / "paper/hl_mm_testnet/mm_audit.jsonl"),
            "--onchain-events-json",
            str(data_dir / "paper/hl_onchain_events/latest_snapshot.json"),
            "--execute-testnet",
        ]

    def _testnet_risk_limit_args() -> list[str]:
        return [
            "--max-child-usd",
            os.environ.get("HL_TESTNET_MAX_CHILD_USD", "250"),
            "--max-entry-spread-bps",
            os.environ.get("HL_TESTNET_MAX_ENTRY_SPREAD_BPS", "15.0"),
            # Testnet books hold ~$500-3k in the top 5 levels even on BTC/ETH, so the executor's $5k
            # default (auto-scaled to max($1k, 2x equity) on small accounts) starved every coin for days.
            # The per-order check (top-5 depth >= 5x order notional) still applies on top of this floor.
            "--min-entry-top5-depth-usd",
            os.environ.get("HL_TESTNET_MIN_TOP5_DEPTH_USD", "500"),
            "--max-major-oracle-dev-pct",
            os.environ.get("HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT", "0.35"),
        ]

    def _testnet_exec_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        signal_source = _testnet_signal_source()
        allow_coins = _testnet_allow_coins(signal_source)
        cmd = [
            *_testnet_executor_base(root, data_dir, signal_source),
            *_testnet_risk_limit_args(),
            "--leg-chase-timeout-s",
            "20.0",
            "--two-leg-second-leg-timeout-s",
            os.environ.get("HL_TESTNET_SECOND_LEG_TIMEOUT_S", "15.0"),
            "--max-ioc-slippage-bps",
            os.environ.get("HL_TESTNET_MAX_IOC_SLIPPAGE_BPS", "15.0"),
            "--neutralize-net",
        ]
        if allow_coins:
            cmd.extend(["--allow-coins", allow_coins])
        cmd += _env_toggle(
            "HL_TESTNET_TWO_LEG_SEQUENTIAL", True, "--two-leg-sequential", "--no-two-leg-sequential", strict=True
        )
        cmd += _env_optional("--max-capital-loss-pct", "HL_TESTNET_MAX_CAPITAL_LOSS_PCT")
        if tg:
            cmd.append("--telegram")
        return cmd

    def _testnet_watchdog_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        signal_source = _testnet_signal_source()
        allow_coins = _testnet_allow_coins(signal_source)
        cmd = [
            *_testnet_executor_base(root, data_dir, signal_source),
            "--watchdog-only",
            *_testnet_risk_limit_args(),
            "--neutralize-net",
        ]
        if allow_coins:
            cmd.extend(["--allow-coins", allow_coins])
        cmd += _env_optional("--max-capital-loss-pct", "HL_TESTNET_MAX_CAPITAL_LOSS_PCT")
        return cmd

    def _mm_testnet_live_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        # Execution-plane parameters stay in code + env (never in scheduler_defaults.yaml).
        return [
            py,
            str(root / "scripts/analytics/run_hl_mm_testnet.py"),
            "--coins",
            os.environ.get("HL_MM_TESTNET_COINS", "").strip() or "BTC,ETH",
            "--execute-testnet",
            "--ws",
            "--flatten-on-exit",
            "--duration-sec",
            str(mm_testnet_session_sec()),
            "--no-hip3-growth-mode",
            "--min-book-spread-bps",
            os.environ.get("HL_MM_TESTNET_MIN_BOOK_SPREAD_BPS", "").strip() or "0",
            "--output-dir",
            str(data_dir / "paper/hl_mm_testnet_live"),
        ]

    def _cross_dex_paper_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("cross_dex_paper", root, data_dir / "paper", telegram=tg, python_exe=py)

    def _cex_dex_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("cex_dex_paper", root, data_dir / "paper", telegram=False, python_exe=py)

    def _frontier_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_frontier_persistence_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _hip3_paper_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("hip3_paper", root, data_dir / "paper", telegram=tg, python_exe=py)

    def _spot_perp_paper_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return build_carry_sleeve_cmd("spot_perp_paper", root, data_dir / "paper", telegram=tg, python_exe=py)

    def _carry_risk_monitor_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_carry_risk_monitor.py"),
            "--data-root",
            str(data_dir / "paper"),
            "--skip-counterfactuals",
        ]

    def _autopilot_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        cfg_root = root / "config"
        eff_cfg_root = cfg_root if (cfg_root / "strategies" / "autopilot.yaml").is_file() else None
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_autopilot_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
            *build_autopilot_cli_args_from_config(environ=os.environ, config_root=eff_cfg_root),
        ]
        if tg:
            cmd.append("--telegram")
        return cmd

    def _cross_dex_scan_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_cross_dex_arb_scan.py"),
            "--output-dir",
            str(data_dir / "paper/hl_cross_dex_v2"),
        ]

    def _fund_portfolios_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        from hl_quant.autopilot.portfolios.worker import fund_portfolios_command

        return fund_portfolios_command(py, root, data_dir)

    def _allocation_archive_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_allocation_archive.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _hyperevm_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_hyperevm_defi_scan.py"),
            "--output-dir",
            str(data_dir / "paper/hl_hyperevm_defi"),
        ]

    def _liq_funding_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_liquidation_and_funding_alpha.py"),
            *_param_flags(
                ("--top-whales", "HL_LIQ_TOP_WHALES"),
                ("--top-funding-coins", "HL_LIQ_TOP_FUNDING_COINS"),
            ),
            "--lookback-hours",
            "6",
            "--output-dir",
            str(data_dir / "paper/hl_liq_funding_alpha"),
        ]

    def _mm_calibration_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_mm_calibration.py"),
            "--coins",
            _param_nonblank("HL_MM_CALIBRATION_COINS"),
            *_param_flags(
                ("--duration-sec", "HL_MM_CALIBRATION_SEC"),
                ("--horizon-sec", "HL_MM_CALIBRATION_HORIZON_SEC"),
                ("--adverse-horizon-sec", "HL_MM_CALIBRATION_ADVERSE_HORIZON_SEC"),
            ),
            "--ws-network",
            "mainnet",
            *_param_flags(("--min-book-spread-bps", "HL_MM_MIN_BOOK_SPREAD_BPS")),
            "--capture-dir",
            str(data_dir / "paper/hl_mm_calibration"),
            *_env_toggle("HL_MM_HIP3_GROWTH_MODE", True, "--hip3-growth-mode", "--no-hip3-growth-mode"),
            *_env_toggle(
                "HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE", True, "--sync-paper-universe", "--no-sync-paper-universe"
            ),
        ]

    def _settlement_study_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        out_dir = data_dir / "paper/hl_funding_settlement_study"
        return [
            py,
            str(root / "scripts/analytics/run_hl_funding_settlement_study.py"),
            *_param_flags(
                ("--interval", "HL_SETTLEMENT_INTERVAL"),
                ("--max-coins", "HL_SETTLEMENT_MAX_COINS"),
            ),
            "--output-dir",
            str(out_dir),
            "--report-path",
            str(out_dir / "report.md"),
        ]

    def _attribution_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        signal_source = _testnet_signal_source()
        if signal_source == "xs_funding_vr":
            paper_subdir = "paper/hl_xs_funding_vr_paper"
        elif signal_source == "micro_alpha":
            paper_subdir = "paper/hl_micro_alpha_paper"
        elif "xs_funding_shock" in signal_source or signal_source == "xs_core":
            paper_subdir = "paper/hl_xs_funding_shock_paper" if "stat_arb" not in signal_source else "paper/hl_stat_arb_paper"
        elif signal_source in {"stat_arb", "stat_arb+xs_funding_shock", "xs_funding_shock+stat_arb"}:
            paper_subdir = "paper/hl_stat_arb_paper"
        else:
            paper_subdir = "paper/hl_metamodel"
        cmd = [
            py,
            str(root / "scripts/analytics/run_hl_testnet_attribution.py"),
            "--audit-log",
            str(data_dir / "paper/hl_testnet_audit.jsonl"),
            "--mm-audit-log",
            str(data_dir / "paper/hl_mm_testnet/mm_audit.jsonl"),
            "--paper-dir",
            str(data_dir / paper_subdir),
            "--output-dir",
            str(data_dir / "paper/hl_testnet_attribution"),
        ]
        if tg:
            cmd.append("--telegram")
        return cmd

    def _stat_arb_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_stat_arb_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_stat_arb_paper"),
            *_param_flags(
                ("--entry-z", "HL_STAT_ARB_ENTRY_Z"),
                ("--stop-z", "HL_STAT_ARB_STOP_Z"),
                ("--min-stop-z-distance", "HL_STAT_ARB_MIN_STOP_Z_DISTANCE"),
                ("--max-slots", "HL_STAT_ARB_MAX_SLOTS"),
                ("--max-pairs-per-cluster", "HL_STAT_ARB_MAX_PAIRS_PER_CLUSTER"),
                ("--max-pairs-per-coin", "HL_STAT_ARB_MAX_PAIRS_PER_COIN"),
                ("--per-leg-leverage", "HL_STAT_ARB_PER_LEG_LEVERAGE"),
                ("--slot-equity-frac", "HL_STAT_ARB_SLOT_EQUITY_FRAC"),
                ("--max-vol-scale", "HL_STAT_ARB_MAX_VOL_SCALE"),
                ("--time-stop-half-life-mult", "HL_STAT_ARB_TIME_STOP_HL_MULT"),
                ("--blacklisted-pairs", "HL_STAT_ARB_BLACKLISTED_PAIRS"),
                ("--extra-pairs", "HL_STAT_ARB_EXTRA_PAIRS"),
            ),
            "--enable-vol-normalized-drift-filter",
            *_param_flags(
                ("--max-drift-divergence-z", "HL_STAT_ARB_MAX_DRIFT_Z"),
                ("--mfe-trailing-stop-vol-mult", "HL_STAT_ARB_MFE_TRAIL_VOL_MULT"),
                ("--pos-funding-apr-thresh", "HL_STAT_ARB_POS_FUNDING_APR_THRESH"),
                ("--pos-funding-exit-z", "HL_STAT_ARB_POS_FUNDING_EXIT_Z"),
                ("--min-pair-oi-usd", "HL_STAT_ARB_MIN_PAIR_OI_USD"),
                ("--max-pair-impact-spread-bps", "HL_STAT_ARB_MAX_PAIR_IMPACT_SPREAD_BPS"),
            ),
            "--enable-realistic-alo-slippage",
            *_param_flags(
                ("--max-entry-z-accel", "HL_STAT_ARB_MAX_ENTRY_Z_ACCEL"),
                ("--max-adverse-funding-apr-pct", "HL_STAT_ARB_MAX_ADVERSE_FUNDING_APR_PCT"),
                ("--stationarity-lookback-bars", "HL_STAT_ARB_STATIONARITY_LOOKBACK_BARS"),
                ("--target-risk-usd", "HL_STAT_ARB_TARGET_RISK_USD"),
                ("--treasury-margin-buffer-share", "HL_STAT_ARB_TREASURY_MARGIN_BUFFER_SHARE"),
                ("--min-cash-buffer-share", "HL_STAT_ARB_MIN_CASH_BUFFER_SHARE"),
            ),
            *_env_optional("--stationarity-min-reversion-prob", "HL_STAT_ARB_STATIONARITY_MIN_REV_PROB"),
            *_env_optional("--max-loss-bps", "HL_STAT_ARB_MAX_LOSS_BPS"),
            *_env_optional("--max-loss-spread-vol-mult", "HL_STAT_ARB_MAX_LOSS_VOL_MULT"),
            *_env_optional("--max-loss-vol-cap-bps", "HL_STAT_ARB_MAX_LOSS_VOL_CAP_BPS"),
            *_env_toggle(
                "HL_STAT_ARB_VOL_ADAPTIVE_ENTRY_Z",
                True,
                "--enable-vol-adaptive-entry-z",
                "--no-enable-vol-adaptive-entry-z",
            ),
            *_env_toggle(
                "HL_STAT_ARB_ENABLE_ADAPTIVE_HL_EXIT", True, "--enable-adaptive-hl-exit", "--no-enable-adaptive-hl-exit"
            ),
            *_env_toggle(
                "HL_STAT_ARB_USE_V3_UNIVERSE", True, "--use-v3-ultra-liq-universe", "--no-use-v3-ultra-liq-universe"
            ),
            *_env_toggle(
                "HL_STAT_ARB_ENABLE_MFE_PARTIAL_TP", False, "--enable-mfe-partial-tp", "--no-enable-mfe-partial-tp"
            ),
            *_env_toggle(
                "HL_STAT_ARB_ENABLE_PROB_MODEL",
                True,
                "--enable-reversion-prob-model",
                "--no-enable-reversion-prob-model",
            ),
            *_env_toggle(
                "HL_STAT_ARB_ENABLE_HIP3_GROWTH", False, "--enable-hip3-growth-pairs", "--no-enable-hip3-growth-pairs"
            ),
            *_env_toggle(
                "HL_STAT_ARB_REQUIRE_NON_NEG_FUNDING", False, "--require-non-negative-funding", "--allow-negative-funding"
            ),
        ]

    def _stat_arb_exit_monitor_cmd(root: Path, data_dir: Path, tg: bool) -> list[str]:
        return _stat_arb_paper_cmd(root, data_dir, tg) + ["--exit-only"]

    def _hlp_delta_hedge_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_hlp_delta_hedge_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _reconciliation_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_reconciliation_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _mm_paper_queue_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_mm_paper_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
            *_param_flags(
                ("--min-book-spread-bps", "HL_MM_MIN_BOOK_SPREAD_BPS"),
                ("--asset-vol-warn-sigma-1s-bps", "HL_MM_ASSET_VOL_WARN_SIGMA_1S_BPS"),
                ("--asset-vol-halt-sigma-1s-bps", "HL_MM_ASSET_VOL_HALT_SIGMA_1S_BPS"),
                ("--asia-toxicity-mult", "HL_MM_ASIA_TOXICITY_MULT"),
                ("--us-open-toxicity-mult", "HL_MM_US_OPEN_TOXICITY_MULT"),
                ("--gamma", "HL_MM_GAMMA"),
                ("--fast-scratch-age-sec", "HL_MM_FAST_SCRATCH_AGE_SEC"),
                ("--max-quote-age-sec", "HL_MM_MAX_QUOTE_AGE_SEC"),
            ),
            *_env_optional("--coins", "HL_MM_COINS"),
            *_env_toggle("HL_MM_HIP3_GROWTH_MODE", True, "--hip3-growth-mode", "--no-hip3-growth-mode"),
            *_env_toggle("HL_MM_V31_HIP3_GROWTH", True, "--mm-v31-hip3-growth", "--no-mm-v31-hip3-growth"),
            *_env_toggle(
                "HL_MM_PAUSE_US_OPEN_EQUITIES",
                True,
                "--pause-on-us-open-equities",
                "--no-pause-on-us-open-equities",
                strict=True,
            ),
            *_env_toggle("HL_MM_PAUSE_WEEKEND_EQUITIES", False, "--pause-on-weekend-equities"),
            *_env_toggle(
                "HL_MM_REQUIRE_BOOK_HALF_GE_CAL",
                False,
                "--require-book-half-spread-ge-calibrated",
                "--no-require-book-half-spread-ge-calibrated",
            ),
        ]

    def _boros_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_boros_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_boros_paper"),
            "--snapshot-path",
            str(data_dir / "paper/hl_boros/snapshot.json"),
            *_param_flags(
                ("--max-slots", "HL_BOROS_MAX_SLOTS"),
                ("--max-hl-slots", "HL_BOROS_MAX_HL_SLOTS"),
                ("--max-cex-slots", "HL_BOROS_MAX_CEX_SLOTS"),
                ("--slot-notional-usd", "HL_BOROS_SLOT_NOTIONAL_USD"),
                ("--hype-max-slot-notional-usd", "HL_BOROS_HYPE_MAX_SLOT_USD"),
                ("--min-days-to-maturity", "HL_BOROS_MIN_DAYS_TO_MATURITY"),
                ("--max-days-to-maturity", "HL_BOROS_MAX_DAYS_TO_MATURITY"),
                ("--min-payback-hold-mult", "HL_BOROS_MIN_PAYBACK_HOLD_MULT"),
                ("--min-entry-edge-apr-pct", "HL_BOROS_MIN_ENTRY_EDGE_APR_PCT"),
                ("--cex-min-entry-edge-apr-pct", "HL_BOROS_CEX_MIN_ENTRY_EDGE_APR_PCT"),
                ("--min-spread-apr-pct", "HL_BOROS_MIN_SPREAD_APR_PCT"),
                ("--max-payback-ttm-share", "HL_BOROS_MAX_PAYBACK_TTM_SHARE"),
            ),
            "--hold-to-maturity",
            "--no-roll-down-exit",
            "--no-underwater-legacy-exit",
            *_env_toggle("HL_BOROS_ALLOW_SPREAD_MARKETS", False, "--allow-spread-markets", "--no-allow-spread-markets"),
            "--block-cex-long-yu",
            "--prefer-ewma-14d",
            "--use-market-cost-model",
            "--enable-settle-fee-accrual",
            "--use-maker-entry-order",
            "--underwater-require-nonpositive-edge",
            "--use-market-margin-ratio",
            *_param_flags(("--child-clip-usd", "HL_BOROS_CHILD_CLIP_USD")),
            "--limit-exit",
        ]

    def _micro_alpha_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_micro_alpha_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_micro_alpha_paper"),
            "--snapshot-path",
            str(data_dir / "paper/hl_liq_funding_alpha/snapshot.json"),
            *_param_flags(
                ("--settlement-slot-notional-usd", "HL_MICRO_ALPHA_SLOT_USD"),
                ("--settlement-target-residual-vol-18m-bps", "HL_MICRO_ALPHA_TARGET_RVOL_BPS"),
                ("--settlement-tier2-slot-scale", "HL_MICRO_ALPHA_TIER2_SCALE"),
                ("--settlement-alo-rt-cost-bps", "HL_MICRO_ALPHA_ALO_RT_COST_BPS"),
                ("--settlement-min-pos-apr-pct", "HL_MICRO_ALPHA_MIN_POS_APR_PCT"),
                ("--settlement-min-net-funding-bps", "HL_MICRO_ALPHA_MIN_NET_FUNDING_BPS"),
                ("--settlement-stop-loss-rvol-mult", "HL_MICRO_ALPHA_STOP_LOSS_RVOL_MULT"),
                ("--settlement-min-post-hour-close-minutes", "HL_MICRO_ALPHA_MIN_POST_HOUR_CLOSE_MIN"),
                ("--settlement-max-spread-bps", "HL_MICRO_ALPHA_MAX_SPREAD_BPS"),
                ("--settlement-spread-ev-mult", "HL_MICRO_ALPHA_SPREAD_EV_MULT"),
                ("--h2-min-wall-usd", "HL_MICRO_ALPHA_H2_MIN_WALL_USD"),
                ("--h2-max-wall-dist-pct", "HL_MICRO_ALPHA_H2_MAX_WALL_DIST_PCT"),
            ),
            "--onchain-snapshot-path",
            str(data_dir / "paper/hl_onchain_events/latest_snapshot.json"),
            "--enforce-entry-window",
            *_env_toggle(
                "HL_MICRO_ALPHA_OI_SCALED_CLIP_GATE", True, "--oi-scaled-clip-gate", "--no-oi-scaled-clip-gate"
            ),
            "--adaptive-l2-clip" if micro_alpha_adaptive_l2_clip(default=True) else "--no-adaptive-l2-clip",
            *_param_flags(
                ("--min-adaptive-clip-usd", "HL_MICRO_ALPHA_MIN_ADAPTIVE_CLIP_USD"),
                ("--min-adaptive-clip-scale", "HL_MICRO_ALPHA_MIN_ADAPTIVE_CLIP_SCALE"),
            ),
            "--maker-alo",
            *_env_toggle(
                "HL_MICRO_ALPHA_ECONOMIC_SPREAD_GATE", True, "--economic-spread-gate", "--no-economic-spread-gate"
            ),
            *_env_toggle(
                "HL_MICRO_ALPHA_POSITIVE_ONLY",
                True,
                "--settlement-short-positive-funding-only",
                "--allow-negative-funding-settlement",
            ),
            *_env_toggle("HL_MICRO_ALPHA_H2_BOUNCE_ENABLED", False, "--h2-bounce-enabled", "--no-h2-bounce-enabled"),
        ]

    def _xsec_alpha_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        # The liquidity-gate defaults depend on HL_XSEC_USE_RL_ENSEMBLE, so they stay in code.
        use_rl = xsec_use_rl_ensemble()
        return [
            py,
            str(root / "scripts/analytics/run_hl_xsec_alpha_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xsec_alpha_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xsec_alpha_paper/report.md"),
            *_param_flags(
                ("--target-gross-leverage", "HL_XSEC_ALPHA_GROSS_LEV"),
                ("--per-leg-margin-leverage", "HL_XSEC_ALPHA_MARGIN_LEV"),
            ),
            "--min-oi-usd",
            os.environ.get("HL_XSEC_ALPHA_MIN_OI_USD", "5000000" if use_rl else "10000000"),
            "--min-day-vol-usd",
            os.environ.get("HL_XSEC_ALPHA_MIN_VOL_USD", "5000000" if use_rl else "10000000"),
            "--max-impact-spread-bps",
            os.environ.get("HL_XSEC_ALPHA_MAX_IMPACT_BPS", "15.0" if use_rl else "12.0"),
            *_param_flags(
                ("--rebalance-interval-hours", "HL_XSEC_ALPHA_REBAL_HOURS"),
                ("--funding-shock-weight", "HL_XSEC_ALPHA_FSHOCK_WEIGHT"),
                ("--premium-disloc-weight", "HL_XSEC_ALPHA_PDISLOC_WEIGHT"),
                ("--margin-buffer-share", "HL_XSEC_ALPHA_MARGIN_BUFFER_SHARE"),
            ),
            "--maker-alo",
            *(["--rl-ensemble"] if use_rl else []),
        ]

    def _xs_funding_shock_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_funding_shock_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_funding_shock_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_funding_shock_paper/report.md"),
            *_param_flags(
                ("--target-gross-leverage", "HL_XS_FSHOCK_GROSS_LEV"),
                ("--per-leg-margin-leverage", "HL_XS_FSHOCK_MARGIN_LEV"),
                ("--min-oi-usd", "HL_XS_FSHOCK_MIN_OI_USD"),
                ("--min-day-vol-usd", "HL_XS_FSHOCK_MIN_VOL_USD"),
                ("--max-impact-spread-bps", "HL_XS_FSHOCK_MAX_IMPACT_BPS"),
                ("--rebalance-interval-hours", "HL_XS_FSHOCK_REBAL_HOURS"),
                ("--weight-ema-alpha", "HL_XS_FSHOCK_EMA_ALPHA"),
                ("--rebalance-deadband-frac", "HL_XS_FSHOCK_DEADBAND_FRAC"),
                ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
            ),
            "--maker-alo",
        ]

    def _xs_session_vol_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_session_vol_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_session_vol_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_session_vol_paper/report.md"),
            *_param_flags(
                ("--target-gross-leverage", "HL_XS_SVOL_GROSS_LEV"),
                ("--per-leg-margin-leverage", "HL_XS_SVOL_MARGIN_LEV"),
                ("--min-oi-usd", "HL_XS_SVOL_MIN_OI_USD"),
                ("--min-day-vol-usd", "HL_XS_SVOL_MIN_VOL_USD"),
                ("--max-impact-spread-bps", "HL_XS_SVOL_MAX_IMPACT_BPS"),
                ("--rebalance-interval-hours", "HL_XS_SVOL_REBAL_HOURS"),
                ("--weight-ema-alpha", "HL_XS_SVOL_EMA_ALPHA"),
                ("--rebalance-deadband-frac", "HL_XS_SVOL_DEADBAND_FRAC"),
                ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
            ),
            "--maker-alo",
            "--dvol-spike-guard",
        ]

    def _xs_clv_pressure_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_clv_pressure_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_clv_pressure_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_clv_pressure_paper/report.md"),
            *_param_flags(
                ("--target-gross-leverage", "HL_XS_CLV_GROSS_LEV"),
                ("--per-leg-margin-leverage", "HL_XS_CLV_MARGIN_LEV"),
                ("--min-oi-usd", "HL_XS_CLV_MIN_OI_USD"),
                ("--min-day-vol-usd", "HL_XS_CLV_MIN_VOL_USD"),
                ("--max-impact-spread-bps", "HL_XS_CLV_MAX_IMPACT_BPS"),
                ("--rebalance-interval-hours", "HL_XS_CLV_REBAL_HOURS"),
                ("--weight-ema-alpha", "HL_XS_CLV_EMA_ALPHA"),
                ("--rebalance-deadband-frac", "HL_XS_CLV_DEADBAND_FRAC"),
                ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
            ),
            "--maker-alo",
        ]

    def _xs_funding_vr_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_xs_funding_vr_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_xs_funding_vr_paper"),
            "--report-path",
            str(data_dir / "paper/hl_xs_funding_vr_paper/report.md"),
            *_param_flags(
                ("--target-gross-leverage", "HL_XS_FVR_GROSS_LEV"),
                ("--per-leg-margin-leverage", "HL_XS_FVR_MARGIN_LEV"),
                ("--min-oi-usd", "HL_XS_FVR_MIN_OI_USD"),
                ("--min-day-vol-usd", "HL_XS_FVR_MIN_VOL_USD"),
                ("--max-impact-spread-bps", "HL_XS_FVR_MAX_IMPACT_BPS"),
                ("--rebalance-interval-hours", "HL_XS_FVR_REBAL_HOURS"),
                ("--weight-ema-alpha", "HL_XS_FVR_EMA_ALPHA"),
                ("--rebalance-deadband-frac", "HL_XS_FVR_DEADBAND_FRAC"),
                ("--margin-buffer-share", "HL_XS_MARGIN_BUFFER_SHARE"),
            ),
            "--maker-alo",
        ]

    def _listing_short_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_listing_short_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_listing_short_paper"),
            "--report-path",
            str(data_dir / "paper/hl_listing_short_paper/report.md"),
            *_param_flags(
                ("--slot-notional-frac", "HL_LISTING_SHORT_SLOT_FRAC"),
                ("--max-slots", "HL_LISTING_SHORT_MAX_SLOTS"),
                ("--btc-hedge-beta", "HL_LISTING_SHORT_BTC_BETA"),
                ("--min-first-days-volume-usd", "HL_LISTING_SHORT_MIN_VOL_USD"),
                ("--stop-slippage-bps", "HL_LISTING_SHORT_STOP_SLIPPAGE_BPS"),
                ("--intrahour-candle-interval", "HL_LISTING_SHORT_STOP_INTERVAL"),
                ("--max-missing-ticks", "HL_LISTING_SHORT_MAX_MISSING_TICKS"),
                ("--missing-market-adverse-haircut-pct", "HL_LISTING_SHORT_MISSING_HAIRCUT_PCT"),
            ),
            *_env_toggle(
                "HL_LISTING_SHORT_INTRAHOUR_HIGH_STOP",
                True,
                "--use-intrahour-high-stop",
                "--no-intrahour-high-stop",
                strict=True,
            ),
            *_env_toggle("HL_LISTING_SHORT_IDLE_SWEEP", True, "--enable-idle-cash-sweep"),
        ]

    def _promoted_alpha_pool_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_promoted_alpha_pool_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_promoted_alpha_pool_paper"),
            "--report-out",
            str(data_dir / "paper/hl_promoted_alpha_pool_paper/report.md"),
            *_param_flags(
                ("--target-gross-leverage", "HL_PROMOTED_POOL_GROSS_LEV"),
                ("--rebalance-interval-hours", "HL_PROMOTED_POOL_REBAL_HOURS"),
            ),
            *_env_optional("--registry-dir", "HL_PROMOTED_ALPHAS_DIR"),
        ]

    def _options_vrp_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_options_vrp_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_options_vrp_paper"),
        ]

    def _hip3_tradfi_mm_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_hip3_tradfi_mm_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_hip3_tradfi_mm_paper"),
        ]

    def _hip3_equity_rv_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_hip3_equity_rv_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_hip3_equity_rv_paper"),
        ]

    def _cex_dex_basis_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_cex_dex_basis_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_cex_dex_basis_paper"),
        ]

    def _cex_dex_canary_dry_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_cex_dex_canary_dry_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _crowding_fade_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_crowding_fade_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_crowding_fade_paper"),
        ]

    def _hlp_flow_liq_paper_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_hlp_flow_liq_paper_tick.py"),
            "--state-dir",
            str(data_dir / "paper/hl_hlp_flow_liq_paper"),
            "--onchain-path",
            str(data_dir / "paper/hl_onchain_events/latest_snapshot.json"),
            "--hlp-hedge-path",
            str(data_dir / "paper/hl_hlp_hedge/snapshot.json"),
        ]

    def _ai_council_tick_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_ai_council_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _forward_paper_tracker_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_forward_paper_tick.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _uw_feed_daily_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_uw_feed.py"),
            "--data-root",
            str(data_dir / "paper"),
            "--max-tickers",
            str(uw_max_tickers()),
        ]

    def _data_backup_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/ops/backup_hl_data.py"),
            "--data-root",
            str(data_dir / "paper"),
        ]

    def _risk_probe_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
        return [
            py,
            str(root / "scripts/analytics/run_hl_testnet_risk_probe.py"),
            "--hwm-state",
            str(data_dir / "paper/hl_testnet_hwm.json"),
            "--metamodel-state",
            str(data_dir / "paper/hl_metamodel/state.json"),
            "--output-json",
            str(data_dir / "paper/hl_testnet_risk/latest.json"),
            *_env_optional("--max-capital-loss-pct", "HL_TESTNET_MAX_CAPITAL_LOSS_PCT"),
        ]

    return SimpleNamespace(**{name: fn for name, fn in locals().items() if name.startswith("_") and callable(fn)})


def _xs_realistic_alo_fill_flag() -> str:
    return "--realistic-alo-fill" if _env_flag("HL_XS_REALISTIC_ALO_FILL", True) else "--no-realistic-alo-fill"


def xs_sleeve_exit_only_cmd(root: Path, data_dir: Path, sleeve: str) -> list[str]:
    """Stops of one combiner book, with the combiner's own fill model so the config epoch stays the same."""
    return [
        sys.executable,
        str(root / "scripts" / "analytics" / "run_hl_xs_sleeve_exit_only_tick.py"),
        "--data-root",
        str(data_dir / "paper"),
        _xs_realistic_alo_fill_flag(),
        "--sleeve",
        sleeve,
    ]


def _xs_meta_combiner_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(root / "scripts" / "analytics" / "run_hl_xs_meta_combiner_tick.py"),
        "--data-root",
        str(data_dir / "paper"),
    ]
    if xs_meta_include_promoted_pool():
        cmd.append("--include-promoted-pool")
    else:
        cmd.append("--no-include-promoted-pool")
    cmd.append(_xs_realistic_alo_fill_flag())
    # Research: 4h-rebalance and linear-EMA shadows of the funding core against its standalone baseline.
    if _env_flag("HL_XS_REBALANCE_SHADOWS", True):
        cmd.append("--rebalance-shadows")
    return cmd


def _crowdcent_ranking_daily_cmd(root: Path, data_dir: Path, _tg: bool) -> list[str]:
    """Daily idempotent multi-slot CrowdCent ``hyperliquid-ranking`` submission CLI argv."""
    cmd = [
        sys.executable,
        str(root / "scripts" / "analytics" / "run_hl_crowdcent_ranking.py"),
        "submit-daily",
        "--cache-dir",
        str(data_dir / "paper" / "hl_crowdcent"),
    ]
    if crowdcent_slot() == 1:
        cmd.append("--include-experimental")
    else:
        cmd.append("--primary-only")
    return cmd
