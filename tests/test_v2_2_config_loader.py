"""Unit tests for declarative YAML configs and ``hl_quant.common.config_loader`` (ADR-003)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from hl_quant.central_treasury import CentralTreasuryConfig
from hl_quant.common import config_loader
from hl_quant.common.config_loader import (
    ConfigSecurityError,
    build_eligibility_policy_from_config,
    build_optimizer_config_from_config,
    build_promotion_policy_from_config,
    build_treasury_config_from_config,
    default_config_root,
    load_env_config,
    load_instruments_config,
    load_strategy_config,
    load_yaml_config,
)
from hl_quant.instrument_registry import EligibilityPolicy
from hl_quant.portfolio_optimizer import PortfolioOptimizerConfig
from hl_quant.shadow_runner import PromotionPolicy


def test_config_loader_uses_only_yaml_safe_load() -> None:
    """Verify ``config_loader.py`` never invokes unsafe ``yaml.load``."""
    src_path = Path(config_loader.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    called_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "yaml":
                called_attrs.add(node.func.attr)
    assert called_attrs == {"safe_load"}


def test_default_config_root_and_raw_loaders() -> None:
    root = default_config_root()
    assert root.is_dir()
    assert (root / "instruments.yaml").is_file()

    instruments = load_instruments_config()
    assert "XYZ:GOLD" in instruments["hip3_standard_fee_markets"]
    assert set(instruments["toxic_blacklist"]) == {
        "WLFI",
        "TRUMP",
        "FARTCOIN",
        "PUMP",
        "MELANIA",
        "LIT",
    }

    mm = load_strategy_config("mm_hip3")
    assert mm["max_quote_age_ms"] == pytest.approx(1500.0)
    assert mm["max_feed_stale_ms"] == pytest.approx(5000.0)
    assert mm["hip3_growth_only"] is True
    assert mm["hip3_growth_maker_fee_bps"] == pytest.approx(0.30)
    assert mm["btc_dvol_warn"] == pytest.approx(60.0)
    assert mm["btc_dvol_halt"] == pytest.approx(75.0)

    for env_name in ("paper", "testnet", "mainnet"):
        env_doc = load_env_config(env_name)
        assert env_doc["mode"] == env_name
        assert env_doc["enable_testnet_execution"] is False
        assert env_doc["enable_mainnet_execution"] is False
        assert env_doc["worker_plane"] in {"all", "execution", "batch"}

    mainnet_doc = load_env_config("mainnet")
    assert mainnet_doc["read_only"] is True
    assert mainnet_doc["max_child_usd"] == pytest.approx(0.0)


def test_typed_builders_produce_valid_dataclasses() -> None:
    elig = build_eligibility_policy_from_config()
    assert isinstance(elig, EligibilityPolicy)
    assert elig.min_oi_usd == pytest.approx(10_000_000.0)
    assert elig.min_day_vol_usd == pytest.approx(10_000_000.0)
    assert elig.max_impact_spread_bps == pytest.approx(12.0)
    assert elig.require_impact_spread is True
    assert elig.allow_hip3 is True
    assert elig.hip3_growth_only is False
    assert {"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"}.issubset(elig.blacklist)

    opt = build_optimizer_config_from_config()
    assert isinstance(opt, PortfolioOptimizerConfig)
    assert opt.risk_aversion_lambda == pytest.approx(2.0)
    assert opt.tc_aversion_gamma == pytest.approx(1.0)
    assert opt.default_one_way_cost_bps == pytest.approx(3.0)
    assert opt.max_coin_weight == pytest.approx(0.15)
    assert opt.max_gross_leverage == pytest.approx(2.50)
    assert opt.max_net_dollar_frac == pytest.approx(0.02)
    assert opt.max_net_beta == pytest.approx(0.03)
    assert opt.max_directional_sleeve_weight == pytest.approx(0.05)
    assert opt.min_trade_notional_usd == pytest.approx(50.0)
    assert opt.cap_to_intent_notional is True

    treasury = build_treasury_config_from_config()
    assert isinstance(treasury, CentralTreasuryConfig)
    assert treasury.default_cross_leverage == pytest.approx(3.0)
    assert treasury.hip3_isolated_leverage == pytest.approx(2.0)
    assert treasury.margin_safety_buffer_frac == pytest.approx(0.02)
    assert treasury.max_hlp_weight == pytest.approx(0.05)
    assert treasury.target_hlp_weight == pytest.approx(0.03)
    assert treasury.max_daily_hlp_inflow_weight == pytest.approx(0.015)
    assert treasury.hlp_lockup_hours == pytest.approx(96.0)
    assert treasury.max_yield_stack_weight == pytest.approx(0.50)
    assert treasury.min_yield_stack_liq_buffer_pct == pytest.approx(25.0)

    promo = build_promotion_policy_from_config()
    assert isinstance(promo, PromotionPolicy)
    assert promo.min_clean_hours == pytest.approx(168.0)
    assert promo.min_closed_trades == 10
    assert promo.min_sharpe_delta == pytest.approx(0.15)
    assert promo.min_paired_tstat == pytest.approx(1.50)
    assert promo.max_dd_degradation_pct == pytest.approx(0.50)
    assert promo.require_zero_critical_breaches is True


@pytest.mark.parametrize(
    "bad_name",
    [
        "../secret",
        "../../etc/passwd",
        "nested/mm_hip3",
        "mm_hip3\\evil",
        "",
        "unknown_strategy",
        "MM_HIP3",
    ],
)
def test_strategy_loader_rejects_path_traversal_and_unknown_names(bad_name: str) -> None:
    with pytest.raises(ValueError):
        load_strategy_config(bad_name)


@pytest.mark.parametrize(
    "bad_env",
    [
        "prod",
        "staging",
        "../paper",
        "envs/paper",
        "MAINNET",
        "",
    ],
)
def test_env_loader_rejects_invalid_envs(bad_env: str) -> None:
    with pytest.raises(ValueError):
        load_env_config(bad_env)


@pytest.mark.parametrize(
    "yaml_body",
    [
        "testnet_api_url: https://evil.example.com\n",
        "nested:\n  api_url: https://api.hyperliquid.xyz\n",
        "base_url: https://api.hyperliquid.xyz\n",
        "hl_enable_testnet_execution: false\n",
        "hl_allow_mainnet_micro_execution: false\n",
        "require_agent_wallet: false\n",
        "manual_ack_required: false\n",
        "max_capital_loss_pct: 99.0\n",
        "private_key: deadbeef\n",
        "hl_auth_secret: supersecret\n",
        "enable_testnet_execution: true\n",
        "enable_mainnet_execution: true\n",
        "nested:\n  enable_testnet_execution: 'true'\n",
        "nested:\n  enable_mainnet_execution: 1\n",
        "leaked_hex: '0x" + ("a" * 64) + "'\n",
        "leaked_bot: '123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi'\n",
    ],
)
def test_security_guard_rejects_protected_keys_and_enabled_execution(
    tmp_path: Path, yaml_body: str
) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text(yaml_body, encoding="utf-8")
    with pytest.raises(ConfigSecurityError):
        load_yaml_config(bad_file)


def test_mainnet_env_requires_read_only_true(tmp_path: Path) -> None:
    envs_dir = tmp_path / "envs"
    envs_dir.mkdir(parents=True)
    (envs_dir / "mainnet.yaml").write_text(
        "\n".join(
            [
                "mode: mainnet",
                "read_only: false",
                "enable_testnet_execution: false",
                "enable_mainnet_execution: false",
                "worker_plane: batch",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSecurityError, match="mainnet_env_config_requires_read_only_true"):
        load_env_config("mainnet", config_root=tmp_path)


def test_non_finite_yaml_value_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "nan.yaml"
    bad_file.write_text("threshold: .nan\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non_finite_config_value"):
        load_yaml_config(bad_file)
