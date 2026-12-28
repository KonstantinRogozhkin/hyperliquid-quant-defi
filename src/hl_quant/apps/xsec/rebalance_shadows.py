"""Research variants of the funding-core sleeves that run as standalone shadow books."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from hl_quant.alpha.xsec.config import XSecAlphaConfig, with_linear_ema

# Standalone shadow books that test changes to the funding core (a slower rebalance, a linear target EMA, one
# signal instead of two) against its own baseline. None is netted with the live sleeves nor visible to Autopilot; all share the live
# tick's data.
REBALANCE_SHADOW_PREFIX = "xs_rebalance_shadow"
REBALANCE_SHADOW_HOURS = 4.0
REBALANCE_SHADOW_DEADBAND_MULT = 2.0


def rebalance_shadow_configs(cfg: XSecAlphaConfig) -> dict[str, XSecAlphaConfig]:
    """``baseline``: the live config run standalone. ``slow4h``: rebalance every 4h with twice the
    deadband. The EMA only steps on a rebalance, so its alpha is compounded over the longer interval
    to keep the same smoothing time constant: the variant trades less, not on a slower signal.
    ``linear_ema``: the live config, but the EMA averages fresh books outside the projection, so the
    book follows its signal and forgets its start date (see ``LinearEmaXSecConfig``).
    ``nfrc_linear`` (only a book that blends NFRC with the variance ratio): ``linear_ema`` on NFRC alone. In the
    18-month replay the variance ratio added nothing, see ``docs/reports/xs-funding-vr-deep-test.md``."""
    steps = REBALANCE_SHADOW_HOURS / max(float(cfg.rebalance_interval_hours), 1e-9)
    alpha = 1.0 - (1.0 - min(1.0, max(0.0, float(cfg.weight_ema_alpha)))) ** steps
    variants = {
        "baseline": cfg,
        "slow4h": replace(
            cfg,
            rebalance_interval_hours=REBALANCE_SHADOW_HOURS,
            weight_ema_alpha=round(alpha, 6),
            rebalance_deadband_frac=float(cfg.rebalance_deadband_frac) * REBALANCE_SHADOW_DEADBAND_MULT,
        ),
        "linear_ema": with_linear_ema(cfg),
    }
    if cfg.nfrc_weight > 0.0 and cfg.var_ratio_weight > 0.0:
        variants["nfrc_linear"] = with_linear_ema(replace(cfg, nfrc_weight=1.0, var_ratio_weight=0.0))
    return variants


def rebalance_shadow_dir(data_root: Path, sleeve_id: str, variant: str) -> Path:
    # A sibling of the live sleeve folders: the idle-cash accrual reads the reserve rate from the parent.
    return data_root / f"{REBALANCE_SHADOW_PREFIX}__{sleeve_id}__{variant}"
