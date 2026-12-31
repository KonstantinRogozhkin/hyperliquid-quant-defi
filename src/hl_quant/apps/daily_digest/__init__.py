"""Unified 4-system daily Telegram digest (Counter-NMR Hedge, Allora, CrowdCent, Numerai)."""

from hl_quant.apps.daily_digest.collector import (
    collect_allora_section,
    collect_crowdcent_section,
    collect_nmr_hedge_section,
    collect_numerai_section,
    run_daily_digest,
)
from hl_quant.apps.daily_digest.formatter import format_daily_digest_html

__all__ = [
    "collect_allora_section",
    "collect_crowdcent_section",
    "collect_nmr_hedge_section",
    "collect_numerai_section",
    "format_daily_digest_html",
    "run_daily_digest",
]
