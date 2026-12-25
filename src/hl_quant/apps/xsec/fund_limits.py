"""The live fund's coin limit, applied to the legs of the XS baskets the fund holds.

The fund owns shares of whole baskets. When one jumpy coin passes the fund's limit, it can only sell all the
baskets that hold it. So a basket the fund holds keeps each leg small enough by itself: at most the fund's
limit divided by the largest share the baskets may take together (``xs_cap``). Then the coin fits the limit
however the fund splits its capital between the baskets, and no basket has to know what the others hold.
The fund's own check stays the last line.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from hl_quant.alpha.xsec.config import MS_PER_HOUR
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import as_float
from hl_quant.common.portfolio_store import PRIMARY_ID, portfolio_store
from hl_quant.hl_portfolio_netting import risk_underlying
from hl_quant.portfolio.coin_risk import coin_cap, load_coin_risk

# Longer than the slowest fund schedule (every 4 hours). An older state does not tell what the fund holds now.
FUND_STATE_MAX_AGE_MS = 6 * MS_PER_HOUR
# A held leg is cut only once it outgrows its limit by this much, so price noise does not trade it every hour.
LEG_LIMIT_BAND = 0.05


def fund_leg_limits(state_dir: Path, strategy_id: str, coins: Iterable[str], now_ms: int) -> dict[str, float]:
    """Largest weight of each coin in this basket, as a share of its equity.

    Empty for a basket the fund does not hold now, a research copy of a live basket, or a missing or old fund
    state: then the basket trades on its own limits alone.
    """
    if state_dir.name != f"hl_{strategy_id}":
        return {}
    root = state_dir.parent
    fund = dict_or_empty(read_json_safe(portfolio_store(root, PRIMARY_ID).state))
    fresh = 0 <= now_ms - as_float(fund.get("last_tick_ms")) <= FUND_STATE_MAX_AGE_MS
    if not fresh or as_float(dict_or_empty(fund.get("sleeve_allocations_usd")).get(strategy_id)) <= 0.0:
        return {}
    # Imported here: the portfolio files build on the fund, which reads these baskets.
    from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, primary_policy

    try:
        policy = primary_policy()
    except PortfolioConfigError:
        return {}  # the fund does not tick on a broken file either
    if policy.xs_cap <= 0.0:
        return {}
    risk = load_coin_risk(root, now_ms)
    share = policy.coin_cap_headroom / policy.xs_cap
    # A coin without a price history gets no limit here: missing data must not trade a basket. The fund counts
    # such a coin as a volatile one and reads its history right after the basket buys it.
    return {
        coin: share * coin_cap(risk.daily_vol(name), policy.coin_cap, policy.coin_risk_cap)
        for coin in coins
        if (name := risk_underlying(coin)) in risk.returns
    }
