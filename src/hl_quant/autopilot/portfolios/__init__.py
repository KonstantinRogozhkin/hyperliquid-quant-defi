"""Multi-portfolio fund: several Autopilot-style portfolios, each with its own allocator, on shared books."""

from hl_quant.autopilot.portfolios.spec import (
    PORTFOLIOS_DIR as PORTFOLIOS_DIR,
    PortfolioConfigError as PortfolioConfigError,
    PortfolioSpec as PortfolioSpec,
    load_portfolio_specs as load_portfolio_specs,
)
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks as run_portfolio_ticks
