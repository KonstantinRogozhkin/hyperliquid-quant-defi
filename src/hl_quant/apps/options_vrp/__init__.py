"""Short-dated crypto options Variance Risk Premium (VRP) paper sleeve."""

from hl_quant.apps.options_vrp.config import OptionsVrpConfig
from hl_quant.apps.options_vrp.engine import run_options_vrp_paper_tick

__all__ = ["OptionsVrpConfig", "run_options_vrp_paper_tick"]
