"""HIP-3 TradFi equity perps maker-only market-making paper sleeve (AdverseGuard model)."""

from hl_quant.apps.hip3_tradfi_mm.config import Hip3TradfiMmConfig
from hl_quant.apps.hip3_tradfi_mm.engine import run_hip3_tradfi_mm_paper_tick

__all__ = ["Hip3TradfiMmConfig", "run_hip3_tradfi_mm_paper_tick"]
