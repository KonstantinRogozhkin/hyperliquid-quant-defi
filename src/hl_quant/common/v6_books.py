"""Private V6 paper inputs, keyed by the existing risk slots they occupy."""

from pathlib import Path

from hl_quant.common.portfolio_store import PORTFOLIOS_DIR

V6_ARMS: tuple[str, ...] = ("v6_control", "v6_defensive", "v6_nfrc", "v6_arbitrage", "v6_multi_alpha")
TARGET_APR = 27.0
SHOCK = "xs_funding_shock_paper"
CLV = "xs_clv_pressure_paper"
VR = "xs_funding_vr_paper"
BASIS = "cex_dex_basis_paper"
PRIVATE = Path(PORTFOLIOS_DIR) / ".v6"
NFRC = Path(f"xs_rebalance_shadow__{VR}__nfrc_linear")
BOOKS = {
    "v6_nfrc": {VR: NFRC},
    "v6_arbitrage": {BASIS: PRIVATE / "basis"},
    "v6_multi_alpha": {BASIS: PRIVATE / "basis", SHOCK: PRIVATE / "ward", CLV: PRIVATE / "wick"},
}


def book_path(pid: str, relative: str) -> str:
    folder, _, tail = relative.partition("/")
    path = BOOKS.get(pid, {}).get(folder.removeprefix("hl_"))
    return str(path / tail) if path else relative
