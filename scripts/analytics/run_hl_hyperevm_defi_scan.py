#!/usr/bin/env python3
"""Run read-only HyperEVM (Chain 999) on-chain DEX & HyperCore cross-layer DeFi scanner.

Reads live Uniswap-V3-style pools on HyperSwap V3 and Project X (PRJX V3) via JSON-RPC,
compares them against HyperCore Spot & Perp markets, checks HLP / child liquidator vaults,
and reports extreme funding dislocations. Optionally delivers Rich HTML table to Telegram.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_hyperevm_defi as defi  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402
from hl_quant.common.dotenv import load_dotenv as _load_dotenv  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


# The LST anchor stands in for the staking redemption rate, which only grows. A pool that once traded at a premium
# would hold it too high for good, so a price no pool confirms for this long stops being an anchor.
LST_ANCHOR_MAX_AGE_MS = 7 * 86_400_000


def _qualified_lst_price(rows: Any, field: str) -> float | None:
    """Highest plausible ``field`` among the liquid LST pools of a scan."""
    prices = [
        float(row.get(field) or row.get("pool_price_in_quote") or 0.0)
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict)
        and float(row.get("onchain_tvl_usd") or 0.0) >= 500_000.0
        and float(row.get("slippage_25k_bps") or 9999.0) <= 5.0
    ]
    return max((v for v in prices if 0.80 <= v <= 1.50), default=None)


def previous_lst_anchor(prev_doc: Any, now_ms: int) -> dict[str, float] | None:
    """``{ratio, observed_ms}`` carried from the last snapshot, or ``None`` once no pool has confirmed it for a week."""
    if not isinstance(prev_doc, dict):
        return None
    kept = prev_doc.get("lst_nav_anchor")
    if isinstance(kept, dict):
        ratio, observed_ms = float(kept.get("ratio") or 0.0), int(kept.get("observed_ms") or 0)
    else:  # a snapshot from before the anchor carried its time: the week starts there
        ratio = _qualified_lst_price(prev_doc.get("lst_depeg_arb"), "nav_anchor_price") or 0.0
        observed_ms = int(prev_doc.get("observed_at_ms") or 0)
    if not 0.80 <= ratio <= 1.50 or now_ms - observed_ms > LST_ANCHOR_MAX_AGE_MS:
        return None
    return {"ratio": ratio, "observed_ms": observed_ms}


def next_lst_anchor(prev: dict[str, float] | None, rows: Any, now_ms: int) -> dict[str, float] | None:
    """The anchor to keep: a pool price at or above it renews it, anything lower leaves it to age."""
    best = _qualified_lst_price(rows, "pool_price_in_quote")
    if best is not None and (prev is None or best >= prev["ratio"]):
        return {"ratio": best, "observed_ms": now_ms}
    return prev


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


@app.command()
def main(
    output_dir: Path = typer.Option(ROOT / "data/paper/hl_hyperevm_defi", help="Directory for JSON & markdown artifacts"),
    report_path: Path | None = typer.Option(None, help="Optional dated report path under docs/reports/"),
    max_spot_arb_rpc_latency_ms: float | None = typer.Option(
        None,
        min=10.0,
        max=10_000.0,
        help="Skip V3 spot-arb quoter loops when RPC latency exceeds this threshold (ms; default: HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS or 100.0)",
    ),
    rpc_url: str | None = typer.Option(
        None,
        help="Primary/dedicated HyperEVM JSON-RPC URL (default: HL_HYPEREVM_RPC_URL or public RPC)",
    ),
    rpc_urls: str | None = typer.Option(
        None,
        help="Comma-separated HyperEVM RPC URLs to race by eth_blockNumber latency (default: HL_HYPEREVM_RPC_URLS or primary public RPC)",
    ),
    telegram: bool = typer.Option(False, help="Send Rich HTML DeFi scan summary to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    prev_lst_anchor: dict[str, float] | None = None
    prev_snap_path = output_dir / "snapshot.json"
    if prev_snap_path.is_file():
        try:
            prev_doc = json.loads(prev_snap_path.read_text(encoding="utf-8"))
            prev_lst_anchor = previous_lst_anchor(prev_doc, int(time.time() * 1000))
        except Exception:
            prev_lst_anchor = None
    scan_kwargs: dict[str, object] = {
        "rpc_url": rpc_url,
        "max_spot_arb_rpc_latency_ms": max_spot_arb_rpc_latency_ms,
        "candidate_urls": rpc_urls,
        "lst_min_fallback_anchor_ratio": prev_lst_anchor["ratio"] if prev_lst_anchor else None,
    }
    if rpc_url is None and rpc_urls is None and not os.getenv("HL_HYPEREVM_RPC_URL", "").strip():
        scan_kwargs["use_default_rpc_pool"] = True
    snap = defi.run_hyperevm_defi_scan(**scan_kwargs)  # type: ignore[arg-type]
    md = defi.format_hyperevm_defi_markdown(snap)

    doc = snap.to_dict()
    doc["lst_nav_anchor"] = next_lst_anchor(prev_lst_anchor, doc.get("lst_depeg_arb"), int(doc["observed_at_ms"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(output_dir / "snapshot.json", json.dumps(doc, indent=2))
    _write_text_atomic(output_dir / "report.md", md)
    if report_path is not None:
        _write_text_atomic(report_path, md)

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich = defi.format_hyperevm_defi_telegram_rich_html(snap)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            except Exception as exc:  # noqa: BLE001
                tg = {"ok": False, "error": str(exc)}
            typer.echo(f"telegram={json.dumps(tg)}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
