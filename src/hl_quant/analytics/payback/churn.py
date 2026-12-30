"""Churn vs Carry & Thin-Book Outlier Detector: is each book paying more in rotation fees than it earns."""

from __future__ import annotations

from typing import Any

from hl_quant.analytics.payback.fund import FundReport
from hl_quant.analytics.payback.model import BookReport, CardBooks, PaybackInputs, Row
from hl_quant.analytics.payback.rows import _fmt_signed_usd, estimate_concave_impact_bps
from hl_quant.analytics.payback.testnet import LiveTestnetReport, MmQueueReport
from hl_quant.common.num import lenient_float as _sf
from hl_quant.portfolio.payback_bridge import metamodel_churn_row


def _classify_carry_churn_verdict(daily_carry: float, daily_fees: float) -> str:
    if daily_carry <= 0.01 and daily_fees <= 0.01:
        return "idle_cash"
    if daily_carry <= 0.01 or daily_fees > daily_carry:
        return "fee_churn_warning"
    if (daily_fees / daily_carry) >= 0.50:
        return "watch_carry"
    return "healthy_carry"


def _no_coin_outlier() -> Row:
    """Per-coin columns of a book that has no per-coin outlier."""
    return {
        "worst_coin": None,
        "worst_coin_pnl_usd": None,
        "worst_coin_share_pct": None,
        "best_coin": None,
        "best_coin_pnl_usd": None,
        "recovery_days_at_15pct_apr": None,
        "thin_book_guards_active": False,
        "recent_blocked_coins": [],
    }


def _fund_row(fund: FundReport) -> Row:
    verdict = _classify_carry_churn_verdict(fund.gross_daily, fund.fee_burn_daily)
    return {
        "strategy_id": "autopilot",
        "label_en": f"Capital Autopilot ({fund.tag})",
        "label_ru": f"Автопилот капитала ({fund.tag})",
        "days_observed": round(fund.days, 1),
        "daily_carry_usd": round(fund.gross_daily, 2),
        "daily_fee_burn_usd": round(fund.fee_burn_daily, 2),
        "daily_fee_burn_all_costs_usd": round(fund.fee_burn_daily - fund.rebalance_daily + fund.rebalance_all_daily, 2),
        "fee_to_carry_ratio": round(fund.fee_burn_daily / max(fund.gross_daily, 0.01), 2) if fund.gross_daily > 0.01 else None,
        "verdict": verdict,
        "note_en": f"HLP + active sleeves earn {_fmt_signed_usd(fund.gross_daily)}/day vs -${fund.fee_burn_daily:.2f}/day management, rebalancing and sleeve turnover."
        + (f" One-off rebalances of the last 14 days (-${fund.rebalance_one_off:.2f}) are not in the pace." if fund.rebalance_one_off > 0.0 else ""),
        "note_ru": f"Резерв HLP и активные рукава дают {_fmt_signed_usd(fund.gross_daily)}/день против -${fund.fee_burn_daily:.2f}/день управления, ребаланса и ротации позиций."
        + (f" Разовые ребалансы за 14 дней (-${fund.rebalance_one_off:.2f}) в темп не входят." if fund.rebalance_one_off > 0.0 else ""),
        **_no_coin_outlier(),
    }


def _spot_perp_row(book: BookReport) -> Row:
    daily, fees = book.totals.daily_usd, book.rotation_fees_daily_usd
    verdict = _classify_carry_churn_verdict(daily, fees)
    return {
        "strategy_id": "spot_perp_paper",
        "label_en": f"Spot + Perp ({book.tag})",
        "label_ru": f"Спот + Перп ({book.tag})",
        "days_observed": round(book.totals.days, 1),
        "daily_carry_usd": round(daily, 2),
        "daily_fee_burn_usd": round(fees, 2),
        "fee_to_carry_ratio": round(fees / max(daily, 0.01), 2) if daily > 0.01 else None,
        "verdict": verdict,
        "note_en": (
            f"Live funding + HLP reserve (+${daily:.2f}/d) outpaces closed-slot rotation fees (-${fees:.2f}/d)."
            if verdict == "healthy_carry"
            else (
                f"Elevated fee-to-carry watch: rotation fees (-${fees:.2f}/d) consume >=50% of live carry (+${daily:.2f}/d)."
                if verdict == "watch_carry"
                else (
                    "Waiting in cash / HLP for persistent positive funding."
                    if verdict == "idle_cash"
                    else f"Recent slot exits (-${fees:.2f}/d) temporarily exceed live carry (+${daily:.2f}/d); HLP + open pairs are recovering."
                )
            )
        ),
        "note_ru": (
            f"Доход пар и HLP (+${daily:.2f}/дн) перекрывает комиссии ротации (-${fees:.2f}/дн)."
            if verdict == "healthy_carry"
            else (
                f"Зона наблюдения: комиссии ротации (-${fees:.2f}/дн) составляют >=50% от кэри (+${daily:.2f}/дн)."
                if verdict == "watch_carry"
                else (
                    "Ждёт устойчивого положительного фандинга в кэше / HLP."
                    if verdict == "idle_cash"
                    else f"Комиссии недавней ротации слотов (-${fees:.2f}/дн) пока выше текущего кэри (+${daily:.2f}/дн); резерв HLP и открытые пары отбивают расход."
                )
            )
        ),
        **_no_coin_outlier(),
    }


def _cross_dex_row(book: BookReport) -> Row:
    daily, fees = book.totals.daily_usd, book.rotation_fees_daily_usd
    verdict = _classify_carry_churn_verdict(daily, fees)
    return {
        "strategy_id": "cross_dex_paper",
        "label_en": f"Cross-DEX HL×Lighter×Ext ({book.tag})",
        "label_ru": f"Кросс-DEX HL×Lighter×Ext ({book.tag})",
        "days_observed": round(book.totals.days, 1),
        "daily_carry_usd": round(daily, 2),
        "daily_fee_burn_usd": round(fees, 2),
        "fee_to_carry_ratio": round(fees / max(daily, 0.01), 2) if daily > 0.01 else None,
        "verdict": verdict,
        "note_en": (
            f"Active Cross-DEX spread & reserve carry (+${daily:.2f}/d) exceeds rotation fee drag (-${fees:.2f}/d); 8h min-hold guard active."
            if verdict == "healthy_carry"
            else (
                f"Elevated fee-to-carry watch: rotation fees (-${fees:.2f}/d) consume >=50% of carry (+${daily:.2f}/d)."
                if verdict == "watch_carry"
                else (
                    "In cash — awaiting >=15% persistent Cross-DEX spread."
                    if verdict == "idle_cash"
                    else f"Early pair rotation fees (-${fees:.2f}/d) > live carry (+${daily:.2f}/d); 8h min-hold soft-exit guard active."
                )
            )
        ),
        "note_ru": (
            f"Кэри кросс-DEX пар и резерва (+${daily:.2f}/дн) выше расхода на ротацию (-${fees:.2f}/дн); включено удержание >=8 ч."
            if verdict == "healthy_carry"
            else (
                f"Зона наблюдения: комиссии ротации (-${fees:.2f}/дн) составляют >=50% от кэри (+${daily:.2f}/дн)."
                if verdict == "watch_carry"
                else (
                    "В кэше — ждёт устойчивый спред >=15% между DEX."
                    if verdict == "idle_cash"
                    else f"Комиссии ранней ротации пар (-${fees:.2f}/дн) выше текущего кэри (+${daily:.2f}/дн); включён фильтр удержания >=8 ч."
                )
            )
        ),
        **_no_coin_outlier(),
    }


def _hip3_row(book: BookReport) -> Row:
    daily, fees = book.totals.daily_usd, book.rotation_fees_daily_usd
    verdict = _classify_carry_churn_verdict(daily, fees)
    return {
        "strategy_id": "hip3_paper",
        "label_en": f"HIP-3 Cross-Builder ({book.tag})",
        "label_ru": f"HIP-3 Меж-площадочный ({book.tag})",
        "days_observed": round(book.totals.days, 1),
        "daily_carry_usd": round(daily, 2),
        "daily_fee_burn_usd": round(fees, 2),
        "fee_to_carry_ratio": round(fees / max(daily, 0.01), 2) if daily > 0.01 else None,
        "verdict": verdict,
        "note_en": (
            f"Active HIP-3 builder spread & reserve carry (+${daily:.2f}/d) exceeds rotation fee burn (-${fees:.2f}/d)."
            if verdict == "healthy_carry"
            else (
                f"Elevated fee-to-carry watch: rotation fees (-${fees:.2f}/d) consume >=50% of carry (+${daily:.2f}/d)."
                if verdict == "watch_carry"
                else (
                    "In cash — zero weekend fee burn while awaiting US TradFi / RWA session spreads."
                    if verdict == "idle_cash"
                    else f"Prior session rotation fees (-${fees:.2f}/d) > weekend carry (+${daily:.2f}/d); 8h min-hold guard active."
                )
            )
        ),
        "note_ru": (
            f"Спред HIP-3 пар и резерва (+${daily:.2f}/дн) перекрывает комиссии ротации (-${fees:.2f}/дн)."
            if verdict == "healthy_carry"
            else (
                f"Зона наблюдения: комиссии ротации (-${fees:.2f}/дн) составляют >=50% от кэри (+${daily:.2f}/дн)."
                if verdict == "watch_carry"
                else (
                    "В кэше — нулевой расход комиссий в ожидании сессии TradFi / RWA."
                    if verdict == "idle_cash"
                    else f"Комиссии прошлых сделок (-${fees:.2f}/дн) выше кэри выходного дня (+${daily:.2f}/дн); включён фильтр >=8 ч."
                )
            )
        ),
        **_no_coin_outlier(),
    }


def _cex_dex_row(book: BookReport) -> Row:
    daily, fees = book.totals.daily_usd, book.rotation_fees_daily_usd
    verdict = _classify_carry_churn_verdict(daily, fees)
    return {
        "strategy_id": "cex_dex_paper",
        "label_en": f"CEX×DEX HL×OKX/Bybit/Bin ({book.tag})",
        "label_ru": f"CEX×DEX HL×OKX/Bybit/Bin ({book.tag})",
        "days_observed": round(book.totals.days, 1),
        "daily_carry_usd": round(daily, 2),
        "daily_fee_burn_usd": round(fees, 2),
        "fee_to_carry_ratio": round(fees / max(daily, 0.01), 2) if daily > 0.01 else None,
        "verdict": verdict,
        "note_en": (
            f"Active CEX×DEX spread & reserve carry (+${daily:.2f}/d) vs rotation fees (-${fees:.2f}/d)."
            if verdict != "idle_cash"
            else "In cash — awaiting persistent CEX×DEX spread >=15% APR."
        ),
        "note_ru": (
            f"Кэри CEX×DEX и резерва (+${daily:.2f}/дн) против комиссий (-${fees:.2f}/дн)."
            if verdict != "idle_cash"
            else "В кэше — ждёт устойчивый спред CEX×DEX >=15% годовых."
        ),
        **_no_coin_outlier(),
    }


def _stat_arb_row(book: BookReport) -> Row:
    daily, fees = book.totals.daily_usd, book.rotation_fees_daily_usd
    verdict = "idle_cash" if (daily <= 0.01 and fees <= 0.01) else "non_carry_sleeve"
    return {
        "strategy_id": "stat_arb_paper",
        "label_en": f"Stat-Arb Pairs ({book.tag})",
        "label_ru": f"Стат-арбитраж пар ({book.tag})",
        "days_observed": round(book.totals.days, 1),
        "daily_carry_usd": round(daily, 2),
        "daily_fee_burn_usd": round(fees, 2),
        "fee_to_carry_ratio": None,
        "verdict": verdict,
        "note_en": f"Cointegrated mean-reversion pairs & reserve pace (+${daily:.2f}/d) vs closed-pair fees (-${fees:.2f}/d).",
        "note_ru": f"Темп стат-арбитражных пар и резерва (+${daily:.2f}/дн) против комиссий закрытых кругов (-${fees:.2f}/дн).",
        **_no_coin_outlier(),
    }


def _testnet_row(testnet: LiveTestnetReport, per_coin: list[Any], audit_recent: list[Any]) -> Row:
    """The Testnet book: which coin made the loss, and the guards that keep thin books out."""
    worst_coin: str | None = None
    worst_coin_pnl: float = 0.0
    best_coin: str | None = None
    best_coin_pnl: float = 0.0
    for pc in per_coin:
        if not isinstance(pc, dict):
            continue
        c_name = str(pc.get("coin") or "")
        c_net = _sf(pc.get("net_pnl_usd"), 0.0)
        if c_name and (worst_coin is None or c_net < worst_coin_pnl):
            worst_coin = c_name
            worst_coin_pnl = c_net
        if c_name and (best_coin is None or c_net > best_coin_pnl):
            best_coin = c_name
            best_coin_pnl = c_net
    tn_total_loss_abs = abs(min(0.0, testnet.equity - testnet.capital_base))
    worst_loss_share_pct = (
        min(100.0, (abs(min(0.0, worst_coin_pnl)) / tn_total_loss_abs) * 100.0)
        if tn_total_loss_abs > 0.01 and worst_coin_pnl < 0
        else 0.0
    )
    rec_15pct_days = (
        round(testnet.card["breakeven_required_usd"] / max(testnet.capital_base * 0.15 / 365.0, 0.01), 0)
        if testnet.card["breakeven_required_usd"] > 0.01
        else 0.0
    )
    recent_thin_blocked: list[str] = []
    recent_oracle_blocked: list[str] = []
    for r_aud in audit_recent[:8]:
        if isinstance(r_aud, dict):
            for c_b in r_aud.get("thin_book_blocked_coins") or []:
                if str(c_b) not in recent_thin_blocked:
                    recent_thin_blocked.append(str(c_b))
            for c_o in r_aud.get("oracle_band_blocked_coins") or []:
                if str(c_o) not in recent_oracle_blocked:
                    recent_oracle_blocked.append(str(c_o))
    return {
        "strategy_id": "testnet_alo_live",
        "label_en": f"Live Testnet ALO ({testnet.tag})",
        "label_ru": f"Живой Testnet ALO ({testnet.tag})",
        "days_observed": round(testnet.days, 1),
        "daily_carry_usd": round(testnet.daily_carry, 2),
        "daily_fee_burn_usd": round(testnet.daily_fees, 2),
        "fee_to_carry_ratio": round(testnet.daily_fees / max(testnet.daily_carry, 0.01), 2)
        if testnet.daily_carry > 0.01
        else None,
        "verdict": "thin_book_outlier" if worst_loss_share_pct >= 40.0 else ("fee_churn_warning" if testnet.daily_fees > max(0.0, testnet.daily_carry) else "healthy_carry"),
        "note_en": (
            f"{worst_coin} caused {worst_loss_share_pct:.0f}% of drawdown ({_fmt_signed_usd(worst_coin_pnl)}) on thin Testnet book"
            + (f" (vs {best_coin} {_fmt_signed_usd(best_coin_pnl)}). " if best_coin and best_coin_pnl > 0 else ". ")
            + "4 thin-book guards active: <=45bps spread, >=$250/5x L2 depth, <=1% oracle band, <=8% alt cap & 3% exit collar."
            if worst_coin and worst_coin_pnl < 0
            else "4 thin-book guards active: <=45bps spread, >=$250/5x L2 depth, <=1% oracle band, <=8% alt cap & 3% exit collar."
        ),
        "note_ru": (
            f"Монета {worst_coin} дала {worst_loss_share_pct:.0f}% просадки ({_fmt_signed_usd(worst_coin_pnl)}) на пустом стакане Testnet"
            + (f" (тогда как {best_coin} принёс {_fmt_signed_usd(best_coin_pnl)}). " if best_coin and best_coin_pnl > 0 else ". ")
            + "Включены 4 защиты: спред <=45 б.п., глубина L2 >=$250 / 5x ордера, коридор оракула <=1%, лимит альткоина <=8% и 3% коридор выхода."
            if worst_coin and worst_coin_pnl < 0
            else "Включены 4 защиты от пустого стакана: спред <=45 б.п., глубина L2 >=$250 / 5x ордера, оракул <=1%, лимит альта <=8% и 3% коридор выхода."
        ),
        "worst_coin": worst_coin,
        "worst_coin_pnl_usd": round(worst_coin_pnl, 2) if worst_coin else None,
        "worst_coin_share_pct": round(worst_loss_share_pct, 1) if worst_coin else None,
        "best_coin": best_coin,
        "best_coin_pnl_usd": round(best_coin_pnl, 2) if best_coin else None,
        "recovery_days_at_15pct_apr": rec_15pct_days,
        "thin_book_guards_active": True,
        "thin_book_guards": {
            "max_entry_spread_bps": 45.0,
            "min_entry_top5_depth_usd": 250.0,
            "min_entry_depth_order_mult": 5.0,
            "max_entry_oracle_dev_pct": 1.0,
            "max_alt_coin_weight_pct": 8.0,
            "max_exit_oracle_collar_pct": 3.0,
            "concave_impact_eta": 0.5,
            "concave_impact_at_min_depth_bps": estimate_concave_impact_bps(50.0, 250.0),
        },
        "recent_blocked_coins": sorted(set(recent_thin_blocked + recent_oracle_blocked)),
    }


def _mm_queue_row(queue: MmQueueReport) -> Row:
    avg_mk_bps = (queue.fill_weighted_markout_bps / queue.fills) if queue.fills > 0 else 0.0
    return {
        "strategy_id": "mm_paper_queue",
        "label_en": f"Paper MM Queue ({queue.tag})",
        "label_ru": f"Paper MM стакан ({queue.tag})",
        "days_observed": round(queue.days, 1),
        "daily_carry_usd": round(max(0.0, queue.daily_pnl), 2),
        "daily_fee_burn_usd": round(abs(min(0.0, queue.daily_pnl)), 2),
        "fee_to_carry_ratio": None,
        "verdict": "non_carry_sleeve" if avg_mk_bps >= 0.0 else "fee_churn_warning",
        "note_en": f"Avellaneda-Stoikov queue simulator ({queue.fills} fills, 5s markout {avg_mk_bps:+.2f} bps) · 0% Autopilot weight.",
        "note_ru": f"Симулятор очереди Avellaneda-Stoikov ({queue.fills} сделок, 5с маркаут {avg_mk_bps:+.2f} б.п.) · 0% вес в Автопилоте.",
        **_no_coin_outlier(),
    }


def churn_detectors(
    inp: PaybackInputs,
    *,
    fund: FundReport,
    cards: CardBooks,
    metamodel_disabled: bool,
    testnet: LiveTestnetReport,
    mm_queue: MmQueueReport | None,
) -> list[Row]:
    metamodel = cards.metamodel
    rows = [
        _fund_row(fund),
        _spot_perp_row(cards.spot_perp),
        _cross_dex_row(cards.cross_dex),
        _hip3_row(cards.hip3),
        metamodel_churn_row(
            mm_tag=metamodel.tag,
            mm_days=metamodel.totals.days,
            mm_daily_carry=metamodel.totals.daily_usd,
            mm_daily_fee_burn=metamodel.rotation_fees_daily_usd,
            mm_disabled=metamodel_disabled,
            fmt_signed_usd=_fmt_signed_usd,
        ),
        _testnet_row(testnet, inp.testnet_per_coin, inp.testnet_audit_recent),
    ]
    if cards.cex_dex is not None:
        rows.append(_cex_dex_row(cards.cex_dex))
    if cards.stat_arb is not None:
        rows.append(_stat_arb_row(cards.stat_arb))
    if mm_queue is not None:
        rows.append(_mm_queue_row(mm_queue))
    return rows
