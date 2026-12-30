"""Scenarios of the Testnet executor for ``executor_replay.py``: hand-written ones and a random generator."""

from __future__ import annotations

import random
from typing import Any

from tests.invariants.executor_replay import META, MIDS, T0_MS, Spec

# --------------------------------------------------------------------------- random scenarios

_ALO_RULES: list[Any] = [
    "fill", "fill", "fill", "fill", "rest", "rest", ["part", 0.5], ["part", 0.2], ["part", 0.93], ["later", 1, 1.0], ["later", 2, 0.6],
    ["later", 3, 1.0], "taken", "cross", "reject", "lost", "raise", "lost_fill", "err",
]
_IOC_RULES: list[Any] = ["fill", "fill", "fill", ["part", 0.5], ["part", 0.1], "nomatch", "err", "raise", "lost", "lag", "silent"]
_CANCEL_RULES = ["ok", "ok", "ok", "ok", "noop", "raise", "lost", "err", "race"]


def _some(rng: random.Random, p: float) -> bool:
    return rng.random() < p


def _random_book(rng: random.Random, coins: list[str], *, calm: bool) -> dict[str, list[Any]]:
    book: dict[str, list[Any]] = {}
    for c in coins:
        mid = MIDS[c] * rng.choice([1.0, 1.0, 1.0, 1.001, 0.996, 1.001 if calm else 1.013])
        half = mid * rng.choice([0.5, 1.0, 1.0, 2.0, 4.0, 5.0 if calm else 9.0]) / 1e4
        digits = 6 if mid < 1.0 else (3 if mid < 1_000 else 1)
        bid, ask = round(mid - half, digits), round(mid + half, digits)
        if ask <= bid:
            ask = round(bid + 10**-digits, digits)
        if not calm and _some(rng, 0.02):
            bid, ask = rng.choice([(ask, bid), (0.0, ask), (bid, bid)])  # crossed, empty side, locked
        book[c] = [bid, ask, rng.choice([500, 5_000, 45_000]) if _some(rng, 0.01 if calm else 0.06) else 0]
    return book


def _random_venue(rng: random.Random, coins: list[str]) -> dict[str, Any]:
    calm = _some(rng, 0.35)
    v: dict[str, Any] = {
        "alo": [("fill" if calm and _some(rng, 0.8) else rng.choice(_ALO_RULES)) for _ in range(rng.randint(0, 14))],
        "alo_default": rng.choice(["fill", "rest", "fill", ["part", 0.4]]),
        "ioc": [rng.choice(_IOC_RULES) for _ in range(rng.randint(0, 8))],
        "ioc_default": rng.choice(["fill", "fill", "nomatch", ["part", 0.3]]),
        "cancel": [rng.choice(_CANCEL_RULES) for _ in range(rng.randint(0, 4))],
        "cancel_default": rng.choice(["ok", "ok", "ok", "noop"]),
        "leverage": [rng.choice(["ok", "ok", "ok", "raise", "err"]) for _ in range(rng.randint(0, 3))],
        "read_s": rng.choice([0.0, 0.0, 0.2, 1.5]),
    }
    if _some(rng, 0.2):
        first = rng.randint(0, 6)
        v["account_fail"] = list(range(first, first + rng.choice([1, 2, 3, 3, 4])))
    if _some(rng, 0.12):
        v["bbo_fail"] = [rng.randint(0, 4)]
    if _some(rng, 0.06):
        v["ref_fail"] = [rng.randint(0, 3)]
    if _some(rng, 0.06):
        v["depth_fail"] = [rng.randint(0, 3)]
    if _some(rng, 0.35):
        v["drift_bps"] = {c: [rng.choice([0.0, 0.0, 1.0, -3.0, 6.0, -12.0, 60.0]) for _ in range(6)] for c in coins if _some(rng, 0.6)}
    if _some(rng, 0.1):
        v["bbo_gone"] = {str(rng.randint(0, 3)): [rng.choice(coins)]}
    if _some(rng, 0.1):
        v["bbo_age_ms"] = {str(rng.randint(0, 3)): rng.choice([5_000, 40_000])}
    if _some(rng, 0.1):
        v["ref_at"] = {str(rng.randint(0, 3)): {c: MIDS[c] * rng.choice([1.02, 0.994]) for c in coins if _some(rng, 0.5)}}
    if _some(rng, 0.1):
        v["depth_at"] = {str(rng.randint(0, 3)): {rng.choice(coins): [500.0, 700.0]}}
    if _some(rng, 0.1):
        v["breaker_at"] = rng.randint(0, 5)
    if _some(rng, 0.12):
        v["account_at"] = {str(rng.randint(0, 5)): {"equity_usd": 9_300.0, "free_margin_usd": rng.choice([9_000.0, 900.0])}}
    return v


def random_spec(seed: int) -> Spec:
    """One reproducible scenario; every value is plain JSON.

    Half of the seeds keep the pre-trade gates mostly open, so the cycle gets as far as the two legs; the other
    half breaks the account, the book and the limits in every combination.
    """
    rng = random.Random(seed)
    calm = _some(rng, 0.5)

    def fault(p: float) -> bool:
        return rng.random() < (p * 0.12 if calm else p)

    coins = ["BTC", "ETH", "SOL", "HYPE", "DOGE", *(["ISO"] if _some(rng, 0.2) else []), *(["WLFI"] if _some(rng, 0.2) else [])]
    equity = rng.choice([10_000.0, 10_000.0, 2_000.0, 600.0])
    traded = rng.sample(coins, rng.randint(2, min(5, len(coins))))
    unit = rng.choice([0.05, 0.1, 0.2])
    targets = {c: round(unit * rng.choice([1.0, 1.0, 0.5, 1.5]) * (1 if i % 2 == 0 else -1), 4) for i, c in enumerate(traded)}
    if fault(0.15):
        targets = {c: abs(w) for c, w in targets.items()}
    if fault(0.2):
        targets[rng.choice(traded)] = 0.0
    book = _random_book(rng, coins, calm=calm)
    positions: dict[str, float] = {}
    for c in coins:
        if not _some(rng, 0.35):
            continue
        w = targets.get(c, 0.0) * rng.choice([1.0, 0.5, -0.7, 2.0]) or rng.choice([-0.1, 0.06, 0.002])
        positions[c] = round(equity * w / MIDS[c], META[c]["sz_decimals"])
    open_orders = [
        {
            "coin": c, "oid": 100 + i, "side": rng.choice(["B", "A"]), "limitPx": str(book[c][0]),
            "sz": str(round(300.0 / MIDS[c], META[c]["sz_decimals"])), "reduceOnly": _some(rng, 0.3),
        }
        for i, c in enumerate(coins)
        if _some(rng, 0.2)
    ]
    account: dict[str, Any] = {
        "equity_usd": equity,
        "free_margin_usd": round(equity * (rng.choice([0.7, 0.15]) if fault(0.3) else 0.8), 2),
        "positions": {c: s for c, s in positions.items() if s},
        "open_orders": open_orders,
        "with_notional": _some(rng, 0.85),
    }
    if _some(rng, 0.5):
        account["leverage"] = {c: rng.choice([["cross", 3], ["cross", 20], ["isolated", 2]]) for c in coins if _some(rng, 0.6)}
    if fault(0.12) and positions:
        account["upnl"] = {rng.choice(list(positions)): -0.03 * equity}
    if _some(rng, 0.1):
        account.update(is_unified=False, perps_equity_usd=round(equity * 0.8, 2), spot_usdc_usd=round(equity * 0.2, 2))

    files: dict[str, Any] = {}
    limits: dict[str, Any] = {
        "two_leg_sequential_mode": calm or _some(rng, 0.75),
        "two_leg_first_leg_timeout_s": rng.choice([0.0, 2.0, 5.0]),
        "two_leg_second_leg_timeout_s": rng.choice([0.0, 0.0, 3.0]),
        "max_child_usd": rng.choice([1_000.0, 1_000.0, 400.0, 150.0]),
        "max_entry_oracle_dev_pct": rng.choice([1.0, 1.0, 0.5, 0.0]) if not calm else 2.0,
        "max_entry_spread_bps": rng.choice([15.0, 15.0, 6.0, 0.0]) if not calm else rng.choice([15.0, 0.0]),
        "min_entry_top5_depth_usd": rng.choice([5_000.0, 0.0]),
        "max_single_coin_weight": 0.15 if fault(0.3) else 0.5,
        "max_post_trade_net_delta_pct": rng.choice([10.0, 2.0, 0.0]),
    }
    if fault(0.1):
        limits["max_gross_leverage"] = 0.3
    if fault(0.1):
        limits["blocked_coins"] = [rng.choice(coins)]
    if fault(0.1):
        limits["allowed_entry_coins"] = rng.sample(coins, 3)
    if _some(rng, 0.1):
        limits["allow_only_isolated"] = True
    if _some(rng, 0.1):
        limits["use_kappa_alo_offset"] = True
        kappa = {c: {"kappa_per_bp": rng.choice([0.4, 1.5, "0.8", 0.0, "bad"]), "empirical_sigma_1s_bps": rng.choice([0.7, "x", None])} for c in coins}
        files["hl_mm_calibration/calibration.json"] = rng.choice([kappa, kappa, kappa, {**kappa, "BTC": 1}, [1], "{broken"])
    if _some(rng, 0.1):
        limits["coin_stop_loss_cooldown_hours"] = 0.0
    if _some(rng, 0.1):
        limits["flatten_on_drawdown"] = False
    if _some(rng, 0.06):
        limits["derisk_on_kill_switch"] = False
    if fault(0.1):
        limits["block_settlement_alo_blackout"] = True

    depth = {c: rng.choice([[90_000.0, 80_000.0], [30_000.0, 25_000.0], [22_000.0, 19_000.0] if calm else [6_000.0, 9_000.0]]) for c in coins}
    if fault(0.15):
        depth[rng.choice(coins)] = [900.0, 1_200.0]
    reference = {c: round(MIDS[c] * rng.choice([1.0, 1.0, 1.0, 1.002, 0.985 if fault(0.3) else 1.0]), 8) for c in coins}
    cycle: dict[str, Any] = {"fetchers": calm or _some(rng, 0.85), "two_leg_poll_interval_s": rng.choice([1.0, 0.5, 2.0])}
    if fault(0.3):
        gone = rng.choice(coins)
        kept = book.pop(gone)
        cycle["book_tops"] = {**{c: list(q) for c, q in book.items()}, gone: rng.choice([[kept[0], None, 0], [None, kept[1], 0], [None, None, 0]])}
        cycle["skipped_unquoted_coins"] = [gone] if gone not in targets or _some(rng, 0.5) else []
        if _some(rng, 0.7):
            cycle["orphan_target_weights"] = dict(targets)
            targets.pop(gone, None)
    if _some(rng, 0.45):
        longs = [c for c, w in targets.items() if w > 0]
        shorts = [c for c, w in targets.items() if w < 0]
        pairs = [{a: targets[a], b: targets[b]} for a, b in zip(longs, shorts, strict=False)]
        if pairs and _some(rng, 0.2):
            pairs.append(dict(pairs[0]))
        cycle["pair_groups"] = pairs
        cycle["own_pair_state"] = _some(rng, 0.3)
        if pairs and _some(rng, 0.25):
            cycle["pair_controller"] = {"pair_groups": pairs[:1], "equity_usd": equity, "opened_ms": T0_MS - 90_000}
            if _some(rng, 0.4):
                cycle.pop("pair_groups")
    if fault(0.2):
        cycle["high_water_mark_usd"] = equity * rng.choice([1.02, 1.08])
    if fault(0.15):
        cycle["capital_base_usd"] = equity * rng.choice([1.05, 1.2])
        if _some(rng, 0.5):
            cycle["capital_floor_base_usd"] = equity * rng.choice([1.02, 1.15])
    if fault(0.15):
        cycle["oracle_equity_usd"] = equity * rng.choice([0.99, 0.93])
    if _some(rng, 0.15):
        cycle["foreign_coins"] = [rng.choice(coins)]
    if open_orders and _some(rng, 0.2):
        cycle["foreign_order_oids"] = [open_orders[0]["oid"]]
    if fault(0.15):
        cycle["blocked_entry_coins"] = [rng.choice(coins)]
    if fault(0.12):
        cycle["watchdog_reduce_only"] = True
    if _some(rng, 0.1):
        cycle["cancel_unmanaged_orders"] = True
    if _some(rng, 0.2):
        cycle["paper_universe"] = rng.sample(coins, 4)
        limits["enforce_paper_universe_parity"] = _some(rng, 0.6)
    if _some(rng, 0.2):
        cycle["sleeve_id"] = "xs"
        cycle["subaccount_address"] = rng.choice([None, "0xsub"])
        c = rng.choice(list(book))
        cycle["sibling_open_orders_by_subaccount"] = {
            "mm": [{"coin": c, "side": rng.choice(["B", "A"]), "limitPx": str(rng.choice(book[c][:2])), "sz": "1"}]
        }
    if _some(rng, 0.15) and "book_tops" not in cycle and rng.random() < 0.6:
        cycle["book_tops"] = {c: [q[0], q[1], rng.choice([3.0, 40.0]), rng.choice([5.0, 60.0])] for c, q in book.items()}
    if _some(rng, 0.15):
        cycle["asset_ctxs"] = {c: {"dayNtlVlm": rng.choice(["1e9", "bad", 5e6, None]), "funding": "0.00001"} for c in coins}
    if fault(0.12):
        limits["max_abs_funding_apr_pct"] = 50.0
        cycle["funding_apr_by_coin"] = {rng.choice(coins): rng.choice([-80.0, 120.0])}
    if fault(0.15):
        cycle["xs_constraints"] = {"limits": {"dollar": rng.choice([0.02, 0.4])}, "loadings": {}}
    if _some(rng, 0.1):
        cycle["own_cooldowns"] = True
    if _some(rng, 0.15):
        name = "own_cooldowns.json" if cycle.get("own_cooldowns") else "hl_testnet_coin_sl_cooldowns.json"
        files[name] = {rng.choice(coins): T0_MS + 3_600_000, rng.choice(coins): T0_MS - 1, "BAD": "x"}
    if fault(0.05):
        cycle["audit"] = False
    if _some(rng, 0.1):
        cycle["without"] = rng.sample(["fetch_bbo_fn", "fetch_reference_px_fn", "fetch_book_depth_fn"], rng.randint(1, 2))

    reconcile: dict[str, Any] = {
        "leg_chase_timeout_s": rng.choice([0.0, 4.0, 8.0]),
        "leg_chase_mid_shift_bps": rng.choice([4.0, 4.0, 0.0]),
        "max_unhedged_leg_usd": rng.choice([25.0, 25.0, 100.0, 0.0]),
        "max_residual_delta_pct_nav": rng.choice([0.0, 1.5, 1.5, 5.0]),
        "enable_beta_hedge_fallback": _some(rng, 0.65),
        "allow_entry_orders": _some(rng, 0.85),
        "force_residual_unwind": _some(rng, 0.25),
        "with_initial_bbo": _some(rng, 0.7),
        "with_reference": _some(rng, 0.9),
        "with_depth": _some(rng, 0.85),
        "poll_interval_s": rng.choice([1.0, 2.0]),
    }
    if "pair_groups" in cycle:
        reconcile["pair_groups"] = cycle["pair_groups"]
    if "foreign_coins" in cycle:
        reconcile["foreign_coins"] = cycle["foreign_coins"]
    if "sibling_open_orders_by_subaccount" in cycle:
        reconcile["sibling_open_orders_by_subaccount"] = cycle["sibling_open_orders_by_subaccount"]
        reconcile["own_subaccount"] = "xs"
    if _some(rng, 0.15):
        reconcile["blocked_entry_coins"] = [rng.choice(coins)]
    if _some(rng, 0.2):
        reconcile["cancel_unconfirmed_coins"] = [rng.choice(coins)]
    if _some(rng, 0.15):
        reconcile["expected_net_weight"] = 0.0
    if _some(rng, 0.2):
        reconcile["max_fallback_children"] = rng.choice([1, 2])
    if _some(rng, 0.05):
        reconcile["default_limits"] = True

    spec: Spec = {
        "kind": rng.choice(["cycle", "chain", "chain"] if calm else ["cycle", "chain", "chain", "reconcile", "reconcile", "reconcile"]),
        "adapter": rng.choice(["exchange"] * 5 + ["ledger"] * 2 + ["single", "no_ioc", *([] if calm else ["dry_run"])]),
        "now_ms": T0_MS + rng.choice([0, 0, 0, 150_000, 390_000]),
        "account": account,
        "targets": targets,
        "book": book,
        "reference_px": reference if _some(rng, 0.93) else None,
        "depth": depth if _some(rng, 0.9) else None,
        "limits": limits,
        "cycle": cycle,
        "reconcile": reconcile,
        "files": files,
        "venue": _random_venue(rng, coins),
    }
    if spec["adapter"] == "no_ioc":
        spec["kind"] = "cycle"
    if fault(0.08):
        spec["breaker"] = rng.choice([{}, {"tripped": False}, {"tripped": False, "age_ms": 3 * 3_600_000}]) or True
    return spec


# --------------------------------------------------------------------------- hand-written scenarios


def _spec(**over: Any) -> Spec:
    """A quiet market with a BTC / SOL pair to open; ``over`` replaces the targets and single values of the other sections."""
    base: Spec = {
        "kind": "cycle",
        "adapter": "exchange",
        "account": {"equity_usd": 10_000.0, "free_margin_usd": 8_000.0},
        "targets": {"BTC": 0.08, "SOL": -0.08},
        "book": {
            "BTC": [99_990.0, 100_010.0, 0],
            "ETH": [2_499.5, 2_500.5, 0],
            "SOL": [149.97, 150.03, 0],
            "HYPE": [39.99, 40.01, 0],
            "DOGE": [0.19995, 0.20005, 0],
        },
        "reference_px": dict(MIDS),
        "depth": {c: [90_000.0, 80_000.0] for c in ("BTC", "ETH", "SOL", "HYPE", "DOGE")},
        "limits": {
            "two_leg_sequential_mode": True,
            "two_leg_first_leg_timeout_s": 3.0,
            "max_single_coin_weight": 0.5,
        },
        "cycle": {"fetchers": True, "high_water_mark_usd": 10_050.0, "oracle_equity_usd": 9_990.0},
        "reconcile": {
            "leg_chase_timeout_s": 4.0,
            "max_residual_delta_pct_nav": 1.5,
            "enable_beta_hedge_fallback": True,
            "with_initial_bbo": True,
        },
        "venue": {"alo_default": "fill"},
    }
    for key, value in over.items():
        merge = key != "targets" and isinstance(value, dict) and isinstance(base.get(key), dict)
        base[key] = {**base[key], **value} if merge else value
    return base


_HELD = {"BTC": 0.008, "SOL": -5.33}
_PAIR = [{"BTC": 0.08, "SOL": -0.08}]
_TWO_PAIRS = {"BTC": 0.1, "SOL": -0.1, "ETH": 0.1, "HYPE": -0.1}

# name -> (scenario, fragments its rendering must contain: what the scenario is there to pin)
SCENARIOS: dict[str, tuple[Spec, tuple[str, ...]]] = {
    # ---- the whole cycle
    "dry_run": (
        _spec(
            adapter="dry_run",
            targets={**_TWO_PAIRS, "SOL": -0.1, "BTC": 0.1},
            account={"positions": {"HYPE": 30.0, "DOGE": 4_000.0}, "leverage": {"DOGE": ["cross", 20]}},
            cycle={"pair_groups": [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}], "paper_universe": ["BTC", "SOL", "ETH", "HYPE"]},
        ),
        ('"mode": "dry_run"', '"status": "ok"', '"pair_controller_summary"'),
    ),
    "full_fill_both_legs": (_spec(), ('"phase": "second_leg_submitted"', '"fill_ratio": 1.0')),
    "full_fill_ledger": (
        _spec(kind="chain", adapter="ledger", limits={"max_child_usd": 400.0}, venue={"alo": ["taken", "taken"]}),
        ('"ORDER_SUBMITTED"', '"ORDER_FILLED"', '"phase": "second_leg_submitted"', '"status": "hedged"'),
    ),
    "two_pairs_in_order": (
        _spec(targets=_TWO_PAIRS, cycle={"pair_groups": [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}]}),
        ('"units": 2', '"BTC/SOL"', '"ETH/HYPE"'),
    ),
    "all_at_once_without_fetchers": (_spec(cycle={"fetchers": False}), ('"placed_count": 2',)),
    "first_leg_partial": (
        _spec(kind="chain", venue={"alo": [["part", 0.4]]}),
        ('"fill_ratio": 0.4', '"phase": "second_leg_submitted"', '"status": "hedged"'),
    ),
    "first_leg_timeout": (
        _spec(kind="chain", venue={"alo_default": "rest"}),
        ('"phase": "first_leg_unfilled_cancelled"', '["sleep", 1.0]'),
    ),
    "first_leg_fills_late": (_spec(venue={"alo": [["later", 2, 1.0]]}), ('"phase": "second_leg_submitted"', '["fetch_account", 2]')),
    "first_leg_cancel_unconfirmed": (
        _spec(kind="chain", venue={"alo": [["part", 0.5]], "alo_default": "rest", "cancel": ["noop", "ok"]}),
        ('"phase": "first_leg_cancel_unconfirmed_skip_second"', '"action": "retry_cancel_unconfirmed_first_leg"'),
    ),
    "exchange_refuses_orders": (
        _spec(venue={"alo_default": "reject"}),
        ('"status": "order_rejected"', '"phase": "first_leg_rejected_skip_second"'),
    ),
    "exchange_refuses_payload": (_spec(adapter="ledger", venue={"alo_default": "err"}), ('"ORDER_REJECTED"', '"status": "order_rejected"')),
    "post_only_cross_retried": (_spec(venue={"alo": ["cross"]}), ('"limit_px": 99989.0', '"phase": "second_leg_submitted"')),
    "reply_lost_order_rests": (
        _spec(kind="chain", venue={"alo": ["lost", "fill"]}),
        ('"status_unknown": true', '"phase": "first_leg_unfilled_cancelled"'),
    ),
    "reply_lost_order_filled": (_spec(kind="chain", venue={"alo": ["lost_fill"]}), ('"status_unknown": true', '"phase": "second_leg_submitted"')),
    "reply_lost_order_never_arrived": (
        _spec(kind="chain", venue={"alo": ["raise"]}),
        ('"status_unknown": true', '"first_leg_cancel_unconfirmed": true'),
    ),
    "account_down_mid_unit": (
        _spec(targets=_TWO_PAIRS, cycle={"pair_groups": [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}]},
              venue={"alo_default": "rest", "account_fail": [0, 1, 2, 3, 4]}),
        ('"phase": "aborted"', '"skipped_units": 1', "two_leg_unit_aborted"),
    ),
    "abort_cancel_fails_too": (
        _spec(venue={"alo_default": "rest", "account_fail": [0, 1, 2, 3], "cancel": ["raise"]}),
        ("two_leg_abort_cancel_failed", '"first_leg_cancel_unconfirmed": true'),
    ),
    "stale_book_at_start": (
        _spec(book={"BTC": [99_990.0, 100_010.0, 45_000]}, account={"open_orders": [
            {"coin": "SOL", "oid": 7, "side": "A", "limitPx": "150.1", "sz": "1.0", "reduceOnly": False}]}),
        ('"stale_feed:BTC=45.0s>30.0s"', '"derisk_mode": "none"', '"cancelled_count": 1'),
    ),
    "stale_exit_book_takes_orphan_path": (
        _spec(book={"ETH": [2_499.5, 2_500.5, 45_000]}, account={"positions": {"ETH": 0.5}}),
        ('"orphan_unwind_count": 2',),
    ),
    "stale_book_between_legs": (
        _spec(venue={"alo": [["later", 1, 1.0]], "bbo_age_ms": {"0": 40_000}}),
        ('"phase": "second_leg_skipped_stale_or_dislocated"', "stale_feed:SOL(40.0s>30.0s)"),
    ),
    "market_reads_fail_between_legs": (
        _spec(kind="chain", venue={"alo": [["later", 1, 1.0]], "ref_fail": [0]}),
        ("reference_px_refresh_failed", '"action": "chase_ioc"'),
    ),
    "depth_gone_between_legs": (
        _spec(venue={"alo": [["later", 1, 1.0]], "depth_at": {"0": {"SOL": [300.0, 200.0]}}}),
        ('"phase": "second_leg_skipped_stale_or_dislocated"', "l2_liquidity:SOL"),
    ),
    "second_leg_partial_completed_by_ioc": (
        _spec(kind="chain", limits={"max_child_usd": 300.0}, venue={"alo": ["fill", "fill", "fill", ["part", 0.1], "rest", "rest"]}),
        ('"phase": "ioc_hedge_completion_fallback"', '"place_ioc_order"', '"status": "hedged"'),
    ),
    "second_leg_ioc_nomatch_unwinds_first": (
        _spec(kind="chain", venue={"alo": ["fill", "rest"], "ioc": ["nomatch", "fill"]}),
        ('"phase": "ioc_reduce_unhedged_fallback"', '"reduce_only": true'),
    ),
    "second_leg_cancel_unconfirmed": (
        _spec(kind="chain", venue={"alo": ["fill", "rest"], "cancel": ["noop", "ok"]}),
        ('"phase": "ioc_hedge_deferred_unconfirmed_cancel_b"',),
    ),
    "second_leg_mid_shift": (
        _spec(limits={"two_leg_second_leg_timeout_s": 5.0}, venue={"alo": ["fill", "rest"], "drift_bps": {"SOL": [0.0, 12.0]}}),
        ('"phase": "second_leg_mid_shift_triggered"',),
    ),
    "ioc_blocked_by_oracle": (
        _spec(limits={"max_entry_oracle_dev_pct": 0.0}, reference_px={"BTC": 98_000.0, "SOL": 147.0}, venue={"alo": ["fill", "rest"]}),
        ('"phase": "ioc_oracle_guard_blocked"',),
    ),
    "ioc_blocked_by_sibling_order": (
        _spec(
            cycle={"sleeve_id": "xs", "sibling_open_orders_by_subaccount": {
                "mm": [{"coin": "BTC", "side": "A", "limitPx": "100005", "sz": "1"}, {"coin": "SOL", "side": "B", "limitPx": "149.96", "sz": "9"}]}},
            venue={"alo": ["fill", "rest"]},
        ),
        ('"phase": "ioc_stp_blocked"',),
    ),
    "reversal_closes_before_entry": (
        _spec(account={"positions": {"BTC": -0.01, "SOL": 6.0}}, venue={"alo": ["rest", "fill", ["part", 0.5]]}),
        ('"reduce_only": true', '"two_leg_sequential"'),
    ),
    "breaker_tripped_before": (
        _spec(breaker=True, account={"positions": {"ETH": 0.5}}),
        ('"global_circuit_breaker:drawdown_limit"', '"reduce_only": true'),
    ),
    "breaker_evaluation_stale": (_spec(breaker={"tripped": False, "age_ms": 10_800_000}), ("stale_circuit_breaker_evaluation",)),
    "breaker_trips_between_units": (
        _spec(targets=_TWO_PAIRS, cycle={"pair_groups": [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}]}, venue={"breaker_at": 1}),
        ('"phase": "skipped_account_risk_or_circuit_breaker"', '"global_circuit_breaker:drawdown_limit"'),
    ),
    "drawdown_between_units": (
        _spec(
            targets=_TWO_PAIRS, cycle={"pair_groups": [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}]},
            venue={"account_at": {"2": {"equity_usd": 9_200.0}}},
        ),
        ('"phase": "skipped_account_risk_or_circuit_breaker"', "drawdown_limit:8.46%>=5.00%"),
    ),
    "drawdown_flattens": (
        _spec(
            account={"equity_usd": 9_000.0, "positions": {**_HELD, "WLFI": 900.0}, "open_orders": [
                {"coin": "HYPE", "oid": 8, "side": "B", "limitPx": "39.9", "sz": "5", "reduceOnly": False}]},
            cycle={"oracle_equity_usd": 8_950.0, "foreign_order_oids": [8]},
        ),
        ('"derisk_mode": "flatten"', '"drawdown_limit:', '"cancelled_count": 1'),
    ),
    "capital_floor_flattens": (
        _spec(account={"positions": _HELD}, cycle={"capital_base_usd": 12_000.0, "capital_floor_base_usd": 11_500.0}),
        ('"derisk_mode": "flatten"', '"capital_floor:', '"capital_loss_pct"'),
    ),
    "low_margin_reduces": (
        _spec(account={"free_margin_usd": 900.0, "positions": {"BTC": 0.03, "SOL": -30.0}}),
        ('"derisk_mode": "reduce_only"', '"low_free_margin:'),
    ),
    "gross_leverage_reduces": (
        _spec(targets={"BTC": 0.45, "SOL": -0.45, "ETH": 0.45, "HYPE": -0.45}, account={"positions": {"BTC": 0.06, "SOL": -40.0, "ETH": 2.0}}),
        ('"derisk_mode": "reduce_only"', '"gross_leverage:'),
    ),
    "unquoted_orphan_unwound": (
        _spec(
            targets={"BTC": 0.1, "SOL": -0.1, "WLFI": 0.05}, account={"positions": {"WLFI": 9_000.0}},
            cycle={"book_tops": {"WLFI": [0.149, None, 0]}, "skipped_unquoted_coins": ["WLFI"], "orphan_target_weights": {"WLFI": 0.05}},
        ),
        ('"derisk_mode": "orphan_unwind_only"', '"missing_quote:WLFI"'),
    ),
    "cancel_fails": (
        _spec(
            account={"positions": {"BTC": 0.03}, "open_orders": [
                {"coin": "BTC", "oid": 5, "side": "B", "limitPx": "99000", "sz": "0.01", "reduceOnly": False}]},
            venue={"cancel": ["raise"]},
        ),
        ('"cancel_failed_coins": ["BTC"]', '"cancelled_count": 0'),
    ),
    "leverage_refused": (_spec(venue={"leverage": ["err", "raise"]}), ('"blocked_leverage_coins": ["BTC", "SOL"]',)),
    "stop_loss_drops_partner": (
        _spec(targets=_TWO_PAIRS, account={"positions": {"BTC": 0.01, "SOL": -6.0}, "upnl": {"SOL": -400.0}},
              cycle={"pair_groups": [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}]}),
        ('"coin_stop_loss_triggered": ["SOL"]', '"hl_testnet_coin_sl_cooldowns.json"'),
    ),
    "thin_hedge_leg_scales_entries": (
        _spec(targets={"BTC": 0.2, "SOL": -0.1, "HYPE": -0.1}, depth={"HYPE": [500.0, 400.0]}),
        ('"thin_book_blocked_coins": ["HYPE"]',),
    ),
    "blocked_rotation_leg_keeps_hedge": (
        _spec(targets={"BTC": 0.15, "ETH": -0.15}, account={"positions": {"SOL": 10.0, "ETH": -0.6}}, depth={"BTC": [500.0, 400.0]}),
        ('"thin_book_blocked_coins": ["BTC"]',),
    ),
    "stranded_leg_unwound": (
        _spec(targets={"BTC": 0.15, "ETH": -0.15}, account={"positions": {"ETH": -0.6}}, depth={"BTC": [500.0, 400.0]}),
        ('"thin_book_blocked_coins": ["BTC"]', '"reduce_only": true'),
    ),
    "neutrality_blocks_entries": (
        _spec(targets={"BTC": 0.3, "SOL": -0.1}, cycle={"xs_constraints": {"limits": {"dollar": 0.02}, "loadings": {}}}),
        ('"entries_blocked": true', '"neutrality"'),
    ),
    "watchdog_only_reduces": (
        _spec(cycle={"watchdog_reduce_only": True}, account={"positions": {"BTC": 0.03, "SOL": -20.0}}),
        ('"watchdog_reduce_only": true', '"reduce_only": true'),
    ),
    "foreign_inventory_left_alone": (
        _spec(account={"positions": {"HYPE": 50.0}, "open_orders": [
            {"coin": "HYPE", "oid": 31, "side": "A", "limitPx": "41", "sz": "10", "reduceOnly": False},
            {"coin": "ETH", "oid": 32, "side": "B", "limitPx": "2400", "sz": "0.1", "reduceOnly": False}]},
              cycle={"foreign_order_oids": [31], "foreign_coins": ["DOGE"]}),
        ('"foreign_coins": ["DOGE", "HYPE"]',),
    ),
    "single_order_adapter": (_spec(adapter="single", limits={"max_child_usd": 500.0}, venue={"alo": ["fill", "raise"]}), ('"place_alo_order"',)),
    "no_audit_log": (_spec(cycle={"audit": False, "data_root": True, "pair_groups": _PAIR}, breaker=True), ('"files": {}',)),
    "malformed_pairs_and_orders": (
        _spec(
            targets=_TWO_PAIRS, breaker=True,
            account={"equity_usd": 9_000.0, "positions": {"BTC": 0.01, "SOL": -6.0, "ETH": 0.2}, "upnl": {"SOL": -400.0}, "open_orders": [
                {"coin": "BTC", "oid": 61, "side": "A", "limitPx": "101000", "sz": "bad", "reduceOnly": True},
                {"coin": "ETH", "oid": 62, "side": "A", "limitPx": "2600", "sz": "0.05", "reduceOnly": True},
                {"coin": "SOL", "oid": 63, "side": "?", "limitPx": "150", "sz": "1", "reduceOnly": True}]},
            cycle={"foreign_coins": ["DOGE"], "pair_groups": [
                "BTC/SOL", {"BTC": 0.1, "SOL": -0.1, "DOGE": 0.1, "HYPE": 0.0}, {"SOL": -0.1, "WLFI": 0.1}, {"ETH": 0.1, "DOGE": -0.1}]},
            venue={"cancel": ["raise"]},
        ),
        ('"derisk_mode": "flatten"', '"cancel_failed_coins": ["BTC", "ETH", "SOL"]'),
    ),
    "volume_ranks_the_legs": (
        _spec(
            depth=None, limits={"min_entry_top5_depth_usd": 0.0, "min_entry_depth_order_mult": 0.0}, targets={**_TWO_PAIRS, "DOGE": 0.05},
            cycle={"asset_ctxs": {"BTC": {"dayNtlVlm": "9e9"}, "SOL": {"day_ntl_vlm": 2e8}, "ETH": {"dayNtlVlm": "bad"}, "HYPE": {"dayNtlVlm": "nan"}}},
        ),
        ('"first_leg_coins": ["HYPE", "SOL"]',),
    ),
    "cooldown_file_with_junk": (
        _spec(cycle={"own_cooldowns": True}, files={"own_cooldowns.json": {"SOL": T0_MS + 60_000, "ETH": T0_MS - 1, "BAD": "x"}}),
        ('"coin_stop_loss_cooldown_coins": ["SOL"]', '"own_cooldowns.json"'),
    ),
    "orphan_loses_its_stopped_partner": (
        _spec(
            targets={"ETH": 0.1, "HYPE": -0.1, "SOL": -0.1}, account={"positions": {"WLFI": 6_000.0, "SOL": -6.0}, "upnl": {"SOL": -400.0}},
            cycle={"book_tops": {"WLFI": [0.149, None, 0]}, "orphan_target_weights": {"WLFI": 0.1, "SOL": -0.1},
                   "pair_groups": [{"WLFI": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}]},
        ),
        ('"coin_stop_loss_triggered": ["SOL"]', '"orphan_unwind_count": 1'),
    ),
    "derisk_switched_off": (
        _spec(
            account={"equity_usd": 9_000.0, "positions": {"BTC": 0.008, "WLFI": 6_000.0}}, limits={"derisk_on_kill_switch": False},
            cycle={"book_tops": {"WLFI": [0.149, None, 0]}},
        ),
        ('"derisk_mode": "none"', '"orphan_unwind_count": 0', '"orders": []'),
    ),
    # ---- the leg reconciliation on its own
    "legs_already_hedged": (_spec(kind="reconcile", account={"positions": _HELD}), ('"status": "hedged"',)),
    "legs_not_paired": (
        _spec(kind="reconcile", targets={"BTC": 0.1}, reconcile={"enable_beta_hedge_fallback": False}),
        ('"status": "not_paired"', '"calls": [["reconcile"]]'),
    ),
    "leg_chased_in_slices": (
        _spec(kind="reconcile", account={"positions": {"BTC": 0.008}}, limits={"max_child_usd": 600.0}),
        ('"action": "chase_ioc"', '"status": "chased_ioc"'),
    ),
    "leg_chase_partial_then_unwind": (
        _spec(kind="reconcile", account={"positions": {"BTC": 0.008}}, venue={"ioc": [["part", 0.3], "fill"]}),
        ('"action": "chase_ioc"', '"action": "unwind_ioc"'),
    ),
    "leg_wait_then_fills": (
        _spec(kind="reconcile", account={"positions": {"BTC": 0.008}, "open_orders": [
            {"coin": "SOL", "oid": 41, "side": "A", "limitPx": "150.03", "sz": "10", "reduceOnly": False}]},
              venue={"cancel": ["race"]}),
        ('["sleep", 2.0]', '"cancel_all_open_orders"'),
    ),
    "leg_fills_but_its_cancel_is_ignored": (
        _spec(kind="reconcile", reconcile={"leg_chase_timeout_s": 0.0}, account={"positions": {"BTC": 0.008}, "open_orders": [
            {"coin": "SOL", "oid": 42, "side": "A", "limitPx": "150.03", "sz": "10", "reduceOnly": False}]},
              venue={"cancel": ["noop"], "pending": [[1, "SOL", -5.33]]}),
        ('"status": "cancel_unconfirmed"',),
    ),
    "leg_reply_lags_account": (
        _spec(kind="reconcile", account={"positions": {"BTC": 0.008}}, limits={"max_child_usd": 600.0}, venue={"ioc_default": "lag"}),
        ('"action": "chase_ioc"',),
    ),
    "wide_book_unwinds_passively": (
        _spec(kind="reconcile", account={"positions": {"BTC": 0.008}}, book={"BTC": [99_800.0, 100_200.0, 0], "SOL": [149.0, 151.0, 0]},
              reconcile={"allow_entry_orders": False}),
        ('"action": "unwind_alo"', '"status": "unwound_alo"'),
    ),
    "unfilled_unwind_leaves_passive_order": (
        _spec(kind="reconcile", account={"positions": {"BTC": 0.008}}, reconcile={"allow_entry_orders": False, "force_residual_unwind": True},
              venue={"ioc_default": "nomatch", "alo_default": "rest"}),
        ('"action": "unwind_alo_after_unfilled_ioc"',),
    ),
    "beta_hedge_fallback": (
        _spec(kind="reconcile", targets={"DOGE": 0.1, "SOL": -0.1}, account={"positions": {"DOGE": 5_000.0}},
              book={"SOL": [147.0, 153.0, 0], "DOGE": [0.196, 0.204, 0]}, limits={"max_child_usd": 600.0}, venue={"alo_default": "rest"}),
        ('"action": "fallback_hedge_ioc"', '"set_leverage"', '"status": "hedged_fallback_ioc"'),
    ),
    "beta_hedge_fails_restores_unwind": (
        _spec(kind="reconcile", targets={"DOGE": 0.1, "SOL": -0.1}, account={"positions": {"DOGE": 5_000.0}},
              book={"SOL": [147.0, 153.0, 0], "DOGE": [0.196, 0.204, 0]}, venue={"alo_default": "rest", "ioc_default": "nomatch"}),
        ('"action": "cancel_unwind_alo"', '"action": "restore_unwind_alo"'),
    ),
    "balanced_pair_kept_while_other_is_chased": (
        _spec(
            kind="reconcile", targets=_TWO_PAIRS, account={"positions": {"BTC": 0.01, "SOL": -6.667, "ETH": 0.4}, "open_orders": [
                {"coin": "SOL", "oid": 51, "side": "A", "limitPx": "150.2", "sz": "1", "reduceOnly": False},
                {"coin": "HYPE", "oid": 52, "side": "A", "limitPx": "40.2", "sz": "25", "reduceOnly": False}]},
            reconcile={"pair_groups": [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}], "leg_chase_timeout_s": 0.0},
        ),
        ('"action": "chase_ioc"', '"coin": "HYPE"'),
    ),
    "zero_quotes_are_ignored": (
        _spec(kind="reconcile", targets={"ETH": 0.08, "SOL": -0.08}, account={"positions": {"ETH": 0.32, "DOGE": 3_000.0}},
              book={"SOL": [0.0, 0.0, 0], "BTC": [0.0, 0.0, 0]}, venue={"ioc": ["nomatch"]}, reconcile={"foreign_coins": ["DOGE"]}),
        ('"action": "unwind_ioc"', '"action": "fallback_hedge_ioc"'),
    ),
    "no_pair_is_kept_twice": (
        _spec(
            kind="reconcile", targets=_TWO_PAIRS, account={"with_notional": False, "positions": {"BTC": 0.01, "SOL": -6.667, "ETH": 0.4}},
            reconcile={"foreign_coins": ["DOGE"], "pair_groups": [
                "BTC/SOL", {"BTC": 0.1, "SOL": -0.1}, {"SOL": -0.1, "ETH": 0.1}, {"ETH": 0.1, "DOGE": -0.1}, {"HYPE": -0.1, "BTC": 0.0}]},
        ),
        ('"action": "chase_ioc"',),
    ),
}

# Seeds of ``random_spec``: the first group reaches executor lines the hand-written scenarios miss, the second one
# notices small edits that nothing else in this file noticed (fill threshold, stale first-leg ids, dropped-leg sets).
RANDOM_SEEDS: tuple[int, ...] = (
    443, 463, 699, 711, 767, 924, 968, 1143, 1915, 1972, 2105, 2289, 2545, 2693, 3132, 4098, 4281, 4692, 4737, 5007, 5065, 5576, 5608,
    259, 315, 733, 833, 1059, 1315,
)


def all_scenarios() -> dict[str, Spec]:
    return {**{name: spec for name, (spec, _) in SCENARIOS.items()}, **{f"random_{seed:05d}": random_spec(seed) for seed in RANDOM_SEEDS}}
