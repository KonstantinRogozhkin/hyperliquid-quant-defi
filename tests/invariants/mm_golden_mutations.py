"""Mutations of the recorded ``run_mm_paper_queue_tick`` scenarios (used by ``carry_golden_mutate.py``).

The regular tests inject ``snapshots``; production passes an HTTP client instead. A mutation therefore
often serves the same books through a replayed client (sometimes with failing or malformed answers, or
without ``coins`` so the tick discovers its universe), and rewrites quoting parameters, the previous
summary rows, calibration entries, books and the optional per-coin inputs.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

H = 3_600_000
CALL = "run_mm_paper_queue_tick"
BAD_ANSWERS: list[Any] = [{"status": 500}, {"json": []}, {"json": {"levels": [[], []]}}, {"json": {"levels": [[{"px": "x"}], []]}}, {"raise": True}]
_FLAGS = (
    "HL_MM_TOXIC_EVICTION_ENABLED",
    "HL_MM_FAST_SCRATCH_SEC",
)


def _info_key(body: dict[str, Any]) -> str:
    return json.dumps(body, sort_keys=True)


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _books(kwargs: dict[str, Any]) -> dict[str, Any]:
    snaps = kwargs.get("snapshots")
    return snaps if isinstance(snaps, dict) else {}


def _levels(side: Any) -> list[list[float]]:
    return [lv["__tuple__"] for lv in side if isinstance(lv, dict) and "__tuple__" in lv]


def _mutate_books(kwargs: dict[str, Any], rng: random.Random) -> None:
    for pair in _books(kwargs).values():
        if not (isinstance(pair, dict) and "__tuple__" in pair) or rng.random() < 0.35:
            continue
        shift = rng.choice([1.0, 1.0003, 0.9997, 1.002, 0.998, 1.02, 0.98, 1.6, 0.5])
        widen = rng.choice([0.0, 0.0, 0.0002, 0.001, 0.006])
        bids, asks = pair["__tuple__"]
        for side, sgn in ((bids, -1.0), (asks, 1.0)):
            for lv in _levels(side):
                lv[0] = float(lv[0]) * shift * (1.0 + sgn * widen)
                if rng.random() < 0.2:
                    lv[1] = float(lv[1]) * rng.choice([0.0, 0.1, 8.0])
        if rng.random() < 0.04:
            pair["__tuple__"][rng.randrange(2)] = []


def _mutate_params(kwargs: dict[str, Any], rng: random.Random) -> None:
    params = kwargs.get("params")
    if not (isinstance(params, dict) and "f" in params):
        return
    for k, v in list(params["f"].items()):
        if rng.random() > 0.12:
            continue
        if isinstance(v, bool):
            params["f"][k] = not v
        elif isinstance(v, int):
            params["f"][k] = rng.choice([1, 2, max(1, v * 2), max(1, v // 2)])
        elif isinstance(v, float):
            params["f"][k] = rng.choice([v * 0.5, v * 2.0, abs(v) + 1.0, 0.0])


def _mutate_row(row: dict[str, Any], rng: random.Random, now: int) -> None:
    for k, v in list(row.items()):
        if rng.random() > 0.18:
            continue
        if isinstance(v, bool):
            row[k] = not v
        elif _num(v):
            if k.endswith("_ms"):
                row[k] = now - rng.choice([0, 20_000, 61_000, 300_000, H, 9 * H])
            else:
                row[k] = type(v)(float(v) * rng.choice([-1.0, 0.0, 0.5, 2.0, 10.0]) + rng.choice([0, 0, 1, -3]))
    if rng.random() < 0.25:
        row["inventory_usd"] = rng.choice([0.0, 250.0, -250.0, 1500.0, -1500.0])
    if rng.random() < 0.2:
        row["fills_count"] = rng.choice([0, 3, 12, 60])
        row["adverse_fills_count"] = rng.choice([0, 3, 12, 50])
        for k in ("vw_markout_1s_bps", "vw_markout_60s_bps", "realized_vw_markout_60s_bps"):
            row[k] = rng.choice([-9.0, -2.5, -0.4, 0.6, 3.0])
    if rng.random() < 0.2:
        row["paused"] = True
        row["pause_reason"] = rng.choice(
            ["wide_spread_adverse_pause", "missing_calibration", "toxic_markout", "price_discontinuity_rebase", "adverse_markout_pause"]
        )


def _mutate_files(sc: dict[str, Any], rng: random.Random, now: int) -> None:
    for rel, spec in sc["files"].items():
        if "__text__" not in spec or not rel.endswith(("summary.json", "calibration.json")):
            continue
        try:
            doc = json.loads(spec["__text__"])
        except json.JSONDecodeError:
            continue
        if not isinstance(doc, dict):
            continue
        if rel.endswith("summary.json"):
            if rng.random() < 0.5 and _num(doc.get("observed_at_ms")):
                doc["observed_at_ms"] = now - rng.choice([0, 15_000, 60_000, 900_000, 5 * H])
            if rng.random() < 0.25:
                doc["build_sha"] = "0ldbu1ld"
            rows = doc.get("summaries")
        else:
            rows = doc
        for row in (rows or {}).values() if isinstance(rows, dict) else ():
            if isinstance(row, dict) and rng.random() < 0.7:
                _mutate_row(row, rng, now)
        spec["__text__"] = json.dumps(doc) if rng.random() > 0.02 else "{broken"


def _data_root(sc: dict[str, Any]) -> str:
    raw = sc["args"][0] if sc["args"] else sc["kwargs"].get("data_root")
    rel = raw.get("__path__", "") if isinstance(raw, dict) else ""
    return "" if rel in ("", ".") else rel + "/"


def _add_bus_trades(sc: dict[str, Any], rng: random.Random, now: int) -> None:
    """Recent trades of the market data bus: they feed VPIN and the 60s markout price lookup."""
    trades: dict[str, Any] = {}
    for coin, pair in _books(sc["kwargs"]).items():
        sides = pair.get("__tuple__") if isinstance(pair, dict) else None
        if not sides or not _levels(sides[0]):
            continue
        px = float(_levels(sides[0])[0][0])
        trades[coin] = [
            {
                "time": now - i * 4_000,
                "px": repr(px * (1.0 + 0.0003 * (i % 7 - 3))),
                "sz": repr(rng.choice([0.5, 5.0, 400.0])),
                "side": rng.choice(["A", "B", "B"]),
            }
            for i in range(40)
        ] + [None, {"time": "x", "px": "y"}]
    text = json.dumps({"recent_trades_by_coin": trades}) if rng.random() < 0.9 else "{broken"
    sc["files"][_data_root(sc) + "hl_market_data_bus/snapshot.json"] = {"__text__": text}


def _mutate_optional(kwargs: dict[str, Any], coins: list[str], rng: random.Random, now: int) -> None:
    def per_coin(choices: list[Any]) -> dict[str, Any]:
        return {c: rng.choice(choices) for c in coins}

    mids = {}
    for c, pair in _books(kwargs).items():
        sides = pair.get("__tuple__") if isinstance(pair, dict) else None
        if sides and _levels(sides[0]):
            mids[c] = float(_levels(sides[0])[0][0]) * rng.choice([1.0, 1.0004, 0.9996, 1.004, 0.99])
    options: dict[str, Any] = {
        "cex_mids": mids,
        "liq_cascade_biases": per_coin([0.0, 0.3, -0.3, 0.9, -0.9]),
        "funding_apr_by_coin": per_coin([0.0, 12.0, -40.0, 300.0]),
        "growth_mode_by_coin": per_coin([True, False]),
        "deployer_fee_scale_by_coin": per_coin([0.0, 1.0, 2.0]),
        "h6_stress_biases": per_coin([0.0, 0.5, -0.5]),
        "signed_vpin_by_coin": per_coin([0.0, 0.6, -0.6, "bad"]),
        "btc_dvol": rng.choice([30.0, 65.0, 95.0]),
        "btc_dvol_24h_ratio": rng.choice([0.9, 1.1, 1.5]),
        "quote_refresh_ms": rng.choice([0.0, 500.0, 5000.0, 60_000.0]),
        "strict_adverse_fills": rng.random() < 0.5,
        "max_calibration_age_hours": rng.choice([0.0, 1.0, 48.0]),
        "price_history_by_coin": {
            c: [{"__tuple__": [now - i * 20_000, px * (1.0 + 0.0002 * (i % 5 - 2))]} for i in range(30)] for c, px in mids.items()
        },
    }
    for k, v in options.items():
        if rng.random() < 0.22:
            kwargs[k] = v


def _to_http(kwargs: dict[str, Any], rng: random.Random) -> None:
    """Serve the books through a client like production does; now and then drop ``coins`` (discovery)."""
    books = _books(kwargs)
    if not books:
        return
    answers: dict[str, Any] = {}
    for coin, pair in books.items():
        if rng.random() < 0.08:
            answers[_info_key({"type": "l2Book", "coin": coin})] = rng.choice(BAD_ANSWERS)
            continue
        levels = [[{"px": repr(float(lv[0])), "sz": repr(float(lv[1])), "n": 1} for lv in _levels(side)] for side in pair["__tuple__"]]
        answers[_info_key({"type": "l2Book", "coin": coin})] = {"json": {"coin": coin, "levels": levels}}
    template = next((a["json"]["levels"] for a in answers.values() if isinstance(a.get("json"), dict) and "coin" in a["json"]), None)
    if template is not None:
        for coin in ("xyz:NVDA", "xyz:TSLA", "PENDLE", "ENA", "WIF"):  # DEFAULT_MM_RETARGET_COINS: discovery fallback
            answers.setdefault(_info_key({"type": "l2Book", "coin": coin}), {"json": {"coin": coin, "levels": template}})
    kwargs.setdefault("coins", {"__tuple__": list(books)})
    if rng.random() < 0.35:
        kwargs.pop("coins")
        if rng.random() < 0.4:
            kwargs.pop("params", None)
    kwargs.pop("snapshots")
    kwargs["client"] = {"__http_info__": answers}


def mutate(base: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    sc = copy.deepcopy(base)
    now = int(sc["now_ms"]) + rng.choice([0, 0, 15_000, 65_000, 900_000, H, 7 * H, 50 * H])
    sc["now_ms"] = now
    kwargs = sc["kwargs"]
    kwargs["now_ms"] = now
    _mutate_books(kwargs, rng)
    if rng.random() < 0.6:
        _mutate_params(kwargs, rng)
    if rng.random() < 0.75:
        _mutate_files(sc, rng, now)
    _mutate_optional(kwargs, list(_books(kwargs)), rng, now)
    if rng.random() < 0.35:
        _add_bus_trades(sc, rng, now)
    for flag in _FLAGS:
        if rng.random() < 0.3:
            sc["env"][flag] = "true" if flag.endswith("ENABLED") else rng.choice(["0", "12.0"])
    if rng.random() < 0.5:
        _to_http(kwargs, rng)
    sc.pop("test", None)
    return sc
