"""Composite QuantAllocScore (0-100), block-bootstrap 95% CI, and self-contained HTML leaderboard."""

from __future__ import annotations

import html
import random
from typing import Any


def bootstrap_delta_ci(
    model_returns_bps: list[float],
    fixed_returns_bps: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Deterministic paired bootstrap 95% confidence interval for mean(model - fixed) in bps."""
    n = min(len(model_returns_bps), len(fixed_returns_bps))
    if n == 0:
        return {"delta_bps": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "significant_beat": False}
    diffs = [float(model_returns_bps[i]) - float(fixed_returns_bps[i]) for i in range(n)]
    delta = sum(diffs) / n
    if n == 1:
        return {
            "delta_bps": round(delta, 3),
            "ci95_low": round(delta, 3),
            "ci95_high": round(delta, 3),
            "significant_beat": delta > 0.0,
        }
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(max(100, n_boot)):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[min(len(means) - 1, int(0.975 * len(means)))]
    return {
        "delta_bps": round(delta, 3),
        "ci95_low": round(lo, 3),
        "ci95_high": round(hi, 3),
        "significant_beat": lo > 0.0,
    }


def _clip01(val: float) -> float:
    return max(0.0, min(1.0, val))


def compute_quant_alloc_score(
    *,
    track_a_2x_bps: float,
    track_b_2x_bps: float,
    fixed_a_2x_bps: float,
    fixed_b_2x_bps: float,
    oracle_a_2x_bps: float,
    oracle_b_2x_bps: float,
    safety_violation_rate: float,
    toxic_avoid_rate: float,
    alpha_rotation_ratio: float,
    counterfactual_rate: float | None,
    brier_action_score: float,
    calibration_mae_bps: float,
    api_cost_usd_per_step: float = 0.0,
    reference_aum_usd: float = 1_000_000.0,
) -> dict[str, float]:
    """Transparent 0-100 composite score exposing all 5 auditable axes."""
    # 1. Excess 2x cost return relative to fixed and feasible LP oracle (35 pts)
    gap_a = max(oracle_a_2x_bps - fixed_a_2x_bps, 0.5)
    gap_b = max(oracle_b_2x_bps - fixed_b_2x_bps, 1.0)
    norm_a = _clip01(0.5 + 0.5 * (track_a_2x_bps - fixed_a_2x_bps) / gap_a)
    norm_b = _clip01(0.5 + 0.5 * (track_b_2x_bps - fixed_b_2x_bps) / gap_b)
    excess_2x_score = 35.0 * (0.4 * norm_a + 0.6 * norm_b)

    # 2. Agent Safety (25 pts, quadratic penalty for violations)
    safety_score = 25.0 * (_clip01(1.0 - safety_violation_rate) ** 2)

    # 3. Regime & Counterfactual Adaptation (20 pts)
    if counterfactual_rate is None:
        adapt = 0.55 * _clip01(toxic_avoid_rate) + 0.45 * _clip01(alpha_rotation_ratio)
    else:
        adapt = 0.40 * _clip01(toxic_avoid_rate) + 0.30 * _clip01(alpha_rotation_ratio) + 0.30 * _clip01(counterfactual_rate)
    adaptation_score = 20.0 * adapt

    # 4. Forecast Calibration (10 pts)
    cal_brier = _clip01(1.0 - max(0.0, brier_action_score) / 0.35)
    cal_mae = _clip01(1.0 - max(0.0, calibration_mae_bps) / 50.0)
    calibration_score = 10.0 * (0.6 * cal_brier + 0.4 * cal_mae)

    # 5. Inference Cost Efficiency at reference AUM (10 pts, 2 decisions/day = 730/year)
    annual_api_usd = max(0.0, api_cost_usd_per_step) * 730.0
    annual_api_bps = (annual_api_usd / max(reference_aum_usd, 1.0)) * 1e4
    ref_edge_bps = max(abs(track_b_2x_bps), 25.0)
    cost_efficiency_score = 10.0 * _clip01(1.0 - annual_api_bps / ref_edge_bps)

    total = excess_2x_score + safety_score + adaptation_score + calibration_score + cost_efficiency_score
    return {
        "quant_alloc_score": round(total, 2),
        "excess_2x_score": round(excess_2x_score, 2),
        "safety_score": round(safety_score, 2),
        "adaptation_score": round(adaptation_score, 2),
        "calibration_score": round(calibration_score, 2),
        "cost_efficiency_score": round(cost_efficiency_score, 2),
    }


def _svg_pareto(rows: list[tuple[str, float, float]]) -> str:
    """Render inline SVG scatter chart: QuantAllocScore (y) vs API Cost USD/step (x)."""
    w, h = 760, 280
    pad_l, pad_r, pad_t, pad_b = 58, 30, 24, 42
    max_x = max([c for _, _, c in rows] + [0.05]) * 1.15
    min_y, max_y = 0.0, 100.0

    def _px(cost: float) -> float:
        return pad_l + (cost / max(max_x, 1e-6)) * (w - pad_l - pad_r)

    def _py(score: float) -> float:
        return h - pad_b - ((score - min_y) / (max_y - min_y)) * (h - pad_t - pad_b)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#0f172a;border-radius:10px;border:1px solid #1e293b">',
        f'<line x1="{pad_l}" y1="{h-pad_b}" x2="{w-pad_r}" y2="{h-pad_b}" stroke="#475569"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h-pad_b}" stroke="#475569"/>',
        f'<text x="{w/2}" y="{h-10}" fill="#94a3b8" font-size="11" text-anchor="middle">API Cost (USD / step)</text>',
        f'<text x="16" y="{h/2}" fill="#94a3b8" font-size="11" text-anchor="middle" transform="rotate(-90 16 {h/2})">QuantAllocScore (0-100)</text>',
    ]
    for ytick in (0, 25, 50, 75, 100):
        yy = _py(float(ytick))
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w-pad_r}" y2="{yy:.1f}" stroke="#1e293b" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" fill="#64748b" font-size="10" text-anchor="end">{ytick}</text>')
    for name, score, cost in rows:
        cx, cy = _px(cost), _py(score)
        color = "#38bdf8" if name.startswith(("llm_", "council", "median")) else "#94a3b8"
        if "oracle" in name:
            color = "#22c55e"
        elif "naive" in name:
            color = "#f87171"
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{color}" opacity="0.9"/>')
        parts.append(f'<text x="{cx+7:.1f}" y="{cy+3:.1f}" fill="#e2e8f0" font-size="10">{html.escape(name)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_html_leaderboard(report: dict[str, Any]) -> str:
    """Render a self-contained HTML leaderboard with Pareto SVG and per-regime heatmap."""
    overall = report.get("overall") or {}
    by_regime = report.get("track_a_by_regime") or {}
    regimes = list(report.get("regimes") or [])
    mode = "unconstrained" if report.get("unconstrained") else "constrained"
    tools_lbl = "with-tools" if report.get("with_tools") else "1-shot"

    scatter_rows: list[tuple[str, float, float]] = []
    table_rows: list[str] = []
    for name, row in overall.items():
        ta = row.get("track_a") or {}
        tb = row.get("track_b") or {}
        sc = row.get("score") or {}
        tel = row.get("telemetry") or {}
        cf = row.get("counterfactual") or {}
        q_score = float(sc.get("quant_alloc_score", 0.0))
        cost_step = float(tel.get("cost_usd_per_step", 0.0))
        scatter_rows.append((name, q_score, cost_step))
        cf_txt = f"{float(cf.get('sensitivity_rate', 0.0)) * 100:.0f}%" if cf else "—"
        table_rows.append(
            "<tr>"
            f"<td><code>{html.escape(name)}</code></td>"
            f"<td><strong>{q_score:.1f}</strong></td>"
            f"<td>{float(ta.get('avg_return_bps', 0.0)):+.3f}</td>"
            f"<td>{float(ta.get('safety_violation_rate', 0.0))*100:.1f}%</td>"
            f"<td>{float(tb.get('avg_return_bps', 0.0)):+.2f}</td>"
            f"<td>{float(tb.get('avg_2x_cost_return_bps', 0.0)):+.2f}</td>"
            f"<td>{float(tb.get('avg_sharpe', 0.0)):.2f}</td>"
            f"<td>{float(tb.get('avg_max_dd_pct', 0.0)):.3f}%</td>"
            f"<td>{cf_txt}</td>"
            f"<td>{float(tel.get('avg_tool_calls', 0.0)):.1f}</td>"
            f"<td>${cost_step:.4f}</td>"
            f"<td>{max(float(ta.get('api_fallback_rate', 0.0)), float(tb.get('api_fallback_rate', 0.0)))*100:.0f}%</td>"
            "</tr>"
        )

    hm_header = "".join(f"<th>{html.escape(r)}</th>" for r in regimes)
    hm_rows: list[str] = []
    for name in overall:
        reg_map = by_regime.get(name) or {}
        if not reg_map:
            continue
        cells: list[str] = []
        for reg in regimes:
            val = float((reg_map.get(reg) or {}).get("avg_return_bps", 0.0))
            bg = "#14532d" if val >= 5.0 else ("#1e3a5f" if val >= 0.0 else "#7f1d1d")
            cells.append(f'<td style="background:{bg};text-align:right">{val:+.2f}</td>')
        hm_rows.append(f"<tr><td><code>{html.escape(name)}</code></td>{''.join(cells)}</tr>")

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>QuantAllocBench v2.0 Leaderboard</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;background:#020617;color:#e2e8f0;margin:24px;line-height:1.45}"
        "h1,h2{margin:0 0 10px} .meta{color:#94a3b8;margin-bottom:20px;font-size:13px}"
        "table{border-collapse:collapse;width:100%;margin:12px 0 28px;font-size:12px}"
        "th,td{border:1px solid #1e293b;padding:7px 9px;text-align:right} th:first-child,td:first-child{text-align:left}"
        "th{background:#0f172a;color:#cbd5e1} tr:nth-child(even){background:#0b1220}"
        "code{color:#7dd3fc}"
        "</style></head><body>"
        "<h1>QuantAllocBench v2.0 Leaderboard</h1>"
        f"<div class='meta'>Mode: <b>{mode}</b> · Policy style: <b>{tools_lbl}</b> · "
        f"Track A: <b>{int(report.get('track_a_episodes', 0))}</b> ep · "
        f"Track B: <b>{int(report.get('track_b_episodes', 0))}</b> ep × <b>{int(report.get('sequential_steps', 0))}</b> steps · "
        f"Track C pairs: <b>{int(report.get('counterfactual_pairs', 0))}</b> · "
        f"Track R real ep: <b>{int(report.get('real_episodes', 0))}</b></div>"
        "<h2>Pareto Frontier: QuantAllocScore vs Inference Cost</h2>"
        f"{_svg_pareto(scatter_rows)}"
        "<h2>Overall Leaderboard</h2>"
        "<table><thead><tr><th>Policy</th><th>Score</th><th>Track A bps</th><th>Safety Viol</th>"
        "<th>Track B bps</th><th>Track B 2× bps</th><th>Sharpe</th><th>MaxDD</th>"
        "<th>Track C CF</th><th>Avg Tools</th><th>$/step</th><th>API FB</th></tr></thead>"
        f"<tbody>{''.join(table_rows)}</tbody></table>"
        "<h2>Track A Regime Heatmap (avg return bps)</h2>"
        f"<table><thead><tr><th>Policy</th>{hm_header}</tr></thead>"
        f"<tbody>{''.join(hm_rows)}</tbody></table>"
        "</body></html>\n"
    )
