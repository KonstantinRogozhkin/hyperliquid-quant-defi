"""Unified desk-wide collateral & idle-capital sweep engine (Central Treasury).

Implements Architecture v2.2 Pillar 2 (ADR-002): manages all desk collateral as a single
unified pool instead of 12 siloed per-sleeve cash buffers:

- Computes unified margin requirements separating native HyperCore cross-margin from
  independent-DEX HIP-3 / ``only_isolated`` margin via
  :class:`~hl_quant.domain.instruments.InstrumentRegistry`;
- Reserves a single desk-wide liquidity buffer (``margin_safety_buffer_frac = 0.02``);
- Resolves live Tier-0 lending, HyperEVM Yield Stack, and HLP APRs via
  :func:`~hl_quant.hl_payback.resolve_live_reserve_benchmark_apr`;
- Projects idle-capital weights via
  :func:`~hl_quant.portfolio.projection.project_capped_simplex_weights` while strictly enforcing
  locked HLP floors, the ``<= 5%`` HLP hard cap, the 24h HLP inflow cap, Yield Stack
  liquidity-buffer gating, and sweeping all residual free collateral into Tier-0 lending.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from hl_quant.common.num import as_float
from hl_quant.domain.instruments import InstrumentRegistry, canonicalize_coin
from hl_quant.portfolio.projection import _project_capped_simplex_weights

__all__ = [
    "HARD_MAX_HLP_WEIGHT",
    "CentralTreasuryConfig",
    "MarginBreakdown",
    "TreasuryAllocationPlan",
    "CentralTreasuryEngine",
]

# --------------------------------------------------------------------------- Constants

HARD_MAX_HLP_WEIGHT: float = 0.05


def _is_finite_number(val: object) -> bool:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


def _resolve_live_yield_stack_from_snapshots(
    data_root: Path,
    *,
    min_liq_buffer_pct: float,
) -> tuple[float | None, float | None]:
    """Return ``(best_apr_pct, best_liq_buffer_pct)`` from ``hl_hyperevm_yield_stack/snapshot.json``."""
    roots = [data_root]
    paper_sub = data_root / "paper"
    if paper_sub != data_root:
        roots.append(paper_sub)

    for root in roots:
        snap_path = root / "hl_hyperevm_yield_stack" / "snapshot.json"
        if not snap_path.is_file():
            continue
        try:
            doc = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        strategies = doc.get("strategies")
        if not isinstance(strategies, list):
            continue
        best_apr: float | None = None
        best_liq: float | None = None
        for strat in strategies:
            if not isinstance(strat, dict):
                continue
            if not bool(strat.get("allocatable", False)):
                continue
            apr = as_float(strat.get("net_deposit_apr_pct"), 0.0)
            liq = as_float(strat.get("liq_buffer_pct"), 0.0)
            if apr <= 0.0 or liq < min_liq_buffer_pct:
                continue
            if best_apr is None or apr > best_apr:
                best_apr = apr
                best_liq = liq
        if best_apr is not None:
            return best_apr, best_liq
    return None, None


# --------------------------------------------------------------------------- Contracts


@dataclass(frozen=True, slots=True)
class CentralTreasuryConfig:
    """Configuration for unified desk-wide margin and idle-collateral sweeps."""

    default_cross_leverage: float = 3.0
    hip3_isolated_leverage: float = 2.0
    margin_safety_buffer_frac: float = 0.02
    max_hlp_weight: float = 0.05
    target_hlp_weight: float = 0.03
    max_daily_hlp_inflow_weight: float = 0.015
    hlp_lockup_hours: float = 96.0
    max_yield_stack_weight: float = 0.35
    min_yield_stack_liq_buffer_pct: float = 25.0
    default_tier0_apr_pct: float = 6.80
    default_hlp_apr_pct: float = 12.0


@dataclass(frozen=True, slots=True)
class MarginBreakdown:
    """Unified desk margin breakdown across HyperCore cross-margin and independent HIP-3 DEXes."""

    total_required_margin_usd: float
    cross_margin_usd: float
    hip3_isolated_margin_usd: float
    by_dex_usd: dict[str, float]
    safety_buffer_usd: float
    free_collateral_usd: float


@dataclass(frozen=True, slots=True)
class TreasuryAllocationPlan:
    """Full desk collateral allocation plan across margin, Tier-0 lending, Yield Stack, and HLP."""

    equity_usd: float
    required_margin_usd: float
    free_collateral_usd: float
    tier0_lending_usd: float
    yield_stack_usd: float
    hlp_vault_usd: float
    unswept_cash_usd: float
    unswept_cash_pct: float
    weights: dict[str, float]
    blended_idle_apr_pct: float
    blended_total_apr_pct: float
    hlp_lockup_active: bool
    hlp_daily_inflow_capped: bool
    margin_breakdown: MarginBreakdown
    ts_ms: int


# --------------------------------------------------------------------------- Central Treasury Engine


class CentralTreasuryEngine:
    """Unified collateral pool & capped-simplex idle-capital sweep engine."""

    def __init__(
        self,
        *,
        cfg: CentralTreasuryConfig = CentralTreasuryConfig(),
        registry: InstrumentRegistry | None = None,
    ) -> None:
        self.cfg = cfg
        self.registry = registry if registry is not None else InstrumentRegistry()

    def compute_margin_requirement(
        self,
        net_positions_usd: dict[str, float],
        *,
        equity_usd: float,
    ) -> MarginBreakdown:
        """Compute desk-wide cross-margin + independent-DEX HIP-3 isolated margin + safety buffer."""
        if not _is_finite_number(equity_usd) or float(equity_usd) < 0.0:
            raise ValueError(f"equity_usd must be finite and >= 0, got {equity_usd!r}")
        eq = float(equity_usd)

        cross_lev = float(self.cfg.default_cross_leverage)
        hip3_lev = float(self.cfg.hip3_isolated_leverage)
        if not (math.isfinite(cross_lev) and cross_lev > 0.0):
            raise ValueError(f"default_cross_leverage must be > 0, got {cross_lev!r}")
        if not (math.isfinite(hip3_lev) and hip3_lev > 0.0):
            raise ValueError(f"hip3_isolated_leverage must be > 0, got {hip3_lev!r}")

        # Canonicalize and net identical symbols only (distinct HIP-3 DEX symbols never net)
        canon_positions: dict[str, float] = {}
        for raw_sym, raw_ntl in (net_positions_usd or {}).items():
            if not _is_finite_number(raw_ntl):
                raise ValueError(f"net_positions_usd[{raw_sym!r}] must be finite, got {raw_ntl!r}")
            canon = canonicalize_coin(str(raw_sym))
            if canon:
                canon_positions[canon] = canon_positions.get(canon, 0.0) + float(raw_ntl)

        cross_margin_usd = 0.0
        hip3_isolated_margin_usd = 0.0
        by_dex_usd: dict[str, float] = {}

        for sym, signed_ntl in sorted(canon_positions.items()):
            abs_ntl = abs(signed_ntl)
            if abs_ntl <= 1e-12:
                continue
            spec = self.registry.resolve(sym)
            is_isolated_or_hip3 = (spec.dex is not None) or bool(spec.only_isolated)
            max_lev = float(spec.max_leverage) if spec.max_leverage > 0 else max(cross_lev, hip3_lev)

            if is_isolated_or_hip3:
                eff_lev = min(hip3_lev, max_lev)
                req = abs_ntl / eff_lev
                dex_key = spec.dex if spec.dex is not None else "isolated"
                hip3_isolated_margin_usd += req
                by_dex_usd[dex_key] = by_dex_usd.get(dex_key, 0.0) + req
            else:
                eff_lev = min(cross_lev, max_lev)
                req = abs_ntl / eff_lev
                cross_margin_usd += req
                by_dex_usd["hypercore"] = by_dex_usd.get("hypercore", 0.0) + req

        buf_frac = min(1.0, max(0.0, float(self.cfg.margin_safety_buffer_frac)))
        safety_buffer_usd = buf_frac * eq
        total_required_margin_usd = cross_margin_usd + hip3_isolated_margin_usd + safety_buffer_usd
        free_collateral_usd = max(0.0, eq - total_required_margin_usd)

        return MarginBreakdown(
            total_required_margin_usd=total_required_margin_usd,
            cross_margin_usd=cross_margin_usd,
            hip3_isolated_margin_usd=hip3_isolated_margin_usd,
            by_dex_usd=by_dex_usd,
            safety_buffer_usd=safety_buffer_usd,
            free_collateral_usd=free_collateral_usd,
        )

    def allocate(
        self,
        *,
        equity_usd: float,
        net_positions_usd: dict[str, float],
        current_hlp_usd: float = 0.0,
        hlp_locked_usd: float = 0.0,
        hlp_recent_24h_inflow_usd: float = 0.0,
        tier0_apr_pct: float | None = None,
        yield_stack_apr_pct: float | None = None,
        yield_stack_liq_buffer_pct: float = 35.0,
        hlp_apr_pct: float | None = None,
        data_root: Path | None = None,
        now_ms: int | None = None,
    ) -> TreasuryAllocationPlan:
        """Allocate desk collateral across margin, Tier-0 lending, HyperEVM Yield Stack, and HLP."""
        if not _is_finite_number(equity_usd) or float(equity_usd) <= 0.0:
            raise ValueError(f"equity_usd must be finite and > 0, got {equity_usd!r}")
        if not _is_finite_number(current_hlp_usd) or float(current_hlp_usd) < 0.0:
            raise ValueError(f"current_hlp_usd must be finite and >= 0, got {current_hlp_usd!r}")
        if not _is_finite_number(hlp_locked_usd) or float(hlp_locked_usd) < 0.0:
            raise ValueError(f"hlp_locked_usd must be finite and >= 0, got {hlp_locked_usd!r}")
        if not _is_finite_number(hlp_recent_24h_inflow_usd) or float(hlp_recent_24h_inflow_usd) < 0.0:
            raise ValueError(f"hlp_recent_24h_inflow_usd must be finite and >= 0, got {hlp_recent_24h_inflow_usd!r}")

        eq = float(equity_usd)
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        cfg = self.cfg

        # 1. Compute unified margin requirement & free collateral
        margin = self.compute_margin_requirement(net_positions_usd, equity_usd=eq)

        # 2. Resolve live Tier-0, Yield Stack, and HLP APRs
        eff_tier0_apr = float(cfg.default_tier0_apr_pct)
        eff_hlp_apr = float(cfg.default_hlp_apr_pct)
        eff_ys_apr = 0.0
        eff_ys_liq_buf = max(0.0, as_float(yield_stack_liq_buffer_pct, 0.0))

        if data_root is not None:
            # Imported lazily: ``hl_payback`` pulls the dashboard/tear-sheet stack, and this module sits on
            # ``common.config_loader``'s import path, which every scheduler job loads.
            from hl_quant.hl_payback import resolve_live_reserve_benchmark_apr

            pb_t0, pb_hlp, _ = resolve_live_reserve_benchmark_apr(
                Path(data_root),
                default_tier0_apr_pct=cfg.default_tier0_apr_pct,
                default_hlp_apr_pct=cfg.default_hlp_apr_pct,
            )
            eff_tier0_apr = pb_t0
            eff_hlp_apr = pb_hlp
            if yield_stack_apr_pct is None:
                snap_ys_apr, snap_ys_liq = _resolve_live_yield_stack_from_snapshots(
                    Path(data_root),
                    min_liq_buffer_pct=cfg.min_yield_stack_liq_buffer_pct,
                )
                if snap_ys_apr is not None:
                    eff_ys_apr = snap_ys_apr
                    if snap_ys_liq is not None:
                        eff_ys_liq_buf = snap_ys_liq

        if tier0_apr_pct is not None:
            eff_tier0_apr = max(0.0, as_float(tier0_apr_pct, cfg.default_tier0_apr_pct))
        if hlp_apr_pct is not None:
            eff_hlp_apr = max(0.0, as_float(hlp_apr_pct, cfg.default_hlp_apr_pct))
        if yield_stack_apr_pct is not None:
            eff_ys_apr = max(0.0, as_float(yield_stack_apr_pct, 0.0))

        # 3. Compute HLP constraints (locked floor, hard <= 5% cap, daily inflow cap)
        cur_hlp_usd = max(0.0, float(current_hlp_usd))
        locked_hlp_usd = min(eq, max(0.0, float(hlp_locked_usd)))
        hlp_lockup_active = locked_hlp_usd > 0.0

        cur_hlp_w = min(1.0, cur_hlp_usd / eq)
        hlp_floor_w = min(1.0, locked_hlp_usd / eq)
        hard_hlp_cap_w = min(HARD_MAX_HLP_WEIGHT, max(0.0, float(cfg.max_hlp_weight)))
        target_hlp_w = min(hard_hlp_cap_w, max(0.0, float(cfg.target_hlp_weight)))
        recent_24h_inflow_w = min(1.0, max(0.0, float(hlp_recent_24h_inflow_usd)) / eq)
        rem_daily_inflow_w = max(0.0, max(0.0, float(cfg.max_daily_hlp_inflow_weight)) - recent_24h_inflow_w)
        daily_inflow_cap_w = cur_hlp_w + rem_daily_inflow_w

        req_margin_w = min(1.0, margin.total_required_margin_usd / eq)
        # If locked HLP alone exceeds (1 - required_margin), on-chain HLP lockup cannot be redeemed
        if hlp_floor_w + req_margin_w > 1.0:
            req_margin_w_proj = max(0.0, 1.0 - hlp_floor_w)
            free_w = hlp_floor_w
        else:
            req_margin_w_proj = req_margin_w
            free_w = max(0.0, 1.0 - req_margin_w_proj)

        # Determine HLP cap & desired weight
        if hlp_floor_w >= hard_hlp_cap_w - 1e-12:
            # Locked floor already at or above hard 5% cap -> zero new inflow
            hlp_eff_cap_w = hlp_floor_w
            desired_hlp_w = hlp_floor_w
            hlp_daily_inflow_capped = False
            hlp_fixed = True
        else:
            hlp_eff_cap_w = max(hlp_floor_w, min(hard_hlp_cap_w, daily_inflow_cap_w, free_w))
            if eff_hlp_apr > eff_tier0_apr and free_w > hlp_floor_w:
                uncapped_desired_hlp_w = max(hlp_floor_w, min(target_hlp_w, hard_hlp_cap_w, free_w))
                hlp_daily_inflow_capped = uncapped_desired_hlp_w > daily_inflow_cap_w + 1e-12
                desired_hlp_w = min(uncapped_desired_hlp_w, hlp_eff_cap_w)
            else:
                hlp_daily_inflow_capped = False
                desired_hlp_w = hlp_floor_w
            hlp_fixed = False

        # 4. Yield Stack eligibility gate
        ys_eligible = (
            eff_ys_apr > eff_tier0_apr
            and eff_ys_liq_buf >= float(cfg.min_yield_stack_liq_buffer_pct)
            and float(cfg.max_yield_stack_weight) > 0.0
        )
        rem_after_hlp_w = max(0.0, free_w - desired_hlp_w)
        if ys_eligible and rem_after_hlp_w > 1e-12:
            ys_cap_w = min(max(0.0, float(cfg.max_yield_stack_weight)), rem_after_hlp_w)
            init_ys_w = ys_cap_w
        else:
            ys_cap_w = 0.0
            init_ys_w = 0.0

        # 5. Residual sweeps into Tier-0 lending (unswept_cash stays 0% whenever Tier-0 APR > 0)
        rem_after_ys_w = max(0.0, rem_after_hlp_w - init_ys_w)
        if eff_tier0_apr > 0.0:
            init_tier0_w = rem_after_ys_w
            init_unswept_w = 0.0
            unswept_cap_w = 0.0
        else:
            init_tier0_w = 0.0
            init_unswept_w = rem_after_ys_w
            unswept_cap_w = rem_after_ys_w

        # 6. Project onto capped simplex via proven portfolio.projection._project_capped_simplex_weights
        raw_weights = {
            "required_margin": req_margin_w_proj,
            "tier0_lending_reserve": init_tier0_w,
            "hyperevm_yield_stack": init_ys_w,
            "hlp_savings_reserve": desired_hlp_w,
            "unswept_cash": init_unswept_w,
        }
        caps: dict[str, float] = {
            "hyperevm_yield_stack": ys_cap_w,
            "hlp_savings_reserve": hlp_eff_cap_w,
            "unswept_cash": unswept_cap_w,
        }
        floors: dict[str, float] = {
            "required_margin": req_margin_w_proj,
            "hlp_savings_reserve": hlp_floor_w,
        }
        fixed_keys: set[str] = {"required_margin"}
        if hlp_fixed:
            fixed_keys.add("hlp_savings_reserve")
        if eff_tier0_apr <= 0.0:
            fixed_keys.add("tier0_lending_reserve")

        proj = _project_capped_simplex_weights(
            raw_weights,
            caps=caps,
            floors=floors,
            fixed_keys=fixed_keys,
        )

        # Map canonical autopilot keys back to CentralTreasury bucket keys
        w_req = float(proj.get("required_margin", 0.0))
        w_tier0 = float(proj.get("tier0_lending_reserve", 0.0))
        w_ys = float(proj.get("hyperevm_yield_stack", 0.0))
        w_hlp = float(proj.get("hlp_savings_reserve", 0.0))
        w_unswept = float(proj.get("unswept_cash", 0.0))

        # Preserve exact USD bounds without 1e-4 rounding violations of lockup floor or hard cap
        hlp_vault_usd = w_hlp * eq
        if hlp_lockup_active and hlp_vault_usd < locked_hlp_usd:
            hlp_vault_usd = locked_hlp_usd
        elif not hlp_fixed:
            max_allowed_hlp_usd = min(hard_hlp_cap_w, daily_inflow_cap_w) * eq
            if hlp_vault_usd > max_allowed_hlp_usd:
                hlp_vault_usd = max(locked_hlp_usd, max_allowed_hlp_usd)

        # Allocate remaining free collateral cleanly to Yield Stack, Tier-0, and unswept cash
        avail_free_usd = margin.free_collateral_usd
        if hlp_vault_usd <= avail_free_usd + 1e-9:
            rem_usd = max(0.0, avail_free_usd - hlp_vault_usd)
            yield_stack_usd = min(w_ys * eq, rem_usd) if ys_eligible else 0.0
            rem_usd = max(0.0, rem_usd - yield_stack_usd)
            if eff_tier0_apr > 0.0:
                tier0_lending_usd = rem_usd
                unswept_cash_usd = 0.0
            else:
                tier0_lending_usd = 0.0
                unswept_cash_usd = rem_usd
        else:
            # Extreme lockup squeeze where locked HLP alone exceeds free collateral
            yield_stack_usd = 0.0
            tier0_lending_usd = 0.0
            unswept_cash_usd = 0.0

        # Exact normalized weights matching USD buckets and summing to 1.0
        eff_req_usd_for_weights = max(
            0.0,
            eq - (tier0_lending_usd + yield_stack_usd + hlp_vault_usd + unswept_cash_usd),
        )
        weights = {
            "required_margin": eff_req_usd_for_weights / eq,
            "tier0_lending": tier0_lending_usd / eq,
            "yield_stack": yield_stack_usd / eq,
            "hlp_vault": hlp_vault_usd / eq,
            "unswept_cash": unswept_cash_usd / eq,
        }

        # Guard fallback: ensure non-negative exact sum to 1.0
        _ = (w_req, w_tier0, w_unswept)  # referenced via projection
        unswept_cash_pct = (unswept_cash_usd / eq) * 100.0
        idle_pool_usd = tier0_lending_usd + yield_stack_usd + hlp_vault_usd + unswept_cash_usd
        weighted_apr_usd = (
            tier0_lending_usd * eff_tier0_apr
            + yield_stack_usd * (eff_ys_apr if ys_eligible else 0.0)
            + hlp_vault_usd * eff_hlp_apr
        )
        blended_idle_apr_pct = (weighted_apr_usd / idle_pool_usd) if idle_pool_usd > 1e-9 else 0.0
        blended_total_apr_pct = weighted_apr_usd / eq

        return TreasuryAllocationPlan(
            equity_usd=eq,
            required_margin_usd=margin.total_required_margin_usd,
            free_collateral_usd=margin.free_collateral_usd,
            tier0_lending_usd=tier0_lending_usd,
            yield_stack_usd=yield_stack_usd,
            hlp_vault_usd=hlp_vault_usd,
            unswept_cash_usd=unswept_cash_usd,
            unswept_cash_pct=unswept_cash_pct,
            weights=weights,
            blended_idle_apr_pct=blended_idle_apr_pct,
            blended_total_apr_pct=blended_total_apr_pct,
            hlp_lockup_active=hlp_lockup_active,
            hlp_daily_inflow_capped=hlp_daily_inflow_capped,
            margin_breakdown=margin,
            ts_ms=ts_ms,
        )
