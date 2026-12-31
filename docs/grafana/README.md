# Grafana, Prometheus & Critical Alerting Integration

`hl-backend` exposes a zero-dependency Prometheus text exposition endpoint at:
- Public (via Dokploy Nginx): `https://<your-domain>/api/v1/metrics` (and `/metrics`)
- Internal Docker network: `http://backend:8000/metrics`

## 1. Prometheus / VictoriaMetrics Scrape Config

> Set `HL_METRICS_BEARER_TOKEN` in Dokploy Environment (`docker-compose.dokploy.yml` forwards it to `backend`) to require `Authorization: Bearer <token>` on public `/api/v1/metrics` scrapes.

```yaml
scrape_configs:
  - job_name: "hyperliquid-quant-defi"
    scrape_interval: 60s
    scrape_timeout: 15s
    metrics_path: /api/v1/metrics
    scheme: https
    # authorization:
    #   credentials: "<HL_METRICS_BEARER_TOKEN>"
    static_configs:
      - targets:
          - hl-quant.example.com
```

## 2. Dashboard v2 (`hyperliquid_quant_defi_dashboard.json`)

Regenerate cleanly anytime via:
```bash
.venv/bin/python scripts/ops/build_grafana_dashboard.py
```

The v2 dashboard (`uid: hl-quant-defi-overview`, 8 rows) includes:
1. **Executive Desk & Worker Health** (`hl_worker_up`, heartbeat age, healthy jobs ratio across 16 UTC jobs, failed jobs, Testnet kill-switch, active Bounded NAV Guard status, total open positions, HLP TVL).
2. **All Strategies — Live Leaderboard Table & NAV Comparison** (`hl_strategy_*` unified across `neutral_autopilot`, `spot_perp_hlp`, `cross_dex_v2`, `hip3_split_margin`, `metamodel_5bps`, `testnet_alo_live`, `hlp_benchmark` — Equity, Gross/Net HWM Return %, Net PnL, Funding/Yield, Costs, Live APR %, Positions, Leverage, Max DD %, Share Price + trailing 1Y / 370D crypto/gold benchmarks).
3. **Capital Autopilot & Crisis-Alpha CTA (≤5% Cap)** — sleeve target vs actual vs deadband drift table + multi-horizon TSMOM signals/weights.
4. **HyperCore Spot+Perp (+10% HLP), HIP-3 & Cross-DEX Carry** — blended APR, 10% HLP reserve, net delta %, min perp liq distance, open Spot+Perp table, HIP-3 oracle divergence guardrails.
5. **Live Testnet ALO Execution & Per-Coin Risk** — Equity/HWM, instant stat KPIs (Net PnL, ALO Fill %, Maker %, VW Markout, Min Liq Distance, API req/\$ vol), and per-coin ADL/Liquidation table.
6. **Frontier Yield (Pendle Boros, HyperEVM Chain 999 & HLP)** — HLP vs Composable Loop APR, Boros live fixed-bid APR table, `USDT0` peg discount, `L1Read` max drift.
7. **On-Chain Alpha (H2/H4/H5/H6) & Avellaneda-Stoikov MM** — whale liquidation walls, empirical $\kappa$ & $R^2$, `p50/p99` tick-to-quote latency.
8. **16 UTC Worker Jobs Table & Artifact Freshness**.

## 3. Critical & Warning Alert Rules (58 Rules — Exact Parity)

Two equivalent alert rule formats are provided (19 critical + 39 warning = 58 rules each):
- **Prometheus native rules:** `docs/grafana/prometheus_alerts.yml` (include in `/etc/prometheus/alerts.yml` on `Prometheus 85`).
- **Grafana Unified Alerting provisioning:** `docs/grafana/grafana_alert_rules.yml` (or configured directly in Grafana Alerting UI under folder **Hyperliquid Quant DeFi**).

Critical alerts covered, among others:
- `HLWorkerDown`, `HLWorkerJobFailed`
- `HLTestnetKillSwitchTriggered`, `HLTestnetLiquidationRisk`, `HLTestnetADLRisk`, `HLTestnetDrawdownNearKillSwitch`, `HLTestnetCapitalFloorNear`
- `HLBoundedNavGuardTriggered` (`hl_desk_nav_guard_active > 0`)
- `HLHIP3OracleDivergenceCritical` (`> 30 bps`)
- `HLSpotPerpDeltaOrMarginCritical` (`|Δ| > 2%` or perp liq distance `< 15%`)
- `HLAutopilotRiskLimitBreach` (CTA sleeve `> 6%` or drift `> 6%`)
- `HLFundDrawdownCritical` (the live paper fund is more than `5%` below its peak; its own rule, so a losing book cannot hide it)
- `HLStrategyDrawdownOrApiQuotaCritical` (a strategy with fund money: current drawdown `hl_strategy_current_dd_pct > 5%`, one alert per strategy; or API `> 0.85 req/$`)
- `HLFundCircuitBreakerTripped` (the circuit breaker stops new risk in the fund), `HLMetricsRenderErrors` (sections of `/metrics` fail to build, so other alerts can stay silent)
- `HLDoctorCriticalChecks` (one alert per check, `hl_doctor_check_status{check_id}`)
- `HLYieldStackIssuerDepegCritical` (stablecoin of a Yield Stack issuer below `$0.97`; the fund sells a held lot after a second such reading)

Warning alerts covered, among others:
- `HLArtifactStale` (older than the limit of that artifact, `hl_artifact_sla_minutes`, or missing), `HLDailyArtifactStale` (`mm_calibration` / `settlement_study` > 1620 min, `data_backup` / `uw_feed` > 1800 min, or missing), `HLSettlementStudyDegraded`, `HLTestnetALOFillRateLow`
- `HLUnfundedStrategyDrawdown` (a book the fund holds none of is more than `5%` below its peak), `HLGlobalCircuitBreakerTripped` (Testnet is stopped; the fund has the critical rule), `HLDoctorWarningChecks` (one alert per check)
- `HLTestnetDrawdownWarning`, `HLTestnetOrphanPositions`, `HLTestnetMarkOracleDislocation`, `HLTestnetCoinMarkOracleDislocation`
- `HLTestnetRiskProbeStale`, `HLTestnetAttributionStale`, `HLTestnetExecutorStale` (audit log > 300 min), `HLOnchainEventsStale` (> 45 min)
- `HLMarketDataFeedDown` (live price WebSocket closed or its snapshot older than 5 min, for 10 min)
- `HLYieldStackIssuerPegWeak` (stablecoin of a Yield Stack issuer below `$0.99`, no more buying), `HLYieldStackIssuerPricesStale` (its readings older than an hour)
- `HLJobSourceDegraded` (every run of a job for 6 hours fell back to an empty or default value in the same read: `hl_degradation_streak_seconds{worker_job,module,op}`)
- `HLLiveStopWatchFailing` (the thread that checks the stops of the XS books every 15 seconds fails, or has not finished a pass for 30 minutes)
- `HLAutopilotDefensiveMode` (the fund spent its loss budget and sells its XS and event books), `HLAutopilotDefensiveOverDay` (still so after a day)
- `HLDataDiskSpaceLow` (less than `7 GB` free on the disk of the ledgers; the daily copy stops below `5 GB`)
- `HLWorkerJobSwitchedOff` (a job that was on within the last day is off or gone: a lost environment variable also mutes every other alert about that job)

> **Blind jobs:** a job that gets nothing from its source still exits with `0` and rewrites its artifact. `hl_degradations_total{worker_job,module,op}` counts every such fallback, and `GET /api/v1/scheduler/status` has the same table per job (`degradations`). Before `HLJobSourceDegraded` is loaded, look at `sort_desc(hl_degradation_streak_seconds > 0)` for a week: some sources may be missing all the time, and those want a fix or a silence, not an alert.

> **Order of an update:** the rules use metrics of the same release (`hl_strategy_fund_weight_pct`, `hl_doctor_check_status`, `hl_fund_circuit_breaker_tripped`). Deploy the backend first, then load the rule files.

> **Note on Telegram delivery in Grafana:** Ensure either Grafana's built-in **Contact points** has a Telegram bot token + `chat_id`, or fix `telegram_configs[].chat_id` on external `Alertmanager Telegram` (`http://host.docker.internal:19093`).
