import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import {
  buildDeskNotices,
  isHardCircuitBreakerHalt,
  isStressAlreadyCleared,
  NotificationCenter,
} from "../components/NotificationCenter";
import { LangProvider } from "../i18n";
import type { OverviewPayload } from "../types";

const BASE_SHA = "a6950e45f1f9d394c3693e8a10bedcee042b7411";

function makeMinimalOverview(overrides: Partial<OverviewPayload> = {}): OverviewPayload {
  return {
    generated_at_utc: "2026-12-03 16:24 UTC",
    build_info: {
      service: "hl-backend",
      sha: BASE_SHA,
      built_at: "2026-12-03T15:44:51Z",
    },
    worker_status: {
      service: "hl-worker",
      build_sha: BASE_SHA,
      started_at_utc: "2026-12-03 15:51 UTC",
      heartbeat_utc: "2026-12-03 16:23:15 UTC",
      telegram_enabled: true,
      testnet_execution_enabled: true,
      jobs: [
        {
          name: "onchain_events",
          description: "H2/H4/H5/H6 scanner",
          cron_expr: "*/15 * * * *",
          readonly: true,
          enabled: true,
          status_reason: "active",
          state: "ok",
          last_started_at_utc: "2026-12-03 16:15:00 UTC",
          last_finished_at_utc: "2026-12-03 16:15:23 UTC",
          last_exit_code: 0,
          last_duration_s: 23.0,
          runs_ok: 100,
          runs_failed: 0,
          next_run_utc: "2026-12-03 16:30 UTC",
        },
      ],
    },
    artifact_freshness: {},
    paper: null,
    paper_ticks: [],
    paper_positions: [],
    onchain_events: {
      observed_at_utc: "2026-12-03 16:15 UTC",
      hlp_tvl_usd: 150_000_000,
      any_alert: false,
      active_alert_keys: [],
      h6_events: [],
    },
    circuit_breaker: {
      tripped: false,
      severity: "ok",
      manual_ack_required: false,
      reasons: [],
      evaluated_at_utc: "2026-12-03 16:24 UTC",
    },
    reconciliation: {
      ok: true,
      breaches: [],
      observed_at_utc: "2026-12-03 16:24 UTC",
    },
    ...overrides,
  };
}

function mockOverviewFetch(overview: OverviewPayload) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/api/v1/overview")) {
      return new Response(JSON.stringify(overview), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (url.includes("/build-info.json")) {
      return new Response(
        JSON.stringify({ service: "hl-frontend", sha: BASE_SHA, built_at: "2026-12-03T15:44:51Z" }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url.includes("/api/v1/analytics")) {
      return new Response(JSON.stringify({ generated_at_utc: overview.generated_at_utc }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(JSON.stringify({}), { status: 200, headers: { "Content-Type": "application/json" } });
  });
}

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("NotificationCenter", () => {
  it("keeps DEGRADED H6 cooldown out of the blocking red banner and shows auto-recovery details in the top-right popover (RU)", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    const now = Date.now();
    const trippedAt = now - 52 * 60_000;
    const evalAt = now - 60_000;
    const cooldownUntil = now + 15 * 60_000;
    const nowIso = new Date(now).toISOString();

    const overview = makeMinimalOverview({
      generated_at_utc: nowIso,
      worker_status: {
        service: "hl-worker",
        build_sha: BASE_SHA,
        started_at_utc: new Date(now - 3600_000).toISOString(),
        heartbeat_utc: new Date(now - 30_000).toISOString(),
        telegram_enabled: true,
        testnet_execution_enabled: true,
        jobs: [],
      },
      circuit_breaker: {
        tripped: true,
        severity: "degraded",
        manual_ack_required: false,
        reasons: [
          {
            source: "onchain_events",
            code: "h6_critical_stress",
            detail: "coins=ZEC stress_type=CRASH_BOOK_STRESS",
          },
        ],
        tripped_at_ms: trippedAt,
        evaluated_at_ms: evalAt,
        cooldown_until_ms: cooldownUntil,
        evaluated_at_utc: nowIso,
      },
      onchain_events: {
        observed_at_utc: nowIso,
        hlp_tvl_usd: 150_000_000,
        any_alert: false,
        active_alert_keys: [],
        h6_events: [
          {
            coin: "MEME",
            stress_type: "CROWDED_FUNDING_BASIS",
            alert: true,
          },
        ],
      },
    });
    mockOverviewFetch(overview);

    const user = userEvent.setup();
    render(<App />);

    const trigger = await screen.findByRole("button", { name: /Уведомления \(1\)/i });
    expect(trigger).toHaveClass("notif-trigger-warn");
    // Must NOT render a giant blocking red alert banner for auto-recovering DEGRADED cooldown
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    await user.click(trigger);

    const dialog = screen.getByRole("dialog", { name: "Уведомления системы" });
    expect(within(dialog).getByText("DEGRADED · COOLDOWN")).toBeInTheDocument();
    expect(within(dialog).getByText("Авто-снятие")).toBeInTheDocument();
    expect(within(dialog).getByText("Защитная пауза новых входов")).toBeInTheDocument();
    expect(within(dialog).getByText(/ручных действий не требуется/i)).toBeInTheDocument();
    expect(within(dialog).getByText(/книги стратегий и Testnet не открывают новых позиций/)).toBeInTheDocument();
    expect(within(dialog).getByText(/Стресс уже прошёл/i)).toBeInTheDocument();
    expect(within(dialog).getByText(/~1[56] мин/)).toBeInTheDocument();
    expect(within(dialog).getByText(/h6_critical_stress \(coins=ZEC stress_type=CRASH_BOOK_STRESS\)/)).toBeInTheDocument();

    // Clicking the action button navigates to Market Radar and closes the popover
    await user.click(within(dialog).getByRole("button", { name: "Открыть Сканер рынка →" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Разделы дашборда" });
    expect(within(nav).getByRole("button", { name: /Сканер рынка/ })).toHaveAttribute("aria-current", "page");
  });

  it("retains the top-level emergency alert banner AND red notification item for HALTED (manual_ack_required)", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const overview = makeMinimalOverview({
      circuit_breaker: {
        tripped: true,
        severity: "halted",
        manual_ack_required: true,
        reasons: [
          {
            source: "testnet_risk",
            code: "drawdown_kill_switch",
            detail: "dd=11.20% >= 10.00%",
          },
        ],
        evaluated_at_utc: "2026-12-03 16:24 UTC",
        fund: { tripped: false, reasons: [] },
      },
    });
    mockOverviewFetch(overview);

    const user = userEvent.setup();
    render(<App />);

    const banner = await screen.findByRole("alert");
    expect(banner).toHaveTextContent("Only the Testnet account is stopped");
    expect(banner).toHaveTextContent("Global Circuit Breaker (HALTED):");
    expect(banner).toHaveTextContent("manual operator acknowledgment");
    expect(banner).toHaveTextContent("drawdown_kill_switch (dd=11.20% >= 10.00%)");

    const trigger = screen.getByRole("button", { name: /Notifications \(1\)/i });
    expect(trigger).toHaveClass("notif-trigger-danger");

    await user.click(trigger);
    const dialog = screen.getByRole("dialog", { name: "Desk notifications" });
    expect(within(dialog).getByText("Manual ack required")).toBeInTheDocument();
    expect(within(dialog).getByText("Testnet circuit breaker")).toBeInTheDocument();
    expect(within(dialog).getByText(/clear_circuit_breaker in hl-worker/)).toBeInTheDocument();
  });

  it("renders calm empty state when all systems are healthy and closes on Escape / outside click", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const onNavigate = vi.fn();
    const overview = makeMinimalOverview();

    const user = userEvent.setup();
    render(
      <LangProvider>
        <div>
          <button type="button">Outside target</button>
          <NotificationCenter
            data={overview}
            analyticsError={null}
            feBuild={overview.build_info ?? null}
            shaAligned
            workerState="online"
            onNavigate={onNavigate}
            nowMs={Date.parse("2026-12-03T16:24:00Z")}
          />
        </div>
      </LangProvider>,
    );

    const trigger = screen.getByRole("button", { name: "Notifications (all clear)" });
    await user.click(trigger);

    const dialog = screen.getByRole("dialog", { name: "Desk notifications" });
    expect(within(dialog).getByText("All systems normal")).toBeInTheDocument();

    // Escape closes and returns focus to trigger
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();

    // Reopen and close via outside click
    await user.click(trigger);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Outside target" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("prioritizes danger > warn > info notices, deduplicates recon drift, and handles elapsed cooldown", () => {
    const baseMs = Date.parse("2026-12-03T16:45:00Z");
    const overview = makeMinimalOverview({
      circuit_breaker: {
        tripped: true,
        severity: "degraded",
        manual_ack_required: false,
        reasons: [
          { source: "reconciliation", code: "reconciliation_drift", detail: "pos_drift=$42" },
        ],
        cooldown_until_ms: Date.parse("2026-12-03T16:39:02Z"),
        evaluated_at_ms: Date.parse("2026-12-03T16:38:00Z"),
      },
      reconciliation: {
        ok: false,
        breaches: ["pos_drift=$42"],
      },
      onchain_events: {
        observed_at_utc: "2026-12-03 16:30 UTC",
        hlp_tvl_usd: 150_000_000,
        any_alert: true,
        active_alert_keys: ["H6: MEME", "H2: BTC"],
        h6_events: [],
      },
      worker_status: {
        service: "hl-worker",
        build_sha: BASE_SHA,
        started_at_utc: "2026-12-03 15:51 UTC",
        heartbeat_utc: "2026-12-03 16:00:00 UTC",
        telegram_enabled: true,
        testnet_execution_enabled: true,
        jobs: [
          {
            name: "mm_paper_queue",
            description: "MM queue",
            cron_expr: "*/30 * * * *",
            readonly: true,
            enabled: true,
            status_reason: "active",
            state: "failed",
            last_started_at_utc: null,
            last_finished_at_utc: null,
            last_exit_code: 1,
            last_duration_s: 180,
            runs_ok: 10,
            runs_failed: 1,
            next_run_utc: "2026-12-03 17:00 UTC",
          },
        ],
      },
    });

    const notices = buildDeskNotices({
      data: overview,
      analyticsError: "HTTP 502",
      feBuild: { service: "hl-frontend", sha: "deadbeef1234", built_at: "" },
      shaAligned: false,
      workerState: "stale",
      lang: "en",
      nowMs: baseMs,
    });

    const ids = notices.map((n) => n.id);
    // Reconciliation drift is deduplicated because circuit-breaker already carries reconciliation_drift
    expect(ids).not.toContain("reconciliation-drift");
    expect(ids).toEqual([
      "circuit-breaker",
      "worker-stale",
      "failed-jobs",
      "analytics-error",
      "onchain-alerts",
      "sha-mismatch",
    ]);
    expect(notices[0].recovery).toContain("Cooldown elapsed");
    expect(notices[0].recovery).toContain("once underlying signals normalize");
    expect(notices[4].detail).toContain("H6: MEME · H2: BTC");
  });

  it("keeps elapsed-cooldown recovery conditional on clean signals even when H6 already cleared", () => {
    const baseMs = Date.parse("2026-12-03T16:45:00Z");
    const overview = makeMinimalOverview({
      circuit_breaker: {
        tripped: true,
        severity: "degraded",
        manual_ack_required: false,
        reasons: [
          { source: "onchain_events", code: "h6_critical_stress", detail: "coins=ZEC stress_type=CRASH_BOOK_STRESS" },
        ],
        cooldown_until_ms: Date.parse("2026-12-03T16:39:02Z"),
        evaluated_at_ms: Date.parse("2026-12-03T16:38:00Z"),
      },
      onchain_events: {
        observed_at_utc: "2026-12-03 16:30 UTC",
        hlp_tvl_usd: 150_000_000,
        any_alert: false,
        h6_events: [],
      },
    });
    const notices = buildDeskNotices({
      data: overview,
      analyticsError: null,
      feBuild: overview.build_info ?? null,
      shaAligned: true,
      workerState: "online",
      lang: "en",
      nowMs: baseMs,
    });
    expect(notices[0].recovery).toContain("if underlying signals remain clean");
  });

  it("correctly classifies hard halts and coin-scoped cleared H6 stress", () => {
    expect(isHardCircuitBreakerHalt(null)).toBe(false);
    expect(isHardCircuitBreakerHalt({ tripped: true, severity: "degraded", manual_ack_required: false })).toBe(false);
    expect(isHardCircuitBreakerHalt({ tripped: true, severity: "degraded", manual_ack_required: true })).toBe(true);
    expect(isHardCircuitBreakerHalt({ tripped: true, severity: "halted", manual_ack_required: false })).toBe(true);

    const cbZec = {
      tripped: true,
      severity: "degraded",
      reasons: [{ source: "onchain_events", code: "h6_critical_stress", detail: "coins=ZEC stress_type=CRASH_BOOK_STRESS" }],
      cooldown_until_ms: 1_796_315_942_000,
      evaluated_at_ms: 1_796_312_342_000, // full 60m remaining at eval time
    };
    const withMicroAltOnly = makeMinimalOverview({
      onchain_events: {
        observed_at_utc: "2026-12-03 16:15 UTC",
        hlp_tvl_usd: 150_000_000,
        any_alert: true,
        h6_events: [{ coin: "WCT", stress_type: "ORACLE_DECOUPLING", alert: true }],
      },
    });
    expect(isStressAlreadyCleared(cbZec, withMicroAltOnly)).toBe(true);

    const withZecStillStressed = makeMinimalOverview({
      onchain_events: {
        observed_at_utc: "2026-12-03 16:15 UTC",
        hlp_tvl_usd: 150_000_000,
        any_alert: true,
        h6_events: [{ coin: "ZEC", stress_type: "CRASH_BOOK_STRESS", alert: true }],
      },
    });
    expect(isStressAlreadyCleared(cbZec, withZecStillStressed)).toBe(false);
  });
});
