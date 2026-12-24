import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FundWikiWorkspace } from "../components/FundWikiWorkspace";
import { BLUEPRINT_EDGES, BLUEPRINT_NODES } from "../fundGuideData";
import policy from "../fundPolicy.json";
import { fundTickHours, liveScenario, policyStartWeights, share, TIER0, weightsUnder, xsWeight } from "../fundWikiModel";
import { LangProvider } from "../i18n";
import { pathToRoute, routeToPath } from "../routes";
import type { OverviewPayload } from "../types";

function renderWiki(data: OverviewPayload | null = null, onNavigate = vi.fn()) {
  return {
    onNavigate,
    ...render(
      <LangProvider>
        <FundWikiWorkspace data={data} onNavigate={onNavigate} />
      </LangProvider>,
    ),
  };
}

const sleeve = (name: string, actual: number, target = actual) => ({
  name,
  actual_weight_pct: actual,
  target_weight_pct: target,
});

const NOW_MS = Date.UTC(2026, 11, 22, 17, 39);
const TICK_MS = Date.UTC(2026, 11, 22, 16, 40);

/** A risk check made a minute ago for the current fund tick. */
const riskWatch = (mode: string, over: Record<string, unknown> = {}) => ({
  ts_ms: NOW_MS - 60_000,
  base_tick_ms: TICK_MS,
  estimated_net_usd: 251_200,
  budget: { mode, day_utc: Math.floor(NOW_MS / 86_400_000), daily_pnl_usd: -34 },
  next_loss_buffer_usd: 1390.74,
  reserve_guard: { blocked: false },
  ...over,
});

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW_MS });
});
afterEach(() => {
  vi.useRealTimers();
});

function livePayload(overrides: Record<string, unknown> = {}): OverviewPayload {
  return {
    generated_at_utc: "2026-12-22 17:38 UTC",
    autopilot: {
      last_tick_ms: TICK_MS,
      net_equity_usd: 251_234,
      observed_at_utc: "2026-12-22 16:40 UTC",
      sleeves: [
        sleeve("hyperevm_yield_stack", 40),
        sleeve("xs_funding_shock_paper", 5.7, 5.5),
        sleeve("xs_clv_pressure_paper", 13.1),
        sleeve("cex_dex_paper", 10.8),
        sleeve("micro_alpha_paper", 8.7),
        sleeve("stat_arb_paper", 0),
        sleeve("tier0_lending_reserve", 21.7),
      ],
      risk_telemetry: { evidence_allocation: { portfolio_allocator: policy.policy_id } },
    },
    autopilot_watch: riskWatch("normal"),
    circuit_breaker: { tripped: false, severity: "ok" },
    worker_status: {
      heartbeat_utc: "2026-12-22 17:38:18 UTC",
      jobs: [{ name: "autopilot_allocator", cron_expr: "40 * * * *" }],
    },
    ...overrides,
  } as unknown as OverviewPayload;
}

describe("FundWikiWorkspace", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("maps /wiki and aliases to the wiki workspace", () => {
    expect(routeToPath({ workspace: "wiki" })).toBe("/wiki");
    for (const path of ["/wiki", "/guide", "/how-it-works", "/help", "/ops/wiki"]) {
      expect(pathToRoute(path)).toEqual({ workspace: "wiki" });
    }
  });

  it("invents no live values without data and says the weights are the policy's", () => {
    renderWiki(null);
    expect(screen.getByText("How the fund works")).toBeInTheDocument();
    expect(screen.getByText(policy.policy_label)).toBeInTheDocument();
    expect(screen.queryByText(/\$250/)).not.toBeInTheDocument();
    expect(screen.getByTestId("fw-capital-source")).toHaveTextContent("No live data yet");
    expect(screen.queryByText("now")).not.toBeInTheDocument();
  });

  it("shows live shares, the limit usage and the fund's own schedule", () => {
    const { onNavigate } = renderWiki(livePayload());
    const table = screen.getByTestId("fw-capital-table");
    const row = within(table).getByRole("button", { name: /Funding-Shock/ }).closest("tr")!;
    expect(row).toHaveTextContent("5.7%");
    expect(row).toHaveTextContent("5.5%");
    expect(within(table).queryByText(/stat arb/i)).not.toBeInTheDocument();
    expect(screen.getByText(`18.8% of ${share(policy.limits.xs_cap)} allowed`)).toBeInTheDocument();
    expect(screen.getByText("every hour")).toBeInTheDocument();
    expect(screen.queryByRole("status")).not.toBeInTheDocument();

    fireEvent.click(within(row).getByRole("button"));
    expect(onNavigate).toHaveBeenCalledWith("strategies", "strategy:xs_funding_shock_paper");
  });

  it("warns when the fund runs another policy than the page describes", () => {
    const data = livePayload();
    data.autopilot!.risk_telemetry!.evidence_allocation = { portfolio_allocator: "v6_next" };
    renderWiki(data);
    expect(screen.getByRole("status")).toHaveTextContent("v6_next");
  });

  it("reads the worker heartbeat instead of always reporting a stale watch", () => {
    renderWiki(livePayload());
    expect(screen.getByTestId("fw-node-paper_risk_watch")).toHaveTextContent("running");
  });

  it("opens block details, follows links between blocks and deep-links to the desk", () => {
    const { onNavigate } = renderWiki(null);
    fireEvent.click(screen.getByTestId("fw-node-circuit_breaker"));
    const inspector = screen.getByTestId("fw-node-inspector");
    expect(within(inspector).getByRole("heading", { name: "Circuit breaker" })).toBeInTheDocument();
    fireEvent.click(within(inspector).getByRole("button", { name: /Open breaker state/ }));
    expect(onNavigate).toHaveBeenCalledWith("system", undefined);

    fireEvent.click(within(inspector).getByRole("button", { name: /Entry checks/ }));
    expect(screen.getByTestId("fw-node-precheck")).toHaveAttribute("aria-pressed", "true");
    expect(
      within(screen.getByTestId("fw-node-inspector")).getByRole("heading", { name: "Entry checks" }),
    ).toBeInTheDocument();
  });

  it("starts the simulator in the live mode and applies the defensive cut to live shares", () => {
    renderWiki(livePayload({ autopilot_watch: riskWatch("freeze") }));
    expect(screen.getByTestId("fw-scenario-freeze")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("fw-scenario-freeze")).toHaveTextContent("now");

    fireEvent.click(screen.getByTestId("fw-scenario-defensive"));
    expect(screen.getByTestId("fw-sim-micro_alpha_paper")).toHaveTextContent("8.7% → 0%");
    expect(screen.getByTestId("fw-sim-xs_clv_pressure_paper")).toHaveTextContent("13.1% → 0%");
    expect(screen.getByTestId("fw-sim-cex_dex_paper")).toHaveTextContent("10.8%No buying");
    expect(screen.getByTestId("fw-sim-tier0_lending_reserve")).toHaveTextContent("22% → 49%");
  });

  it("renders in Russian", () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    renderWiki(livePayload());
    expect(screen.getByText("Как работает фонд")).toBeInTheDocument();
    expect(screen.getByText("каждый час")).toBeInTheDocument();
    expect(screen.getByTestId("fw-scenario-normal")).toHaveTextContent("Обычныйсейчас");
  });
});

describe("fund wiki model", () => {
  it("keeps every share: start weights and the defensive cut both add up to 100%", () => {
    const start = policyStartWeights();
    expect(xsWeight(start)).toBeLessThanOrEqual(policy.limits.xs_cap + 1e-9);
    const sum = (w: Record<string, number>) => Object.values(w).reduce((a, b) => a + b, 0);
    expect(sum(start)).toBeCloseTo(1, 9);
    expect(start[TIER0]).toBeGreaterThanOrEqual(policy.reserve_floor - 1e-9);
    expect(sum(weightsUnder("defensive", start))).toBeCloseTo(1, 9);
    expect(weightsUnder("circuit_breaker", start)).toEqual(start);
  });

  it("ranks the breaker over the loss budget and the budget over the reserve", () => {
    const blocked = { reserve_guard: { blocked: true } };
    const watch = riskWatch("defensive", blocked);
    expect(liveScenario(null)).toBeNull();
    expect(liveScenario(livePayload())).toBe("normal");
    expect(liveScenario(livePayload({ autopilot_watch: watch }))).toBe("defensive");
    expect(
      liveScenario(livePayload({ autopilot_watch: riskWatch("normal", blocked) })),
    ).toBe("reserve_blocked");
    expect(
      liveScenario(livePayload({ autopilot_watch: watch, circuit_breaker: { tripped: true, severity: "degraded" } })),
    ).toBe("circuit_breaker");
  });

  it("does not call a stale risk check the current mode", () => {
    const threeDaysOld = livePayload({ autopilot_watch: riskWatch("normal", { ts_ms: NOW_MS - 3 * 86_400_000 }) });
    expect(liveScenario(threeDaysOld)).toBeNull();
    renderWiki(threeDaysOld);
    expect(screen.getByTestId("fw-scenario-normal")).not.toHaveTextContent("now");
    expect(screen.getByTestId("fund-wiki-workspace")).not.toHaveTextContent("$1 391");
  });

  it("says that the breaker stops the demo books and that Testnet trouble stops Testnet only", () => {
    expect(BLUEPRINT_EDGES.some((e) => e.from === "circuit_breaker" && e.to === "child_books")).toBe(true);
    const breaker = BLUEPRINT_NODES.find((n) => n.id === "circuit_breaker")!;
    expect(breaker.summary.en).toContain("the demo books of the strategies");
    expect(breaker.summary.en).toContain("Trouble on the Testnet account stops Testnet only");
    const testnetOnly = { tripped: true, severity: "halted", fund: { tripped: false, reasons: [] } };
    expect(liveScenario(livePayload({ circuit_breaker: testnetOnly }))).toBe("normal");
    renderWiki(livePayload({ circuit_breaker: testnetOnly }));
    expect(screen.getByTestId("fw-node-circuit_breaker")).toHaveTextContent("Testnet only");
  });

  it("reads the tick interval from cron", () => {
    const withCron = (cron_expr: string) =>
      livePayload({ worker_status: { jobs: [{ name: "autopilot_allocator", cron_expr }] } });
    expect(fundTickHours(withCron("40 * * * *"))).toBe(1);
    expect(fundTickHours(withCron("40 */4 * * *"))).toBe(4);
    expect(fundTickHours(withCron("40 3 * * *"))).toBeNull();
    expect(fundTickHours(null)).toBeNull();
  });

  it("links only existing blocks and leaves none unconnected", () => {
    const ids = new Set(BLUEPRINT_NODES.map((n) => n.id));
    const linked = new Set(BLUEPRINT_EDGES.flatMap((e) => [e.from, e.to]));
    expect([...linked].filter((id) => !ids.has(id))).toEqual([]);
    expect([...ids].filter((id) => !linked.has(id))).toEqual([]);
  });
});
