import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { FundWikiWorkspace } from "../components/FundWikiWorkspace";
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

describe("FundWikiWorkspace", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("maps /wiki and aliases to the wiki workspace", () => {
    expect(routeToPath({ workspace: "wiki" })).toBe("/wiki");
    expect(pathToRoute("/wiki")).toEqual({ workspace: "wiki" });
    expect(pathToRoute("/guide")).toEqual({ workspace: "wiki" });
    expect(pathToRoute("/how-it-works")).toEqual({ workspace: "wiki" });
    expect(pathToRoute("/help")).toEqual({ workspace: "wiki" });
    expect(pathToRoute("/ops/wiki")).toEqual({ workspace: "wiki" });
  });

  it("renders gracefully without live data and allows node inspection + deep links", () => {
    const { onNavigate } = renderWiki(null);
    expect(screen.getByTestId("fund-wiki-workspace")).toBeInTheDocument();
    expect(screen.getByText("How the Fund Makes Decisions")).toBeInTheDocument();
    expect(screen.getByText("fixed_v3")).toBeInTheDocument();

    const circuitNode = screen.getByTestId("fw-node-circuit_breaker");
    fireEvent.click(circuitNode);
    const inspector = screen.getByTestId("fw-node-inspector");
    expect(within(inspector).getByText("Circuit Breaker")).toBeInTheDocument();

    fireEvent.click(within(inspector).getByRole("button", { name: /Inspect Breaker State/i }));
    expect(onNavigate).toHaveBeenCalledWith("system", undefined);
  });

  it("switches risk simulator scenarios and shows live telemetry chips when data is provided", () => {
    const liveData = {
      autopilot: { net_equity_usd: 251_234 },
      autopilot_watch: { budget: { mode: "freeze" } },
      circuit_breaker: { severity: "ok" },
      worker_status: { state: "ok", heartbeat_age_s: 12 },
    } as unknown as OverviewPayload;

    renderWiki(liveData);
    expect(screen.getAllByText("FREEZE").length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/\$251[\s\u202F]234/).length).toBeGreaterThanOrEqual(2);

    fireEvent.click(screen.getByTestId("fw-scenario-defensive"));
    const sim = screen.getByTestId("fw-sim-panel");
    expect(within(sim).getByText("Cut to 0% (RISK_ON)")).toBeInTheDocument();
    expect(within(sim).getByText("0% (hard off)")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("fw-scenario-reserve_blocked"));
    expect(within(sim).getByText("uninvested_cash (not Tier-0)")).toBeInTheDocument();
  });

  it("supports Russian localization and lane filtering", () => {
    window.localStorage.setItem("hl_desk_lang", "ru");
    renderWiki(null);
    expect(screen.getByText("Как в фонде принимаются решения")).toBeInTheDocument();
    expect(screen.getByText("Интерактивная архитектура решений")).toBeInTheDocument();

    const realtimeBtn = screen.getByRole("button", { name: /Защита в реальном времени/i });
    fireEvent.click(realtimeBtn);
    expect(realtimeBtn).toHaveAttribute("aria-pressed", "true");
  });
});
