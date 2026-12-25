import { render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { EntryHaltNotice } from "../components/EntryHaltNotice";
import { breakerScope, entryHaltReason, fundHalted, onlyTestnetHalted } from "../fundBreaker";
import { LangProvider } from "../i18n";
import type { OverviewPayload } from "../types";

afterEach(() => localStorage.removeItem("hl_desk_lang"));

const payload = (doc: object) => doc as unknown as OverviewPayload;
const testnet = { tripped: true, severity: "halted", reasons: [{ code: "drawdown_kill_switch" }], fund: { tripped: false, reasons: [] } };
const market = { tripped: true, severity: "degraded", reasons: [], fund: { tripped: true, reasons: [{ code: "h6_critical_stress" }] } };

function show(data: OverviewPayload, lang: string, strategyId?: string) {
  localStorage.setItem("hl_desk_lang", lang);
  return render(
    <LangProvider>
      <EntryHaltNotice data={data} strategyId={strategyId} />
    </LangProvider>,
  );
}

it("tells a Testnet halt from a halt of the fund and the books", () => {
  expect([fundHalted(payload({ circuit_breaker: testnet })), onlyTestnetHalted(payload({ circuit_breaker: testnet }))]).toEqual([false, true]);
  expect([fundHalted(payload({ circuit_breaker: market })), onlyTestnetHalted(payload({ circuit_breaker: market }))]).toEqual([true, false]);
  expect(breakerScope(testnet).ru).toContain("Остановлен только тестовый счёт");
  expect(breakerScope(market).ru).toContain("книги стратегий и Testnet не открывают новых позиций");
  // An older backend has one state for everyone.
  expect(fundHalted(payload({ circuit_breaker: { tripped: true, severity: "degraded" } }))).toBe(true);
  expect(fundHalted(null) || onlyTestnetHalted(null)).toBe(false);
});

it("explains above the catalog why the books open nothing, and stays silent for Testnet trouble", () => {
  show(payload({ circuit_breaker: market }), "ru");
  expect(screen.getByTestId("entry-halt")).toHaveTextContent("Стоп-кран: новые позиции не открываются.");
  expect(screen.getByTestId("entry-halt")).toHaveTextContent("Причина: Кратковременный стресс стакана / оракула (H6)");
  expect(entryHaltReason(payload({ circuit_breaker: testnet }))).toBeNull();
});

it("shows on a strategy page what that book recorded itself", () => {
  const data = payload({
    circuit_breaker: { tripped: false, severity: "ok" },
    cex_dex_paper: { entry_halt: { reason: "nav_guard_triggered,operator", since_ms: 1 } },
    hip3_paper: {},
  });
  show(data, "en", "cex_dex_paper");
  expect(screen.getByTestId("entry-halt")).toHaveTextContent("Reason: Autopilot NAV Guard triggered; operator");
  expect(entryHaltReason(data, "hip3_paper")).toBeNull();
  expect(entryHaltReason(data, "unknown")).toBeNull();
});

it.each([
  ["spot_perp", "spot_perp_paper"],
  ["cross_dex", "cross_dex_paper"],
  ["metamodel", "paper"],
])("finds the state of the %s page under its /overview key", (pageId, key) => {
  show(payload({ [key]: { entry_halt: { reason: "nav_guard_triggered", since_ms: 1 } } }), "en", pageId);
  expect(screen.getByTestId("entry-halt")).toHaveTextContent("Reason: Autopilot NAV Guard triggered");
});
