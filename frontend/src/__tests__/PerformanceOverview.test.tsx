import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { LangProvider } from "../i18n";
import { PerformanceOverview } from "../components/PerformanceOverview";

it("uses net share prices, anchors return at inception and tracks the high-water mark", () => {
  window.localStorage.setItem("hl_desk_lang", "en");
  const curve = {
    id: "autopilot", name: "Fund", category: "Master", is_benchmark: false,
    dates: ["2026-11-01", "2026-11-02", "2026-11-03"],
    gross_shares: [1, 1, 1], net_shares: [1.8, 2.5, 2], inception_share: 2,
  };
  render(
    <LangProvider>
      <PerformanceOverview rows={[]} curve={curve} onSelect={() => {}} />
    </LangProvider>,
  );
  const chart = screen.getByRole("img", { name: "Return" });
  expect(chart).toHaveTextContent("-10%");
  expect(chart).toHaveTextContent("+25%");
  fireEvent.click(screen.getByRole("button", { name: "Drawdown" }));
  expect(screen.getByRole("img", { name: "Drawdown" })).toHaveTextContent("-20%");
  expect(chart).not.toHaveTextContent("+25%");
});
