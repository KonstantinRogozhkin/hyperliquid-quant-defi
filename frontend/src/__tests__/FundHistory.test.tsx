import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { FundHistory } from "../components/FundHistory";
import { LangProvider } from "../i18n";

it("limits history by calendar days, ignores invalid points and opens analysis", () => {
  const analyze = vi.fn();
  const history = [
    { date: "2026-12-13", equity_usd: 320 },
    { date: "2026-12-07", equity_usd: 310 },
    { date: "2026-12-06", equity_usd: 250 },
    { date: "2026-11-01", equity_usd: 125 },
    { date: "no-date", equity_usd: 120 },
    { date: "2026-12-11", equity_usd: NaN },
  ];
  render(<LangProvider><FundHistory history={history} onAnalyze={analyze} /></LangProvider>);
  const slider = screen.getByRole("slider");
  expect(slider).toHaveAttribute("max", "3");
  fireEvent.click(screen.getByRole("button", { name: /Month|Месяц/ }));
  expect(slider).toHaveAttribute("max", "2");
  fireEvent.click(screen.getByRole("button", { name: /Week|Неделя/ }));
  expect(slider).toHaveAttribute("max", "1");
  fireEvent.change(slider, { target: { value: "0" } });
  expect(slider.getAttribute("aria-valuetext")).toContain("$310");
  fireEvent.click(screen.getByRole("button", { name: /Analyze result|Разобрать результат/ }));
  expect(analyze).toHaveBeenCalledOnce();
});
