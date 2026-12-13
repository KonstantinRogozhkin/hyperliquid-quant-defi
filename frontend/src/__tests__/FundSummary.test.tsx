import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { FundSummary } from "../components/FundSummary";
import { LangProvider } from "../i18n";

it("keeps an unknown exit cost distinct from a free exit", () => {
  const view = (cost?: number) => (
    <LangProvider>
      <FundSummary fund={{ starting_capital_usd: 100, current_equity_usd: 110, est_exit_cost_usd: cost }} />
    </LangProvider>
  );
  const { rerender } = render(view());
  expect(screen.getAllByText("—")).toHaveLength(2);
  expect(screen.getAllByText("+$10")).toHaveLength(1);
  rerender(view(0));
  expect(screen.getAllByText("+$10")).toHaveLength(2);
});
