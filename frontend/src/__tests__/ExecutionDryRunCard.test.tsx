import { render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { ExecutionDryRunCard } from "../components/ExecutionDryRunCard";
import { LangProvider } from "../i18n";
import type { ExecutionDryRun } from "../types";

afterEach(() => localStorage.removeItem("hl_desk_lang"));

const none = { hits: 0, n: 0, share_pct: null, interval_95_pct: null };
const run: ExecutionDryRun = {
  last_tick_ms: Date.UTC(2026, 11, 25, 9, 21),
  halted: false,
  halt_reason: "",
  open_pairs: 1,
  sessions: 4,
  pairs_opened: 2,
  pairs_closed: 1,
  both_legs_maker: { hits: 1, n: 4, share_pct: 25, interval_95_pct: [4.6, 69.9] },
  opens_missed: { hits: 1, n: 3, share_pct: 33.3, interval_95_pct: [6.1, 79.2] },
  maker_share_by_venue: {
    hyperliquid: { hits: 3, n: 4, share_pct: 75, interval_95_pct: [30.1, 95.4] },
    bybit: { hits: 1, n: 4, share_pct: 25, interval_95_pct: [4.6, 69.9] },
  },
  mean_cost_bps: 8,
  mean_paper_cost_bps: 5,
  mean_cost_minus_paper_bps: 3,
};

function show(value: ExecutionDryRun | null, lang = "en") {
  localStorage.setItem("hl_desk_lang", lang);
  return render(<LangProvider><ExecutionDryRunCard run={value} /></LangProvider>);
}

it("shows maker share, missed entries, cost against paper and pair counts", () => {
  show(run);
  const card = within(screen.getByTestId("execution-dry-run"));
  expect(card.getByText("25%", { selector: "b" })).toBeInTheDocument();
  expect(card.getByText(/^1 of 4,/)).toHaveTextContent("1 of 4, likely 5%–70%");
  expect(card.getByText("33%", { selector: "b" })).toBeInTheDocument();
  expect(card.getByText("8 bps", { selector: "b" })).toBeInTheDocument();
  expect(card.getByText("+3 bps")).toHaveClass("neg");
  expect(card.getByText("2", { selector: "b" })).toBeInTheDocument();
  expect(card.getByText(/4 checks out of the 40 needed/)).toBeInTheDocument();
  expect(card.getByText(/No orders are sent/)).toBeInTheDocument();
});

it("says that nothing has been checked yet instead of showing zeros", () => {
  show({ ...run, sessions: 0, pairs_opened: 0, both_legs_maker: none, opens_missed: none, mean_cost_bps: null });
  expect(screen.getByText(/No checks yet/)).toBeInTheDocument();
  expect(screen.queryByText("0%")).toBeNull();
});

it("explains a stop in words, in Russian too", () => {
  show({ ...run, halted: true, halt_reason: "unhedged_leg" }, "ru");
  expect(screen.getByText("Проверка остановлена")).toBeInTheDocument();
  expect(screen.getByText(/одна нога осталась без хеджа/)).toBeInTheDocument();
  expect(screen.getByText(/^1 из 4,/)).toHaveTextContent("1 из 4, вероятно 5%–70%");
});

it("drops the small-sample warning once there are enough checks", () => {
  show({ ...run, sessions: 40 });
  expect(screen.queryByText(/Too little data/)).toBeNull();
});

it("renders nothing for a strategy without a dry run", () => {
  show(null);
  expect(screen.queryByTestId("execution-dry-run")).toBeNull();
});
