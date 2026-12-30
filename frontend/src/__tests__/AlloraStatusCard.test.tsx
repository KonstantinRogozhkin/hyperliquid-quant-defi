import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AlloraStatusCard } from "../components/AlloraStatusCard";
import { LangProvider } from "../i18n";
import type { AlloraStatusPayload } from "../types";

const POPULATED_PAYLOAD: AlloraStatusPayload = {
  available: true,
  status: "ok",
  network: "testnet",
  rest_url: "https://allora-api.testnet.allora.network",
  window_hours: 12,
  queried_at_utc: "2026-12-30T12:00:00Z",
  stale: false,
  local_state_present: true,
  summary: {
    topics_total: 4,
    topics_watched: 4,
    topics_active: 4,
    topics_with_errors: 0,
    confirmed_txs: 144,
    failed_txs: 2,
    confirmed_unique_nonces: 140,
    confirmed_per_hour: 11.7,
  },
  topics: [
    {
      name: "BTC_15M_VOL",
      asset: "BTC",
      topic_id: 79,
      network: "testnet",
      worker_address: "allo1btcworker00001",
      confirmed_txs: 36,
      failed_txs: 0,
      confirmed_unique_nonces: 35,
      confirmed_per_hour: 2.9,
      latest_confirmed_nonce: 90101,
      latest_confirmed_at_utc: "2026-12-30T11:55:00Z",
      truncated: false,
      pred_15m_vol: 0.0038,
      predicted_at_utc: "2026-12-30T11:55:00Z",
      model_r2_oos: 0.34,
      model_qlike_oos: 0.11,
      model_composite_oos: 0.28,
      nonlinear_backend: "lightgbm",
      query_error: null,
    },
    {
      name: "ETH_15M_VOL",
      asset: "ETH",
      topic_id: 80,
      network: "testnet",
      worker_address: "allo1ethworker00001",
      confirmed_txs: 36,
      failed_txs: 1,
      confirmed_unique_nonces: 35,
      confirmed_per_hour: 2.9,
      latest_confirmed_nonce: 90102,
      latest_confirmed_at_utc: "2026-12-30T11:56:00Z",
      truncated: false,
      pred_15m_vol: 0.0052,
      predicted_at_utc: "2026-12-30T11:56:00Z",
      model_r2_oos: 0.27,
      model_qlike_oos: 0.14,
      model_composite_oos: 0.2,
      nonlinear_backend: "lightgbm",
      query_error: null,
    },
    {
      name: "XRP_15M_VOL",
      asset: "XRP",
      topic_id: 81,
      network: "testnet",
      worker_address: "allo1xrpworker00001",
      confirmed_txs: 36,
      failed_txs: 1,
      confirmed_unique_nonces: 35,
      confirmed_per_hour: 2.9,
      latest_confirmed_nonce: 90103,
      latest_confirmed_at_utc: "2026-12-30T11:57:00Z",
      truncated: false,
      pred_15m_vol: 0.0061,
      predicted_at_utc: "2026-12-30T11:57:00Z",
      model_r2_oos: 0.19,
      model_qlike_oos: 0.17,
      model_composite_oos: 0.12,
      nonlinear_backend: "lightgbm",
      query_error: null,
    },
    {
      name: "SOL_15M_VOL",
      asset: "SOL",
      topic_id: 82,
      network: "testnet",
      worker_address: "allo1solworker00001",
      confirmed_txs: 36,
      failed_txs: 0,
      confirmed_unique_nonces: 35,
      confirmed_per_hour: 2.9,
      latest_confirmed_nonce: 90104,
      latest_confirmed_at_utc: "2026-12-30T11:58:00Z",
      truncated: false,
      pred_15m_vol: 0.0074,
      predicted_at_utc: "2026-12-30T11:58:00Z",
      model_r2_oos: 0.22,
      model_qlike_oos: 0.15,
      model_composite_oos: 0.14,
      nonlinear_backend: "lightgbm",
      query_error: null,
    },
  ],
};

function renderWithLang(lang: "en" | "ru" = "en") {
  window.localStorage.setItem("hl_desk_lang", lang);
  return render(
    <LangProvider>
      <AlloraStatusCard />
    </LangProvider>,
  );
}

describe("AlloraStatusCard", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("renders unconfigured state cleanly", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          ...POPULATED_PAYLOAD,
          available: false,
          status: "unconfigured",
        }),
      }),
    );

    renderWithLang("en");
    await waitFor(() => expect(screen.getByText("Not configured")).toBeTruthy());
    expect(screen.getByText(/HL_ALLORA_WATCH_ADDRESSES/)).toBeTruthy();
  });

  it("renders populated 4-topic table and summary KPIs", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => POPULATED_PAYLOAD,
      }),
    );

    renderWithLang("en");
    await waitFor(() => expect(screen.getByText("Online")).toBeTruthy());
    expect(screen.getByText("BTC")).toBeTruthy();
    expect(screen.getByText("ETH")).toBeTruthy();
    expect(screen.getByText("XRP")).toBeTruthy();
    expect(screen.getByText("SOL")).toBeTruthy();
    expect(screen.getByText("79")).toBeTruthy();
    expect(screen.getByText("82")).toBeTruthy();
    expect(screen.getByText("144")).toBeTruthy();
  });

  it("renders degraded stale badge and handles fetch error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          ...POPULATED_PAYLOAD,
          status: "degraded",
          stale: true,
        }),
      }),
    );

    const { unmount } = renderWithLang("en");
    await waitFor(() => expect(screen.getByText("Degraded (stale)")).toBeTruthy());
    unmount();

    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("network down")));
    renderWithLang("en");
    await waitFor(() => expect(screen.getByText("Unavailable")).toBeTruthy());
  });

  it("supports Russian localization toggle", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => POPULATED_PAYLOAD,
      }),
    );

    renderWithLang("ru");
    await waitFor(() => expect(screen.getByText("Онлайн")).toBeTruthy());
    expect(screen.getByText("Воркеры Allora Forge (15m волатильность)")).toBeTruthy();
    expect(screen.getByText("Активные топики")).toBeTruthy();
  });

  it("marks truncated on-chain scans as partial lower-bound counts", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          ...POPULATED_PAYLOAD,
          topics: POPULATED_PAYLOAD.topics.map((topic, idx) =>
            idx === 0 ? { ...topic, truncated: true } : topic,
          ),
        }),
      }),
    );

    renderWithLang("en");
    await waitFor(() => expect(screen.getByText("Partial")).toBeTruthy());
    expect(screen.getByText("partial")).toBeTruthy();
    expect(screen.getByText("144+")).toBeTruthy();
    expect(screen.getByText("11.7+")).toBeTruthy();
    expect(screen.getByText("2.9+")).toBeTruthy();
    expect(screen.getByText("Window 12h (200-tx cap)")).toBeTruthy();
  });
});
