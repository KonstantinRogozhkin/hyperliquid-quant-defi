import { ChartBarIcon } from "@phosphor-icons/react/dist/csr/ChartBar";
import { CheckIcon } from "@phosphor-icons/react/dist/csr/Check";
import { CopyIcon } from "@phosphor-icons/react/dist/csr/Copy";
import { CreditCardIcon } from "@phosphor-icons/react/dist/csr/CreditCard";
import { ShieldCheckIcon } from "@phosphor-icons/react/dist/csr/ShieldCheck";
import { WalletIcon } from "@phosphor-icons/react/dist/csr/Wallet";
import { useEffect, useState } from "react";
import { fmtPct, fmtSignedUsd, fmtUsd, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { AuthSessionPayload, LiveAccountPayload, WorkspaceId } from "../types";

type AccountState =
  | { status: "loading" }
  | { status: "error" }
  | { status: "ok"; account: LiveAccountPayload };

export function shortWallet(addr: string): string {
  return addr.length >= 12 ? `${addr.slice(0, 6)}...${addr.slice(-4)}` : addr;
}

export function ruPlural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

/** Smallest distance between mark and liquidation price across open perp positions, in %. */
export function minLiqBufferPct(account: LiveAccountPayload): number | null {
  let min: number | null = null;
  for (const pos of account.positions ?? []) {
    const mark = num(pos.mark_px);
    const liq = num(pos.liquidation_px);
    if (mark === null || liq === null || mark <= 0 || liq <= 0) continue;
    const pct = (Math.abs(mark - liq) / mark) * 100;
    min = min === null ? pct : Math.min(min, pct);
  }
  return min;
}

/** How often Home re-reads the signed-in account (the backend caches Hyperliquid reads for a few seconds). */
export const HOME_ACCOUNT_REFRESH_MS = 60_000;

/**
 * Read-only account snapshot for the Home wallet cards, refreshed while mounted. A failed refresh drops
 * the previous snapshot so old positions or liquidation estimates are never shown as current.
 */
export function useHomeAccount(address: string | null): AccountState | null {
  const [state, setState] = useState<AccountState | null>(null);
  useEffect(() => {
    if (!address) {
      setState(null);
      return;
    }
    let controller: AbortController | null = null;
    const qs = new URLSearchParams({ network: "mainnet", address });
    const load = () => {
      controller?.abort();
      const current = new AbortController();
      controller = current;
      fetch(`/api/v1/live/account?${qs.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
        signal: current.signal,
      })
        .then(async (res) => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const account = (await res.json()) as LiveAccountPayload;
          if (!account?.summary) throw new Error("empty account payload");
          if (!current.signal.aborted) setState({ status: "ok", account });
        })
        .catch(() => {
          if (!current.signal.aborted) setState({ status: "error" });
        });
    };
    setState({ status: "loading" });
    load();
    const timer = window.setInterval(load, HOME_ACCOUNT_REFRESH_MS);
    return () => {
      window.clearInterval(timer);
      controller?.abort();
    };
  }, [address]);
  return state;
}

export function HomeWalletCard({
  session,
  onNavigate,
}: {
  session: AuthSessionPayload | null;
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
}) {
  const { t, lang } = useLang();
  const address = session?.authenticated && session.address ? session.address : null;
  const accountState = useHomeAccount(address);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const account = accountState?.status === "ok" ? accountState.account : null;
  const pending = accountState?.status === "loading";
  const unavailable = t("No data yet", "Нет данных");
  const loadingLabel = t("Loading…", "Загрузка…");

  const positions = account ? num(account.summary.open_positions_count) ?? account.positions?.length ?? 0 : null;
  // The backend sends `open_orders_count: null` (and an empty list) when the orders request failed:
  // keep that as "unavailable" rather than reading the empty list as zero orders.
  const orders = account ? num(account.summary.open_orders_count) : null;
  const liqPct = account ? minLiqBufferPct(account) : null;

  const positionsValue =
    positions === null
      ? pending ? loadingLabel : unavailable
      : positions === 0
        ? t("No open positions", "Нет открытых позиций")
        : lang === "ru"
          ? `Активны (${positions} ${ruPlural(positions, "позиция", "позиции", "позиций")})`
          : `Active (${positions} ${positions === 1 ? "position" : "positions"})`;

  const ordersValue =
    !account
      ? pending ? loadingLabel : unavailable
      : orders === null
        ? t("Orders unavailable", "Ордера недоступны")
        : lang === "ru"
          ? `${orders} ${ruPlural(orders, "ордер", "ордера", "ордеров")}`
          : `${orders} ${orders === 1 ? "order" : "orders"}`;

  const liqTone = liqPct === null ? "" : liqPct >= 20 ? "pos" : liqPct >= 10 ? "warn" : "neg";
  const liqValue = !account
    ? pending ? loadingLabel : unavailable
    : liqPct === null
      ? t("No liquidation risk", "Нет риска ликвидации")
      : liqPct >= 20
        ? t("Safe", "Безопасно")
        : liqPct >= 10
          ? t("Watch", "Под наблюдением")
          : t("Close to liquidation", "Близко к ликвидации");

  const copy = () => {
    if (!address || !navigator.clipboard) return;
    navigator.clipboard.writeText(address).then(
      () => setCopied(true),
      () => undefined,
    );
  };

  return (
    <section className="card home-pillar-card" data-testid="home-wallet-card">
      <div className="home-pillar-head">
        <h2 className="home-pillar-title">{t("My Wallet — Hyperliquid", "Мой кошелёк — Hyperliquid")}</h2>
        <span className="home-pill">{t("Read-only · Zero gas", "Только чтение · 0 газа")}</span>
      </div>

      {address ? (
        <div className="home-wallet-body">
          <div className="kpi-label">{t("Connected SIWE Session", "Активная сессия SIWE")}</div>
          <div className="home-wallet-id">
            <span className="home-wallet-icon" aria-hidden="true">
              <WalletIcon size={20} />
            </span>
            <div className="home-wallet-id-main">
              <strong className="mono">{shortWallet(address)}</strong>
              <span className="pos home-wallet-online">
                <i aria-hidden="true" />
                {t("Connected", "Подключён")}
              </span>
              <span className="home-pill">Hyperliquid Mainnet / Testnet</span>
            </div>
            <button
              type="button"
              className="btn btn-sm home-icon-btn"
              onClick={copy}
              aria-label={t("Copy wallet address", "Скопировать адрес кошелька")}
              title={copied ? t("Copied", "Скопировано") : t("Copy address", "Скопировать адрес")}
            >
              {copied ? <CheckIcon size={15} /> : <CopyIcon size={15} />}
            </button>
          </div>

          <div className="home-wallet-tiles">
            <div className="home-wallet-tile">
              <span className="home-wallet-icon" aria-hidden="true"><ChartBarIcon size={18} /></span>
              <div>
                <span>{t("Personal positions · Mainnet", "Личные позиции · Mainnet")}</span>
                <b>{positionsValue}</b>
                {account && positions !== null && positions > 0 && (
                  <small className={signCls(account.summary.unrealized_pnl_usd)}>
                    uPnL {fmtSignedUsd(account.summary.unrealized_pnl_usd)}
                  </small>
                )}
              </div>
            </div>
            <div className="home-wallet-tile">
              <span className="home-wallet-icon" aria-hidden="true"><CreditCardIcon size={18} /></span>
              <div>
                <span>{t("Spot balances & orders", "Спот-балансы и ордера")}</span>
                <b>{ordersValue}</b>
                {account && num(account.summary.spot_total_usd) !== null && (
                  <small>{t("Spot", "Спот")} {fmtUsd(account.summary.spot_total_usd)}</small>
                )}
              </div>
            </div>
            <div className="home-wallet-tile is-wide">
              <span className="home-wallet-icon" aria-hidden="true"><ShieldCheckIcon size={18} /></span>
              <div>
                <span>{t("Liquidation buffer", "Запас до ликвидации")}</span>
                <b className={liqTone}>{liqValue}</b>
                {liqPct !== null && (
                  <small>
                    {t("Closest position", "Ближайшая позиция")} {fmtPct(liqPct, 1, false)} {t("from liquidation", "до ликвидации")}
                  </small>
                )}
              </div>
            </div>
          </div>

          <p className="section-sub home-wallet-note">
            {t(
              "Your personal Hyperliquid Mainnet / Testnet positions, open orders, spot balances, and liquidation buffers are ready in your private wallet view.",
              "Ваши личные позиции на Hyperliquid Mainnet / Testnet, открытые ордера, спот-балансы и запас до ликвидации доступны в разделе «Мой кошелёк».",
            )}
          </p>
        </div>
      ) : (
        <div className="home-wallet-body">
          <div style={{ fontSize: 16, fontWeight: 700, marginBottom: 6 }}>
            {t("Monitor your personal Hyperliquid account", "Отслеживайте свой личный счёт Hyperliquid")}
          </div>
          <p className="section-sub" style={{ margin: 0, lineHeight: 1.55 }}>
            {t(
              "Sign a free EIP-191 SIWE message with MetaMask to inspect your live positions, margin health, open orders, and vaults. Read-only: never requests private keys or trading signatures.",
              "Подпишите бесплатное сообщение SIWE в MetaMask, чтобы видеть свои живые позиции, запас маржи, ордера и волты. Только чтение: сайт никогда не просит приватный ключ и не может торговать.",
            )}
          </p>
          <div className="home-trust-pills">
            <span className="home-trust-pill">✓ EIP-191 SIWE</span>
            <span className="home-trust-pill">✓ {t("Zero Gas", "0 газа")}</span>
            <span className="home-trust-pill">✓ {t("No Order Signing", "Без торговых подписей")}</span>
          </div>
        </div>
      )}

      <div className="home-pillar-footer">
        <span className="section-sub">
          {t("Completely separate from the $250k demo fund", "Не смешивается с демо-фондом $250k")}
        </span>
        <button type="button" className="btn btn-sm home-cta" onClick={() => onNavigate("wallet")}>
          {address
            ? t("Open My Wallet →", "Открыть мой кошелёк →")
            : t("🦊 Connect MetaMask →", "🦊 Подключить кошелёк →")}
        </button>
      </div>
    </section>
  );
}
