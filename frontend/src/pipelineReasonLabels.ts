/** Translate raw backend quarantine trigger codes into concise EN/RU text. */
export function formatQuarantineReason(reason: string, lang: "en" | "ru"): string {
  const raw = reason.trim();
  if (!raw) return raw;
  const isRu = lang === "ru";

  if (raw === "insolvent") {
    return isRu ? "Бумажный капитал исчерпан" : "Paper equity depleted";
  }
  if (raw === "registry_quarantined") {
    return isRu ? "Переведена в карантин в реестре" : "Manually quarantined in registry";
  }

  const runtimeMatch = /^runtime_errors:(.+)$/.exec(raw);
  if (runtimeMatch) {
    const detail = runtimeMatch[1];
    return isRu ? `Повторные ошибки расчёта (${detail})` : `Consecutive evaluation errors (${detail})`;
  }

  const ddMatch = /^live_(?:max_)?dd_breach[:(]([^)]+)\)?$/.exec(raw);
  if (ddMatch) {
    const detail = ddMatch[1];
    return isRu ? `Превышен лимит просадки (${detail})` : `Live drawdown limit breached (${detail})`;
  }

  const sharpeMatch = /^live_sharpe_decay:(.+)$/.exec(raw);
  if (sharpeMatch) {
    const detail = sharpeMatch[1];
    return isRu ? `Скользящий Sharpe ниже порога (${detail})` : `Rolling Sharpe below limit (${detail})`;
  }

  const btcCorrMatch = /^live_btc_corr_drift:(.+)$/.exec(raw);
  if (btcCorrMatch) {
    const detail = btcCorrMatch[1];
    return isRu ? `Корреляция с BTC выше лимита (${detail})` : `BTC correlation above limit (${detail})`;
  }

  return raw;
}
