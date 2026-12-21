import { useLang } from "../i18n";

const cohorts = [
  { wave: "255", candidates: ["predict", "contrast", "surprise", "pair", "trio", "fixedFlow"] },
  { wave: "256", candidates: ["blend", "surprise", "equal", "hedge"] },
] as const;

export function PipelineForwardResearch() {
  const { t } = useLang();
  return (
    <section aria-labelledby="pipe-forward-research">
      <h2 id="pipe-forward-research">{t("Paper forward candidates", "Кандидаты бумажного форварда")}</h2>
      <p>{t(
        "Frozen window: Dec 22–29, 2026, 04:00 UTC to 04:00 UTC. Public Hyperliquid prices and funding, modeled execution only.",
        "Замороженное окно: 22–29 декабря 2026, с 04:00 до 04:00 UTC. Публичные цены и фандинг Hyperliquid, исполнение только в симуляции.",
      )}</p>
      <p>{t(
        "Awaiting verified settlement. These candidates do not enter the capital pool or advance stages automatically.",
        "Ожидается проверенный расчёт. Кандидаты не входят в пул капитала и не переходят между этапами автоматически.",
      )}</p>
      {cohorts.map(({ wave, candidates }) => (
        <div key={wave}>
          <h3>Wave {wave}</h3>
          <ul>{candidates.map((candidate) => <li key={candidate}>{candidate}</li>)}</ul>
        </div>
      ))}
    </section>
  );
}
