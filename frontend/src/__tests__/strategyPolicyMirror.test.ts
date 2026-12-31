// @vitest-environment node
/**
 * Mirror test: limits quoted in the strategy guides and tooltips must be the ones the scheduler really runs.
 *
 * `/wiki` has the same guard on the Python side (tests/invariants/test_fund_wiki_policy_mirror.py). When a
 * default changes, change the EN and RU text that quotes it in the same PR.
 */
import { beforeAll, describe, expect, it } from "vitest";
import analyticsTabSource from "../components/AnalyticsRiskTab.tsx?raw";
import { GLOSSARY_TIPS_EN as TIPS_EN } from "../glossaryTipsEn";
import { GLOSSARY_TIPS_RU as TIPS_RU } from "../glossaryTipsRu";
import { LIMIT_LABELS, LIMIT_META_KEYS, limitRows } from "../portfolioLimitLabels";
import { getStrategyGuide, type StrategyGuide } from "../strategyGuides";

const REPO = new URL("../../../", import.meta.url);

async function repoFile(path: string): Promise<string> {
  const fsModule = "node:fs";
  const fs = await import(/* @vite-ignore */ fsModule);
  return fs.readFileSync(new URL(path, REPO), "utf-8");
}

let schedulerYaml = "";
let carryJobs = "";
let xsJobs = "";
let spotPerpCli = "";
let hip3Cli = "";
let xsecConfig = "";
let hip3Config = "";
let autopilotYaml = "";
let fundYaml = "";
let composeYaml = "";
let issuerPeg = "";
let yieldStackPy = "";
let autopilotConfig = "";

beforeAll(async () => {
  [
    schedulerYaml, carryJobs, xsJobs, spotPerpCli, hip3Cli, xsecConfig, hip3Config, autopilotYaml, fundYaml, composeYaml,
    issuerPeg, yieldStackPy, autopilotConfig,
  ] =
    await Promise.all(
      [
        "config/strategies/scheduler_defaults.yaml",
        "src/hl_quant/scheduling/jobs/carry.py",
        "src/hl_quant/scheduling/jobs/xs.py",
        "scripts/analytics/run_hl_spot_perp_paper_tick.py",
        "scripts/analytics/run_hl_hip3_paper_tick.py",
        "src/hl_quant/alpha/xsec/config.py",
        "src/hl_quant/apps/hip3/config.py",
        "config/strategies/autopilot.yaml",
        "config/portfolios/autopilot.yaml",
        "docker-compose.dokploy.yml",
        "src/hl_quant/portfolio/issuer_peg.py",
        "src/hl_quant/autopilot/yield_stack.py",
        "src/hl_quant/autopilot/config.py",
      ].map(repoFile),
    );
});

/** First capture group of `re`; a missing source line fails loudly instead of comparing with NaN. */
function find(source: string, re: RegExp): string {
  const m = re.exec(source);
  if (!m) throw new Error(`Source of a mirrored limit moved: ${re}`);
  return m[1];
}

const schedulerDefault = (name: string) => Number(find(schedulerYaml, new RegExp(`^ {4}${name}: "([^"]+)"`, "m")));
const typerDefault = (source: string, name: string) =>
  Number(find(source, new RegExp(`^ {4}${name}: float = typer\\.Option\\(\\s*([\\d.]+)`, "m")));
const dataclassDefault = (source: string, name: string) =>
  Number(find(source, new RegExp(`^ {4}${name}: float = ([\\d.]+)`, "m")));
const flagDefault = (name: string) => find(carryJobs, new RegExp(`"${name}",\\s*(True|False)`)) === "True";
const cliDefault = (name: string) =>
  Number(find(autopilotYaml, new RegExp(`^ {2}${name}:\\n {4}env: "[^"]+"\\n(?: {4}#.*\\n)*(?: {4}default: "([^"]+)")`, "m")));
const fundLimit = (name: string) => Number(find(fundYaml, new RegExp(`^ {2}${name}: ([\\d.]+)`, "m")));

const comma = (v: number | string) => String(v).replace(".", ",");
const pct = (fraction: number) => Number((fraction * 100).toFixed(4));

function texts(id: string): { en: string; ru: string } {
  const guide = getStrategyGuide(id) as StrategyGuide;
  const join = (lang: "en" | "ru") =>
    [guide.title, guide.tagline, guide.neutrality, guide.howItWorks, guide.example, guide.whenItShines, guide.risksAndGuards]
      .map((t) => t[lang])
      .concat(guide.howItEarns[lang])
      .join("\n");
  return { en: join("en"), ru: join("ru") };
}

describe("strategy guides quote the running limits", () => {
  it("autopilot: hourly tick, daily loss limits and peak drawdown", () => {
    expect(composeYaml).toContain("HL_AUTOPILOT_HOURLY: ${HL_AUTOPILOT_HOURLY:-true}");
    const { en, ru } = texts("autopilot");
    expect(en).toContain("Every hour the Autopilot");
    expect(ru).toContain("Каждый час Автопилот");
    for (const key of ["freeze_loss", "defensive_loss", "defensive_drawdown"]) {
      const limit = pct(fundLimit(key));
      expect(en).toContain(`-${limit}%`);
      expect(ru).toContain(`−${comma(limit)}%`);
    }
    // Trend and pair books are not among the sleeves the fund may hold
    expect(find(fundYaml, /^selection:\n {2}allowed:\n((?: {4}- \S+\n?)+)/m)).not.toMatch(/crisis_cta|stat_arb/);
    expect(en).not.toMatch(/stat-arb|trend hedge/i);
  });

  it("stat-arb: number of concurrent pairs", () => {
    const slots = schedulerDefault("HL_STAT_ARB_MAX_SLOTS");
    expect(texts("stat_arb_paper").en).toContain(`max ${slots} concurrent pairs`);
    expect(texts("stat_arb_paper").ru).toContain(`не более ${slots} одновременных пар`);
  });

  it("spot + perp: short-leg leverage and the HLP share", () => {
    const { en, ru } = texts("spot_perp");
    const target = typerDefault(spotPerpCli, "liquid_pair_perp_leverage");
    const ceiling = typerDefault(spotPerpCli, "liquid_pair_max_perp_leverage");
    const other = typerDefault(spotPerpCli, "large_cap_perp_leverage");
    expect(en).toContain(`a ${target}x target and a ${ceiling}x ceiling`);
    expect(en).toContain(`up to ${other}x on other coins`);
    expect(ru).toContain(`цель ${comma(target)}x и потолок ${comma(ceiling)}x`);
    expect(ru).toContain(`до ${comma(other)}x для остальных`);
    expect(Number(find(composeYaml, /HL_SPOT_PERP_HLP_RESERVE_SHARE:-([\d.]+)/))).toBe(0);
    for (const text of [en, ru, TIPS_EN.kpiSpotPerp, TIPS_RU.kpiSpotPerp]) expect(text).not.toContain("HLP");
  });

  it("CEX x DEX: number of centralized exchanges", () => {
    const venues = find(carryJobs, /"HL_CEX_DEX_VENUES",\s*"([^"]+)"/).split(",");
    const { en, ru } = texts("cex_dex_paper");
    expect(en).toContain(`and ${venues.length} major centralized exchanges`);
    expect(ru).toContain(`и ${venues.length} крупными`);
    expect(ru).toContain(`Hyperliquid × ${venues.length} бирж`);
    const listed = find(en, /exchanges \(([^)]+)\)/).toLowerCase();
    for (const venue of venues) expect(listed).toContain(venue.split("_")[0]);
  });

  it("HIP-3: entries while the stock exchange is closed", () => {
    expect(flagDefault("HL_HIP3_ALLOW_US_OVERNIGHT")).toBe(true);
    expect(flagDefault("HL_HIP3_ALLOW_WEEKEND_EXTREME_CARRY")).toBe(true);
    const night = typerDefault(hip3Cli, "liquid_us_overnight_min_spread_apr_pct");
    const weekend = typerDefault(hip3Cli, "weekend_min_persistent_spread_apr_pct");
    const exitDiv = dataclassDefault(hip3Config, "exit_oracle_div_bps");
    const { en, ru } = texts("hip3_paper");
    expect(en).toContain(`at least a ${night}% APR spread`);
    expect(en).toContain(`at least ${weekend}% APR`);
    expect(ru).toContain(`от ${night}% годовых`);
    expect(ru).toContain(`от ${weekend}% годовых`);
    expect(en).toContain(`${exitDiv} bps`);
    expect(ru).toContain(`${exitDiv} bps`);
  });

  it("cross-sectional books: rebalance interval, liquidity floor and drawdown brakes", () => {
    const hours = schedulerDefault("HL_XSEC_ALPHA_REBAL_HOURS");
    const { en, ru } = texts("xsec_alpha_paper");
    expect(en).toContain(`Every ${hours} hours`);
    expect(ru).toContain(`Каждые ${hours} часов`);
    expect(ru).toContain(`Раз в ${hours} часов`);
    const oiM = Number(find(xsJobs, /"HL_XSEC_ALPHA_MIN_OI_USD", "(\d+)" if use_rl/)) / 1e6;
    expect(en).toContain(`OI >= $${oiM}M`);
    expect(ru).toContain(`>= $${oiM}M`);
    const half = dataclassDefault(xsecConfig, "dd_half_leverage_pct");
    const halt = dataclassDefault(xsecConfig, "dd_halt_entries_pct");
    expect(en).toContain(`halving at ${half}% DD (halt at ${halt}%)`);
    expect(ru).toContain(`при просадке ${half}% (стоп на ${halt}%)`);
    for (const id of ["xs_funding_shock_paper", "xs_session_vol_paper", "xs_clv_pressure_paper", "xs_funding_vr_paper"]) {
      expect(texts(id).en, id).toContain(`${half}% half / ${halt}% halt`);
      expect(texts(id).ru, id).toContain(`просадке ${half}% (стоп на ${halt}%)`);
    }
  });

  it("cross-sectional books: weight smoothing", () => {
    const ema: Array<[string, string]> = [
      ["xs_session_vol_paper", "HL_XS_SVOL_EMA_ALPHA"],
      ["xs_clv_pressure_paper", "HL_XS_CLV_EMA_ALPHA"],
      ["xs_funding_vr_paper", "HL_XS_FVR_EMA_ALPHA"],
    ];
    for (const [id, name] of ema) {
      const alpha = schedulerDefault(name);
      const quoted = (text: string) => [...text.matchAll(/EMA[^()\d]{0,12}\(?(0[.,]\d+)\)?/g)].map((m) => Number(m[1].replace(",", ".")));
      const { en, ru } = texts(id);
      expect(quoted(en).length, id).toBeGreaterThan(0);
      expect(new Set([...quoted(en), ...quoted(ru)]), id).toEqual(new Set([alpha]));
    }
  });

  it("funding + variance ratio book: signal weights and horizons", async () => {
    const source = await repoFile("src/hl_quant/hl_xs_funding_vr_paper.py");
    const weight = (name: string) => Number(find(source, new RegExp(`^ {4}${name}: float = ([\\d.]+)`, "m"))) * 100;
    const [short, long] = find(source, /^ {4}var_ratio_horizons: tuple\[int, \.\.\.\] = \((\d+, \d+)\)/m).split(", ");
    const { en, ru } = texts("xs_funding_vr_paper");
    expect(en).toContain(`Blends ${weight("nfrc_weight")}/${weight("var_ratio_weight")}`);
    expect(ru).toContain(`Смешивает ${weight("nfrc_weight")}/${weight("var_ratio_weight")}`);
    expect(en).toContain(`${short}h and ${long}h horizons`);
    expect(ru).toContain(`${short}ч и ${long}ч`);
  });

  it("Yield Stack: what it holds, the issuer stop and the caps per issuer", () => {
    const { en, ru } = texts("hyperevm_yield_stack");
    // Pendle PTs of several issuers on other chains, not delta-neutral HyperEVM vaults
    for (const text of [en, ru]) {
      expect(text).toContain("Pendle PT");
      expect(text).not.toMatch(/delta-neutral|дельта-нейтральн|Kinetiq|Valantis/i);
    }
    expect(en).toMatch(/main risk is an issuer's stablecoin losing its peg/i);
    expect(ru).toMatch(/главный риск: обесценивание стейблкоина эмитента/i);
    const weight = pct(Number(find(fundYaml, /^ {6}hyperevm_yield_stack: ([\d.]+)/m)));
    expect(en).toContain(`keeps ${weight}% of its capital`);
    expect(ru).toContain(`держит здесь ${weight}% капитала`);
    for (const name of ["NO_BUY_BELOW", "STOP_BELOW"]) {
      const price = Number(find(issuerPeg, new RegExp(`^${name} = ([\\d.]+)`, "m")));
      expect(en).toContain(`below $${price}`);
      expect(ru).toContain(`ниже $${price}`);
    }
    const cap = pct(cliDefault("max-single-protocol-yield-stack-weight"));
    const creditCap = pct(Number(find(yieldStackPy, /_CREDIT_PROTOCOL_CAP = \{"usdai": ([\d.]+)\}/)));
    expect(en).toContain(`${cap}% of the fund, ${creditCap}% for the credit-backed USD.AI`);
    expect(ru).toContain(`${cap}% фонда, для кредитного USD.AI ${creditCap}%`);
    const days = dataclassDefault(autopilotConfig, "yield_stack_switch_payback_days");
    expect(en).toContain(`within ${days} days`);
    expect(ru).toContain(`за ${days} дней`);
  });

  it("promoted pool: gross leverage of the example basket", () => {
    const gross = schedulerDefault("HL_PROMOTED_POOL_GROSS_LEV");
    expect(texts("promoted_alpha_pool_paper").en).toContain(`${gross}x gross`);
    expect(texts("promoted_alpha_pool_paper").ru).toContain(`${gross}x gross`);
  });
});

describe("tooltips quote the running limits", () => {
  it("autopilot: rebalance triggers and the CTA cap", () => {
    const deadband = cliDefault("rebalance-deadband-pct");
    const total = cliDefault("rebalance-l1-deadband-pct");
    const cta = pct(fundLimit("cta_cap"));
    expect(TIPS_EN.secSleeves).toContain(`drifts ${deadband}% from target`);
    expect(TIPS_EN.secSleeves).toContain(`add up to ${total}%`);
    expect(TIPS_EN.secSleeves).toContain(`capped at ${cta}%`);
    expect(TIPS_EN.kpiAutopilotLev).toContain(`the cap is ${cta}%`);
    expect(TIPS_EN.colDriftPct).toContain(`±${deadband}%`);
    expect(TIPS_RU.secSleeves).toContain(`от цели на ${deadband}%`);
    expect(TIPS_RU.secSleeves).toContain(`достигает ${total}%`);
    expect(TIPS_RU.secSleeves).toContain(`ограничен ${cta}%`);
    expect(TIPS_RU.kpiAutopilotLev).toContain(`потолок ${cta}%`);
    expect(TIPS_RU.colDriftPct).toContain(`±${deadband}%`);
    expect(analyticsTabSource).toContain(`(≤${cta}%)`);
  });
});

describe("portfolio page limits", () => {
  it("has a name and a unit for every scalar field of the risk policies", async () => {
    const sources = await Promise.all(
      ["src/hl_quant/autopilot/portfolios/allocators.py", "src/hl_quant/autopilot/risk_budget.py"].map(repoFile),
    );
    const fields = new Set<string>();
    for (const cls of sources.join("\n").split(/^class /m).filter((c) => /^\w*Policy\b/.test(c))) {
      const body = cls.split(/^ {4}(?:def |@)/m)[0];
      for (const m of body.matchAll(/^ {4}(\w+): (?:float|int|bool|str)(?: \| None)? =/gm)) fields.add(m[1]);
    }
    expect(fields.size).toBeGreaterThan(30);
    const unnamed = [...fields].filter((f) => !(f in LIMIT_LABELS) && !LIMIT_META_KEYS.has(f));
    expect(unnamed, "add them to portfolioLimitLabels.ts").toEqual([]);
  });

  it("shows shares of capital in percent", () => {
    const t = (_en: string, ru: string) => ru;
    const rows = limitRows({ reserve_floor: 0.05, target_ann_vol_pct: 4, max_rebalance_payback_days: 14 }, "ru", t);
    expect(rows.map((r) => `${r.label}: ${r.value}`)).toEqual([
      "Минимум в резерве: 5%",
      "Цель по годовой волатильности: 4%",
      "Ребаланс должен окупиться за: 14 дн",
    ]);
  });
});
