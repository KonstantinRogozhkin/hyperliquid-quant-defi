/**
 * English plain-language tooltips for `GLOSSARY` keys. Keep explanations short and jargon-light: they are
 * read by people who are not quants. Loaded lazily via dynamic `import()` in `i18n.tsx` — never import
 * this module statically from first-screen code, or it is pulled back into the entry bundle.
 */
import type { GlossaryTips } from "./glossary";

export const GLOSSARY_TIPS_EN = {
  /* ───────────────────────────── Header pills ───────────────────────────── */
  pillAlerts:
    "Turns amber when an on-chain watcher fired (e.g. a big liquidation wall, HLP losses, a stablecoin depeg). Green means nothing unusual is happening.",
  pillSha:
    "Short git commit IDs of the frontend (FE) and backend (BE). If they differ the pill turns amber — one side was deployed without the other.",

  /* ───────────────────────────── Overview: KPI cards ───────────────────────────── */
  kpiMetaEquity:
    "Current value of the main strategy's virtual (paper) portfolio. No real money: trades are simulated on live prices. Below: return since start, open positions and number of ticks (recalculation cycles).",
  kpiTestnetEquity:
    "Balance of the account that places real orders on the Hyperliquid testnet (test money, no real risk). Maker = share of volume filled by our resting limit orders; ALO fill = how many of our post-only orders actually got filled.",
  kpiCrossDexEquity:
    "Paper portfolio that earns the funding-rate difference between Hyperliquid and other perp exchanges: long on one, short on the other, so price moves cancel out.",
  kpiHip3Leader:
    "The HIP-3 pair (same asset listed on two builder DEXes) with the best stable funding spread right now. Clean streak = how many scans in a row it passed all quality filters; Flips = how often the direction changed; Div = oracle price mismatch between the two legs.",
  kpiHlp:
    "HLP is Hyperliquid's community market-making vault. Its yearly yield (APR) is our benchmark: a strategy is only worth running if it beats HLP. TVL = total money deposited in the vault.",
  kpiLatency:
    "How fast our market-making engine (Avellaneda–Stoikov model) recalculates quotes. p50 = typical time, p99 = slowest 1% of cases, tps = ticks processed per second. Lower is better.",

  /* ───────────────────────────── Overview: sections ───────────────────────────── */
  secEquityCurve:
    "How the observation-only paper portfolio value changed over time (measured 5.0 bps HL execution cost). Combines multi-CEX funding carry (Bybit / Binance / OKX) with dollar-neutral Hyperliquid cross-sectional sleeves.",
  secSettlement:
    "Statistics on what prices do around the hourly funding payment (at :00). OOS = tested on data that was NOT used to tune the rules, so results are more trustworthy. Switch to IS to see the in-sample (tuning) data.",
  secMetaPositions:
    "Positions the metamodel currently holds in its paper portfolio. Usually a Hyperliquid position is hedged by the opposite position on a centralized exchange (CEX).",

  /* ───────────────────────────── HIP-3 / Boros / Yield ───────────────────────────── */
  secHip3Paper:
    "Paper trading of HIP-3 pairs: the same asset (e.g. AAPL) is listed on two different builder DEXes inside Hyperliquid. We short where funding is high and long where it is low, and keep separate margin on each DEX.",
  kpiHip3Equity:
    "Current value of the HIP-3 paper portfolio and its return since start.",
  kpiHip3Margin:
    "Collateral currently tied up as margin across all DEXes. util = share of capital in use; open pairs = number of active pair trades.",
  kpiHip3Pnl:
    "Where the profit comes from: Funding = payments collected for holding the positions; Basis = gain or loss from the two legs' prices drifting apart; Fees = trading costs paid.",
  kpiHip3Closed:
    "How many pair trades have been closed, and how many of them earned back their entry costs before closing.",
  secHip3Persist:
    "Tracks how stable each HIP-3 funding spread is over many scans. A spread that stays high and does not flip direction is safer to trade than a one-off spike.",
  secBoros:
    "Boros lets you swap a floating funding rate for a fixed one (like a fixed-rate loan). If the fixed rate is higher than the current floating one, it may be worth locking it in.",
  secYieldStack:
    "What the Yield Stack scanner sees now: Pendle PTs and yield-bearing stablecoins on Ethereum, Monad, Arbitrum and HyperEVM, plus hedged HYPE staking, and their net yield compared with simply depositing into HLP. The fund holds only some of these rows.",

  /* ───────────────────────────── 5-DEX & Paper ───────────────────────────── */
  kpiDualEquity:
    "Current value of the cross-exchange funding paper portfolio and the capital it started with.",
  kpiCumFunding:
    "Total funding payments collected so far. Basis MTM = paper gain or loss from the price gap between the two exchanges.",
  kpiExecCosts:
    "Fees and slippage paid to open and close positions. Closed = finished pairs; Payback = pairs whose income covered these costs.",
  secDualPositions:
    "Pairs currently held: one leg on Hyperliquid, the opposite leg on another DEX.",
  secDexOpps:
    "Live scan of funding-rate differences between Hyperliquid and four other perp DEXes. The bigger the spread and the shorter the breakeven, the more attractive the trade.",

  /* ───────────────────────────── On-Chain Alpha ───────────────────────────── */
  kpiHlpTvl:
    "Total money deposited in Hyperliquid's HLP vault. Large outflows can signal stress. Source = where the PnL figure was taken from.",
  kpiHlpDelta:
    "Change in HLP's profit, ignoring deposits and withdrawals. A drop means the vault is losing to traders — often a sign of a volatile, one-sided market. Regime = our classification of that state.",
  kpiEvmChain:
    "Latest block seen on HyperEVM (chain ID 999) — proves our node connection is alive. USDT0 peg disc = how far the USDT0 stablecoin trades below $1.",
  kpiWhales:
    "Number of large accounts we checked for open positions, and how many of them currently hold positions. Used to find where big liquidations could happen.",
  secLiqClusters:
    "Price levels where many large positions would be force-closed. If price reaches such a level, the forced selling or buying can push the price even further (a cascade).",
  secL1Read:
    "Compares the price that smart contracts on HyperEVM read from Hyperliquid (L1Read) with the price from the regular API. A large drift means contracts may act on a stale price.",
  secH4Disloc:
    "Live 15-minute scan of peg-adjusted Uniswap/PRJX V3 pool spreads on HyperEVM versus HyperCore reference prices after fees and $25k slippage.",
  secH5Skew:
    "Live 15-minute aggregate directional exposure held by HLP child strategies (Strategy A/B, Liquidator). Large net inventory reveals where the community market-maker absorbed heavy retail flow.",
  secH6Stress:
    "Separates acute order-book liquidity vacuums (CRASH_BOOK_STRESS) and true oracle decoupling (ORACLE_DECOUPLING) from structural crowded-short discounts (CROWDED_FUNDING_BASIS).",

  /* ───────────────────────────── Testnet & MM ───────────────────────────── */
  kpiTnDrawdown:
    "Live 15-minute drawdown from the account's high-water mark (HWM) versus the automated kill-switch limit.",
  kpiTnFreeMargin:
    "Available withdrawable / unencumbered margin from the 15-minute Testnet risk probe, plus gross leverage.",
  kpiTnOrphanRisk:
    "Dollar notional of positions lacking two-sided quotes or outside the active target book, tracked every 15 minutes.",
  kpiTnMarkOracle:
    "Largest percentage gap between mark price and oracle price across open Testnet positions.",
  kpiTnEquity:
    "Balance of the testnet trading account, number of open positions and total number of fills (executed trades).",
  kpiMakerAlo:
    "Maker share = how much volume was done with resting limit orders (cheaper fees). ALO fill = share of post-only orders that got filled. Fee = average fee paid in basis points (1 bp = 0.01%).",
  kpiNetAttr:
    "Profit or loss of the testnet account after fees. VW Markout = how the price moved right after our trades, weighted by size: positive means we usually traded at good prices.",
  kpiApiQuota:
    "API quota = whether we are within Hyperliquid's request limits. Min liq dist = how far (in %) the price would have to move to liquidate our riskiest position. Volume = total traded volume.",
  secPerCoin:
    "Breakdown of the testnet account by coin: position size, profit, trade quality and how close each position is to liquidation or auto-deleveraging.",
  secAudit:
    "Log of each automated rebalance on testnet: how many old orders were cancelled, how many new post-only orders were placed, and whether any risk rule was triggered.",
  secKappa:
    "Shows how quickly the chance of getting filled drops as we place quotes further from the mid price. Dots = real data, line = fitted model. R² close to 1 means the model fits well. This sets how wide our market-making spread should be.",

  /* ───────────────────────────── Scheduler & Ops ───────────────────────────── */
  kpiFeSha:
    "Git commit of the web UI currently served, and when it was built.",
  kpiBeSha:
    "Git commit of the API server currently running, and when it was built.",
  kpiHeartbeat:
    "Whether the background worker that runs scheduled jobs is alive. ONLINE = it reported within the last 5 minutes; STALE = the worker exists but its last heartbeat is older than 5 minutes (it may be stuck or stopped); EXTERNAL / CRON = no worker, jobs run from external cron.",
  kpiExecGate:
    "Safety switch: ENABLED means the system may place orders on testnet; READ-ONLY means it only observes. Telegram = whether alerts are sent to Telegram.",
  secJobs:
    "Every automated job the worker runs on a schedule, with its last result and next start time (all times in UTC).",
  secFreshness:
    "Data files the jobs write and the dashboard reads. If a file is old, the job that produces it probably stopped working.",

  /* ───────────────────────────── Analytics & Risk ───────────────────────────── */
  kpiAutopilot:
    "The master portfolio that spreads capital across several market-neutral strategies (sleeves). Gross = return before fees; Net HWM = after management and performance fees (performance fee is only charged above the previous peak).",
  kpiAutopilotLev:
    "Leverage = total position size divided by capital. CTA = share of the trend-following (directional) sleeve: the cap is 2% and the fund does not use it now. Drift = how far any sleeve has wandered from its target weight.",
  kpiSpotPerp:
    "Classic cash-and-carry: buy the coin on spot, short the same amount on perps, and collect funding. Free capital waits for deals in Tier-0 lending. Blended APR = expected yearly yield of the whole mix.",
  kpiSpotPerpLev:
    "Current leverage, its 30-day maximum, and Δ (delta) — how much the portfolio would gain or lose if the market moves. For a neutral strategy delta should stay near 0%.",
  kpiNavGuards:
    "How many times a safety check rejected an implausible jump in portfolio value (usually bad price data). Zero is ideal.",
  secLeaderboard:
    "All desk strategies side by side with simple benchmarks (just holding BTC, ETH, etc.). Shows returns over several periods plus risk measures, so you can see who earns more per unit of risk.",
  secCumPerf:
    "Growth of each strategy and benchmark over the selected period, all starting from 0% so they are easy to compare. Click the coloured pills below to hide or show lines.",
  secCorrelation:
    "How similarly strategies move day to day. +1 = always move together, 0 = unrelated, −1 = move opposite. Low correlation means combining them reduces overall risk. Red = high, green = negative.",
  secOls:
    "Checks whether a strategy secretly depends on the market. β ≈ 0 means it does not follow BTC/ETH/HYPE moves (truly neutral). Click a row to see its scatter plot.",
  secMonthly:
    "Return of the selected strategy for each calendar month. Green = profitable month, red = losing month.",
  secLiveRisk:
    "Leverage of each strategy now and over the last 30 days, plus where the money sits (which exchanges, which kinds of assets). Too much in one place is a concentration risk.",
  blkVenueConc:
    "How capital is split between exchanges. If one venue fails or freezes withdrawals, this is how much is at stake.",
  blkTierConc:
    "How capital is split between large, mid and small coins. Smaller coins are usually less liquid and riskier.",
  secSleeves:
    "The strategies (sleeves) inside the autopilot, their target and actual weights. When a sleeve drifts 5% from target, or the drifts add up to 10%, the fund considers a rebalance. The directional CTA sleeve is capped at 2%.",
  blkSpotPerpScanner:
    "Coins where buying spot and shorting the perp currently pays a good funding yield, after costs. ELIGIBLE = passes all filters and may be traded.",

  /* ═════════════════════════════ Table columns ═════════════════════════════ */
  colCoin:
    "Ticker of the asset.",
  colTicker:
    "Underlying asset of the HIP-3 pair (e.g. a stock like AAPL or a crypto coin).",
  colSettleStrategy:
    "Name of the trading rule being tested around the funding payment (e.g. enter 15 min before :00).",
  colSettleSplit:
    "OOS (holdout) = out-of-sample test period never used to select rules; IS (dev) = in-sample development period.",
  colBucket:
    "Group of events with similar conditions (e.g. by funding size), so results are compared like-for-like.",
  colEvents:
    "How many funding payments were in the sample. More events = more reliable statistics.",
  colGross:
    "Average profit per event before fees, in basis points (1 bp = 0.01%).",
  colTStat:
    "How confident we can be that the result is not luck. Roughly, above 2 (or below −2) is considered statistically significant.",
  colNetMaker:
    "Average profit per event after paying maker (limit order) fees. This is what you would actually keep.",
  colHlWeight:
    "Share of capital in the Hyperliquid leg. Positive = long (betting on growth), negative = short.",
  colCexVenue:
    "Centralized exchange holding the hedge leg. HL-only = no hedge, the position exists only on Hyperliquid.",
  colCexWeight:
    "Share of capital in the hedge leg on the centralized exchange (usually opposite to the HL weight).",
  colLastHlPx:
    "Latest price of the coin on Hyperliquid.",
  colL2Spread:
    "Gap between the best buy and best sell price in the order book. Smaller = cheaper to trade.",
  colCumPnl:
    "Total profit or loss of this position since it was opened.",
  colLegs:
    "The two markets of the pair: S = the one we short (sell), L = the one we long (buy).",
  colMode:
    "GM = both legs are in Growth Mode (reduced fees); Std = standard fees. Cross / Isolated = margin type: isolated markets get half the position size because they are riskier.",
  colLegNotional:
    "Size of each leg in US dollars.",
  colLiveApr:
    "Current funding spread converted to a yearly percentage — what the pair would earn per year if conditions stayed the same.",
  colOracleDiv:
    "Difference between the reference (oracle) prices of the two legs, in bps. Large divergence (above 15 bps) means the legs may stop tracking each other.",
  colHours:
    "How long the position has been held.",
  colFunding:
    "Funding payments collected (or paid) on this pair so far.",
  colBasisMtm:
    "Paper gain or loss from the price gap between the two legs changing since entry.",
  colNetPnl:
    "Final profit or loss after funding, basis changes and all fees.",
  colStatus:
    "Active = seen in the latest scan. Stale (−Nt) = not seen for N scans, so the data may be outdated.",
  colTicks:
    "How many scans this pair has appeared in.",
  colRawStreak:
    "Scans in a row where the yearly spread was at least 20%, without any other checks.",
  colCleanStreak:
    "Scans in a row that passed every filter: APR ≥ 20%, small oracle divergence, same legs, no gaps. 2 or more = candidate for trading.",
  colFlips:
    "How many times the direction changed (which leg is shorted). 0 = stable, which is what we want.",
  colLatestApr:
    "Yearly funding spread in the most recent scan.",
  colMedianApr:
    "Typical (median) yearly spread across all scans — less sensitive to one-off spikes than the latest value.",
  colMedianOracleDiv:
    "Typical (median) difference between the two legs' oracle prices, in bps. Above 15 bps is a warning.",
  colMarket:
    "Boros market symbol (which funding rate it tracks and when it expires).",
  colDtm:
    "Days to maturity — how many days until this fixed-rate contract expires.",
  colFixedBid:
    "Best fixed yearly rate someone is willing to pay you right now to take the floating rate.",
  colFloat:
    "Current floating (market) funding rate, annualized.",
  colAction:
    "What the model suggests: e.g. lock in the fixed rate or stay on floating.",
  colLockEdge:
    "Fixed bid APR minus current floating APR. Positive means locking the fixed rate pays more than floating right now.",
  colLockHurdle:
    "Dynamic minimum edge required by the model to lock a Boros fixed rate after accounting for maturity and liquidity.",
  colVolOi:
    "24-hour trading volume and open interest (notional OI) on this Boros market.",
  colNetSplitApr:
    "Estimated yearly APR on split-margin HIP-3 capital after accounting for margin efficiency across both builder DEXes.",
  colL2Slip5k:
    "Combined two-leg order-book slippage for a $5k HIP-3 clip, in bps.",
  colPayback5k:
    "Estimated hours of funding needed on a $5k clip to recover entry costs and L2 slippage.",
  colGmLockDays:
    "Minimum days remaining in Growth Mode fee lock across the two HIP-3 builder legs.",
  colMarkBasis:
    "Percentage/bps gap between perp mark price and spot price, in bps. Positive means perp trades above spot.",
  colLongShort05:
    "Breakdown of whale liquidation walls within 0–5% of mark price: Long liquidations / Short liquidations.",
  colYieldStrategy:
    "Name of the combined yield strategy.",
  colRateType:
    "Whether the yield is fixed (known in advance) or floating (changes with the market).",
  colNetApr:
    "Expected yearly yield on your deposit after all costs.",
  colVsHlp:
    "How much more (or less) per year than simply depositing into HLP.",
  colLiqBuf:
    "How much the price can move against the position before it gets liquidated. Bigger = safer.",
  colDirection:
    "Which venue we are long on and which we are short on.",
  colLegSize:
    "Size of each leg in US dollars.",
  colHoursHeld:
    "How long the pair has been open.",
  colEntryApr:
    "Yearly funding spread at the moment we opened the pair.",
  colLiveAprDual:
    "Yearly funding spread right now. Amber when it fell below 10% — the trade may no longer be worth holding.",
  colEntryBasis:
    "Price difference between the two venues at entry, in bps. Positive means we entered at a favourable gap.",
  colVenue:
    "The other DEX compared with Hyperliquid.",
  colHlApr:
    "Hyperliquid funding rate, annualized.",
  colOtherApr:
    "Funding rate on the other DEX, annualized.",
  colSpreadApr:
    "Difference between the two funding rates — the yearly yield of holding the pair.",
  colFavBasis:
    "Executable L2 VWAP price edge on a $10k clip (or mid/mark basis when L2 depth is unavailable), in bps. Positive helps the trade from entry.",
  colDexL2Slip10k:
    "Combined two-leg order-book slippage on a $10k clip, in bps. High values expose thin order books.",
  colBreakeven:
    "Depth-adjusted hours of funding needed on a $10k clip to earn back entry fees and L2 slippage. \"—\" when spread/depth cannot pay back costs.",
  colMark:
    "Current mark price used by the exchange for liquidations.",
  colTotal05:
    "Dollar value of whale positions that would liquidate within 5% of mark price.",
  colTotal010:
    "Dollar value of whale positions that would be liquidated if the price moved up to 10% in either direction.",
  colNearestWall:
    "Distance (in %) from mark price to the closest whale liquidation wall.",
  colNearestL:
    "How far the price must fall (in %) to hit the nearest cluster of long liquidations.",
  colNearestS:
    "How far the price must rise (in %) to hit the nearest cluster of short liquidations.",
  colBias:
    "Which side has more liquidations nearby: downside cascade = longs at risk (price may drop sharply), upside squeeze = shorts at risk (price may jump).",
  colL1ReadMark:
    "Price as read by smart contracts on HyperEVM.",
  colRestMark:
    "Price from Hyperliquid's regular API.",
  colDrift:
    "Difference between the two prices in bps. Above 15 bps is a warning.",
  colDex:
    "HyperEVM decentralized exchange hosting the V3 liquidity pool.",
  colPool:
    "Concentrated-liquidity V3 pool pair and fee tier.",
  colPegAdjSpread:
    "Price gap between HyperEVM V3 and HyperCore after adjusting for USDT0/USDC peg discount, in bps.",
  colNetArb:
    "Zero-clip spread after subtracting both HyperEVM pool and HyperCore trading fees, in bps.",
  colSlip25k:
    "Estimated V3 price impact for a $25,000 swap, in bps.",
  colV3Depth:
    "Active virtual liquidity inside the current V3 tick, in USD.",
  colAlert:
    "Whether this row breached the active 15-minute on-chain alert threshold.",
  colHlpSide:
    "Net direction held by HLP child strategies (HLP_LONG or HLP_SHORT).",
  colHlpNetUsd:
    "Signed net USD inventory held across HLP child vaults in this coin.",
  colHlpTvlShare:
    "Net coin inventory as a percentage of total HLP vault TVL.",
  colVaultsCount:
    "Number of HLP child vaults currently holding a position in this coin.",
  colMidMarkBps:
    "Order-book mid minus mark price in bps. Above ±50 bps signals acute book liquidity stress.",
  colMarkOracleBps:
    "Mark price minus oracle price in bps.",
  colFundingApr:
    "Annualized hourly funding rate on HyperCore.",
  colStressType:
    "Classified microstructure regime: CRASH_BOOK_STRESS, ORACLE_DECOUPLING, CROWDED_FUNDING_BASIS, or BOOK_STRESS.",
  colPositionUsd:
    "Position size in dollars. L = long, S = short, Flat = closed position with historical fills/funding.",
  colLeverage:
    "Margin type and leverage of the position (e.g. cross 3x).",
  colFills:
    "Number of executed trades in this coin.",
  colMakerPct:
    "Share of volume filled with resting limit orders (cheaper fees). \"—\" when the coin has zero fills.",
  colVwMarkout:
    "Where the price went right after our trades, weighted by size. Positive = we traded at good prices; negative = someone better informed traded against us.",
  colLiqDist:
    "How far (in %) the price must move against us to liquidate the position. Below 20% is highlighted.",
  colAdlRank:
    "Auto-deleveraging risk: in extreme moves the exchange may force-close profitable positions. Higher score = more likely to be hit first. 2.0+ is highlighted.",
  colTimeUtc:
    "When the rebalance cycle ran.",
  colAuditStatus:
    "ok = cycle finished normally; anything else (e.g. halted) means a safety rule stopped trading.",
  colCancelled:
    "Number of old orders cancelled in this cycle.",
  colPlacedAlo:
    "Number of new post-only (add-liquidity-only) orders placed. They never take liquidity, so they always pay the lower maker fee.",
  colNotional:
    "Total dollar size of the orders placed.",
  colHwm:
    "High-water mark — the highest account value so far. Drawdown limits are measured from this peak.",
  colViolations:
    "Risk rules triggered in this cycle, coins skipped for lack of quotes, and orphan positions (positions the strategy did not expect).",
  colJob:
    "Name and short description of the scheduled task.",
  colCron:
    "Schedule in cron format: minute, hour, day, month, weekday. E.g. \"50 * * * *\" = every hour at :50.",
  colState:
    "Current state of the job: ok, failed, running, idle (awaiting its first scheduled slot) or disabled.",
  colLastFinished:
    "When the job last finished.",
  colDuration:
    "How long the last run took.",
  colOkFail:
    "Number of successful and failed runs since the worker started.",
  colNextRun:
    "When the job will run next.",
  colArtifact:
    "Logical name of the data file.",
  colPath:
    "Location of the file inside the shared data volume.",
  colFileStatus:
    "present = file exists; pending = not created yet (its job has not run).",
  colUpdated:
    "When the file was last written.",
  colAgeMin:
    "Minutes since the last update. A large number may mean the job stopped.",

  /* Analytics columns */
  colStratBench:
    "Strategy name (or benchmark, e.g. just holding BTC) and its fee schedule.",
  colCategory:
    "Type of strategy (e.g. market-neutral, yield, benchmark).",
  col7d:
    "Return over the last 7 days. In APY mode, annualization requires ≥ 14 elapsed days (apy_min_days = 14) and a gain that can be told from luck, so 7D, losses and unproven strategies show \"—\".",
  col30d:
    "Return over the last 30 days (or annualized yield in APY mode).",
  colYtd:
    "Return since 1 January of this year.",
  colAllTime:
    "Return since the strategy started tracking.",
  colSharpe:
    "Return per unit of risk (volatility) over the last 90 days. Above 1 is good, above 2 is very good.",
  colSortino:
    "Like Sharpe, but only counts downside swings as risk — upward jumps are not penalized.",
  colMaxDd:
    "Maximum drawdown — the largest drop from a peak to a later low. Shows the worst loss you would have sat through.",
  colDdRecov:
    "Longest time (days) it took to climb back to a previous peak. \"Underwater\" = days spent below the peak right now.",
  colPosDays:
    "Share of days that ended in profit.",
  colWinLoss:
    "Longest streak of profitable days / longest streak of losing days.",
  colSharePx:
    "Value of one share of the strategy (started at $1). For benchmarks — the asset's spot price.",
  colReadiness:
    "6-axis Strategy Readiness Score (0-100): Sharpe (25%), Max DD (20%), BTC Neutrality (15%), Execution Hygiene (15%), Payback (15%), Track Record (10%). Sharpe counts at its 95% lower bound and the track record is full from 90 days. Until that bound is above zero the strategy is marked Not proven.",
  colCapacity:
    "Estimated maximum capital ($) the strategy can deploy on live order books within <=5-6 bps slippage, alongside current allocation utilization.",
  colCorrStrategy:
    "Row strategy. Each cell shows its correlation with the strategy in the column.",
  colOlsStrategy:
    "Strategy being tested for market dependence. Click a row to plot it.",
  colBeta:
    "Beta — how much the strategy moves when the market moves 1%. 0 = independent of the market, 1 = moves exactly like it.",
  colR2:
    "Share of the strategy's daily ups and downs explained by the market. Low = the market does not drive the results.",
  colAlpha:
    "Alpha — yearly return the strategy earns on its own, independent of market moves. Needs 30 full days; the partial first day is not counted.",
  colDays:
    "Number of days used in the calculation. More days = more reliable.",
  colYear:
    "Calendar year.",
  colYearYtd:
    "Total compounded return for that year.",
  colRiskStrategy:
    "Desk strategy whose risk is shown.",
  colLevCur:
    "Current leverage: total position size divided by capital.",
  colLev30Avg:
    "Average leverage over the last 30 days.",
  colLev30Max:
    "Highest leverage in the last 30 days.",
  colNetExp:
    "Net market exposure: longs minus shorts as % of capital. Near 0% = market-neutral.",
  colNavGuard:
    "How many times the safety check rejected an implausible value jump for this strategy.",
  colSleeve:
    "A sub-strategy inside the autopilot portfolio.",
  colSleeveCategory:
    "Type of sleeve (e.g. neutral carry, reserve, directional CTA).",
  colTarget:
    "Planned share of the portfolio for this sleeve.",
  colActual:
    "Current actual share of the portfolio.",
  colDriftPct:
    "Actual minus target. At ±5% or more the fund considers a rebalance (highlighted).",
  colAllocation:
    "Dollars currently allocated to this sleeve.",
  colPair:
    "Spot token that is bought → perp that is shorted, plus the spot market name.",
  colTier:
    "Asset size class (large / mid / small cap). Smaller tiers get smaller positions.",
  colPerpApr:
    "Funding rate earned by the short perp, annualized.",
  colNetDepApr:
    "Yearly yield on the whole deposit (spot + perp margin) after costs.",
  colExecBasis:
    "Difference between the executable spot and perp prices, in bps. Positive = entering is favourable.",
  colL2Slip:
    "Expected price slippage from eating into the order book for our trade size, in bps.",
  colScanStatus:
    "ELIGIBLE = passes all filters and may be traded; otherwise the reason it was rejected.",

  /* ───────────────────────────── Capital & Payback («Окупаемость и капитал») ───────────────────────────── */
  kpiPaybackGap:
    "How many dollars remain to return to starting capital (including estimated exit fees), or net profit already earned above starting capital.",
  kpiCarryVelocity:
    "Estimated funding and reserve income after projected costs. Price moves can materially change actual returns.",
  kpiBreakevenEta:
    "Transparent estimate: (Gap below start + Estimated exit cost) / Current net $/day velocity. Also shows recovery time under target working deployment.",
  kpiFeeRecovery:
    "Share (0% → 100%) of all paid entry/rebalance fees plus estimated exit costs already earned back by funding and HLP vault yield.",
  secPaybackFan:
    "Solid curve left of Today shows realized USD equity vs starting capital. Dashed rays right of Today project Current Pace, Target Working Mode, and Conservative (50% lower funding + turnover buffer).",
  secPaybackStrategies:
    "Capital, round-trip fee budget, earned funding + HLP yield, basis mark-to-market, fee recovery progress bar, live velocity and honest breakeven status for every portfolio.",
  secPaybackDeals:
    "Per-coin breakdown of entry + exit cost vs earned carry so you see which open leg is already net-positive and how many hours remain on newly opened pairs.",
  secChurnDetector:
    "Compares daily carry earned against daily rebalance fee burn, highlights single-coin thin-book outliers on Testnet (e.g. WLFI), and shows active thin-book entry/exit protections.",
  colPbCapital:
    "Starting capital vs current USD equity.",
  colPbFeeBudget:
    "Paid entry/rebalance fees plus estimated cost to close currently open positions.",
  colPbEarnedCarry:
    "Cumulative funding payments and HLP vault interest earned so far.",
  colPbProgress:
    "Progress bar (0% → 100%) of round-trip fees recovered by earned carry.",
  colPbVelocity:
    "Current net dollar pace per day and annualized net APR on starting capital.",
  colPbEtaStatus:
    "Estimated days to breakeven at current pace, or honest status when waiting in cash or throttled by fee churn.",

  /* ───────────────────────────── Portfolio: active market-neutral deals ───────────────────────────── */
  secActiveDeals:
    "Positions that earn money without betting on price direction: we hold the same asset long in one place and short in another, so price moves cancel out and we keep the funding difference or the spread convergence. In cross-sectional baskets each row is one coin: longs and shorts offset each other across the whole basket. Click a pair to open its chart.",
  colDealAsset:
    "The instrument the deal is built on. For reserves (HLP, lending) it is where idle cash is parked; the % in brackets is its share of the portfolio.",
  colDealStrategy:
    "Which money-making mechanism opened this position: funding carry between venues, pair statistical arbitrage, a yield reserve or a protective trend (CTA) hedge.",
  colDealStructure:
    "The two legs of the deal: what we bought (Long) and what we sold (Short) and on which venue. If the price of the asset rises, one leg earns and the other loses about the same amount — that is what makes the deal market-neutral.",
  colDealNotional:
    "Dollar size of the position (one leg). Bigger size means proportionally bigger daily income — and bigger entry/exit fees.",
  colDealCarryDay:
    "What the position earns per day at the current funding rates (what we receive minus what we pay). Rates change every hour, so this number moves; negative means we are currently paying.",
  colDealLiveApr:
    "Daily carry converted to a yearly % of the notional. It is a snapshot, not a promise: +700% usually means a short funding spike that will fade, −30% means a temporary unfavourable hour.",
  colDealNetPnl:
    "Total result since the deal was opened: collected funding + change of the spread between the legs − entry fees. Exit fees are not included: closing the deal now would leave you with less by their amount.",
  colDealPayback:
    "How much of the round-trip fees (entry + exit) the deal has already earned back. 100% means it stays profitable even after closing. Reserves have no trading fees, so they are 100% from day one; CTA hedges are protection and are not expected to pay back on their own.",

  /* ───────────────────────────── Deal modal (spread chart) ───────────────────────────── */
  dmLegLong:
    "The side we bought. It earns when the price goes up. On the chart it is the solid green line.",
  dmLegShort:
    "The side we sold. It earns when the price goes down. Together with the long leg it cancels the market move, so only the difference between the two venues matters. On the chart it is the dashed red line.",
  dmChartPrices:
    "Hourly price of each leg. The two lines should move together; the gap between them is the spread. The vertical marker shows when the deal was opened. Hover to see exact values.",
  dmChartPricesPair:
    "The two assets have different prices, so both legs are shown as % change from the entry point. If the long line goes above the short line, the pair is making money.",
  dmChartSpread:
    "Price gap between the short and the long leg in basis points (1 bp = 0.01%). We open when the gap is favourable and profit as it closes. Green area = the spread moved in our favour since entry, red = against us (a temporary paper loss that usually comes back). The thin line is raw hourly data (noisy, because the two venues close their candles at slightly different moments); the bold line is a 3-hour average.",
  dmChartSpreadPair:
    "Long-leg return minus short-leg return since entry, in basis points (100 bp = 1%). Above zero the pair is in profit on price, below zero it is waiting for the two assets to converge again.",
  dmSpreadNow:
    "Current gap between the two legs, from the latest engine marks.",
  dmSpreadEntry:
    "The gap we locked in when the deal was opened. It is the reference line on the spread chart.",
  dmSpreadMove:
    "How far the spread has moved since entry. Green means the move adds to the deal's profit (basis MTM), red means it currently subtracts. Multiply by notional / 10,000 to get dollars.",
  dmHeld:
    "How long the position has been open. Funding is paid every hour, so longer holds collect more carry.",
  dmEntryZ:
    "How unusual the price ratio of the two assets was when we entered, in standard deviations. ±2 means a rare stretch that historically tends to snap back.",
  dmSources:
    "Where the history comes from: public hourly candles of each venue, the engine's own hourly snapshots and its latest mark. If a venue has no public history, only the engine marks are shown.",
  dmSingleLeg:
    "A protective trend (CTA) leg has only one side, so there is no spread. The chart shows the asset price and the entry level: for a short, the price falling below the line is profit.",
  dmReserve:
    "Idle cash parked in the HLP vault or a stablecoin lending market. It has no legs and no spread: it simply earns interest, with no trading fees, while waiting for a better trade.",
  dmStackPt:
    "A bond in the issuer's stablecoin. Held to maturity, it pays par and earns the rate fixed at entry. Until then its price moves with the market rate and with the price of that stablecoin. The main risk is the stablecoin losing its peg.",
  dmStackFloating:
    "An issuer's dollar token with a floating rate and no maturity date. The main risks are the token losing its peg and a failure of the issuer.",
  dmStackHedged:
    "Staked HYPE with a HYPE short of about the same size, so the price of HYPE mostly cancels out. It earns the staking rate and the funding of the short. The main risks are negative funding, which turns the yield into a cost, and the staking token trading below HYPE.",

  /* ───────────────────────────── Market Radar: scanner-row modal & cell tips ───────────────────────────── */
  kpiBorosTop:
    "The best fixed yearly rate you can lock today on Pendle Boros until the market matures. Unlike funding, a fixed rate does not change after you lock it — below: days left until maturity.",
  smRealized24h:
    "What the pair actually collected in funding over the last 24 hours, as a yearly %. It is computed from real hourly payments, not from the scanner's snapshot — if it is far below the scanner APR, the spread is unstable.",
  smRealized7d:
    "Average actual funding the pair would have collected over the last 7 days, as a yearly %. The most honest estimate of what the trade earns over time.",
  smPositiveShare:
    "Share of hours in the last 7 days when the pair received more funding than it paid. Above ~70% means a steady edge; around 50% means a coin toss.",
  smBasisNow:
    "Price gap between the short and the long leg on the last hourly candle, in basis points (1 bp = 0.01%). Entering when the short leg is relatively expensive adds extra profit when the gap closes.",
  smBasisStd:
    "How much the price gap between the legs wobbles over 7 days (standard deviation, bps). High σ means bigger temporary paper losses while you hold the pair.",
  smChartPrices:
    "Hourly prices of both legs on their venues. They should move almost together; the lower panel shows the gap between them and its 7-day average (dashed line).",
  smChartFunding:
    "Each bar is one hour: funding the short leg received minus what the long leg paid, as a yearly %. Green = the pair earned that hour, red = it paid. The bold line is the 24-hour average; the amber line is the APR the scanner reported.",
  smReasons:
    "Every filter this market failed on the latest scan, in plain words. The trade opens only when all filters pass.",
  cellHip3Active:
    "The pair was seen with a positive spread in the latest scanner tick.",
  cellHip3Stale:
    "The pair has not appeared in the last few scanner ticks (the number shows how many): the spread disappeared or failed the filters.",
  cellCleanStreak:
    "How many scans in a row the pair passed every quality filter (spread, oracle mismatch, liquidity). 2+ is green: the opportunity is not a one-off blip.",
  cellFlips:
    "How many times the cheaper/more expensive side switched. 0 = the same leg is always the one to short; many flips mean the spread jumps around and fees eat the profit.",
  cellGrowthMode:
    "Both builders run Hyperliquid's growth mode with reduced trading fees, so the pair is cheaper to open and close.",
  cellStdMode:
    "At least one builder charges standard fees, so the spread has to be wider to pay off.",
  cellEligible:
    "The market passed every scanner filter; the paper engine can open it on the next tick.",
  cellSkip:
    "The market failed at least one filter. Hover the reason chips (or open the row) for plain-language explanations.",

  /* ───────────────────────────── Strategy detail modal ───────────────────────────── */
  sdEquity:
    "Current value of the strategy's paper account, including open positions marked at live prices.",
  sdReturn:
    "Total return since the strategy started tracking. Both figures are after trading fees and slippage; net is also after the model fund fees (1% a year for management and 20% of new profit, 10% for the fund).",
  sdApy:
    "The return converted to a yearly rate with compounding. Over a short track record it swings a lot — check the days tracked next to it.",
  sdSharpe:
    "Return per unit of daily volatility (annualised). Above 1 is good, above 2 is very good, below 0 means it loses money on average.",
  sdSortino:
    "Like Sharpe, but only counts downside volatility — swings up are not punished.",
  sdMaxDd:
    "The deepest fall from a previous peak of the share price. Shows the worst loss you would have sat through.",
  sdCurDd:
    "How far below its all-time high the strategy is right now. 0% means it is at a new high.",
  sdPosDays:
    "Share of tracked days that ended with a gain.",
  sdDays:
    "How long the strategy has a track record. Fewer than ~30 days means every ratio here is still noisy.",
  sdFeeMode:
    "Gross is the result after trading fees and slippage; net also subtracts the model fund fees: 1% a year for management and 20% of new profit (10% for the fund). What execution costs is on the PnL breakdown tab.",
  sdUnderwater:
    "How far below its previous peak the strategy was on each day. A flat line at 0% means it kept making new highs; deep or long dips show painful periods.",
  sdHorizons:
    "Return and annualised APY over the last 7 and 30 days, year-to-date and since start.",
  sdMonthly:
    "Each cell is one calendar month's return. A * marks a partial first month.",
  sdReadiness:
    "A 0–100 score of how ready the strategy is for real capital, built from six axes below. It is marked Not proven while the result cannot be told from luck, and Early data under 90 days of history. The weight cap in the Autopilot is computed separately and does not depend on this score.",
  sdAxSharpe:
    "Scores the lower bound of the Sharpe ratio: the return per unit of volatility the strategy has with 95% confidence. Full marks from 2, zero if the bound is not above zero.",
  sdAxDrawdown:
    "Scores how shallow and short its drawdowns are.",
  sdAxNeutrality:
    "Scores how well the legs cancel price moves (low net directional exposure, low beta to BTC).",
  sdAxExecution:
    "Scores fee and slippage drag relative to the gross edge.",
  sdAxPayback:
    "Scores how quickly positions earn back their entry and exit fees.",
  sdAxTrack:
    "Scores how long the history is. Full marks from 90 days.",
  sdNeutrality:
    "Checks that the strategy really is hedged: the largest net long/short exposure in the last 24h and the measured beta to BTC.",
  sdBeta:
    "How much the strategy moves when BTC moves 1%. Near 0 = market-neutral; 0.5 = half of BTC's moves leak through.",
  sdDirectional:
    "The largest unhedged long or short amount over the last 24 hours, in dollars and as % of capital.",
  sdCapacity:
    "How much capital the strategy can absorb before its own trades start moving prices, and how much of that is used now.",
  sdLiquidity:
    "How fast the capital can be withdrawn: instantly, within an hour, or locked for days (e.g. HLP's 4-day lock).",
  sdStreaks:
    "The longest run of consecutive winning and losing days.",
  sdRecovery:
    "Longest time it took to climb back to a previous peak, and how long the current dip has lasted.",
  sdPnlBridge:
    "Where the money came from and where it went: income from funding, price spread and idle reserves, minus fees and slippage, equals net profit.",
  sdCostRatio:
    "Share of the gross income eaten by execution costs. Below 30% is healthy; above 70% means the strategy mostly works for the exchange.",
  sdPositions:
    "What the strategy holds right now.",

  /* ───────────────────────────── Strategy Catalog Table ───────────────────────────── */
  colCatStrategy:
    "Engine name, category tag, and plain-language source of profit. Click any row to expand the full strategy dossier inline.",
  colCatAutopilot:
    "Actual weight (%) and dollar allocation inside the $250k Capital Autopilot fund. An arrow (→) shows target weight when rebalancing is in progress.",
  colCatCapital:
    "Standalone strategy equity (or Autopilot reserve allocation) and cumulative net return since inception after fees.",
  colCatApr:
    "Net annualized return since the start, next to the target working APR. A losing strategy shows its loss for the period, not annualized. The line below is the forecast at the current carry pace, or income per day.",
  colCatTrend:
    "Inline net share-price / equity sparkline over tracked observations. Green = net gain, red = net drawdown.",
  colCatRisk:
    "Worst historical net drawdown from peak and 0–100 institutional readiness score (Curated Core / Sandbox / Observation).",
  colCatActivity:
    "Active open positions count and % of entry + exit fee budget already recovered by earned carry (or gross leverage for non-carry sleeves).",
  colCatStatus:
    "Live operational status: In Profit, Recovering (with breakeven ETA), Waiting in Cash, Active, Testnet Live, or Fee Churn warning.",
  colCatSharpe:
    "Annualized 90D net Sharpe ratio (requires >=14 tracked days to avoid small-sample noise) and percentage of profitable days.",
  colCatLevExp:
    "Current gross leverage, net directional exposure (% of NAV — near 0% confirms delta neutrality), and capacity utilization.",
  colCatActions:
    "Open the plain-language explanation tab or full charts, positions, and PnL bridge modal.",
} satisfies GlossaryTips;
