# Wave 255 and 256: paper forward evidence
These frozen baskets are listed separately on Strategy Pipeline. Do not insert them into the promoted-alpha registry: a Shadow label is not an execution or allocation boundary. They have no portfolio weight, orders, or automated graduation.

| Cohort | Entry UTC | Exit UTC | SHA-256 of the original frozen forward.json |
| --- | --- | --- | --- |
| 255 | 2026-12-22 04:00 | 2026-12-29 04:00 | b293349bfe8e1b197d648271574d942e7c64b8ef3d589bf3c8ff487a5bdd7c14 |
| 256 | 2026-12-22 04:00 | 2026-12-29 04:00 | be3c787122b59b7c631d1994d14fd42daa3a07162941c328c6acb81afa909961 |

1. Verify the original manifest and its file hashes; do not publish private weights, change the locked variant, or substitute a market after lock.
2. Wait until the window closes and input completeness is verified. Use public Hyperliquid data, exact UTC joins, the frozen lot sizes and 50 USD minimum, realized funding and modeled fees and price impact. If any expected candle or funding event is missing, leave the result pending. Mark-to-market prices used for the funding estimate are not exchange fills.
3. Report each candidate separately, including price and funding P&L and friction; overlapping strategies are not independent observations. Do not report a live return, or promote because a week was positive.
4. **Before any later paper advancement:** run the existing novelty, cost stress, independent OOS and risk checks on a reproducible implementation, in order. Frozen positions are not a rolling model. Any next paper stage needs a separately locked rolling implementation and an unchanged comparator on common timestamps. Allocation and real execution are outside this change.
