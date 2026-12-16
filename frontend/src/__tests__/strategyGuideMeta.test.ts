import { describe, expect, it } from "vitest";
import { getStrategyGuideMeta, STRATEGY_GUIDE_META } from "../strategyGuideMeta";
import { getStrategyGuide, STRATEGY_GUIDES } from "../strategyGuides";

describe("strategyGuideMeta", () => {
  it("is the single source of guide ids, order, aliases, titles and detail flags", () => {
    expect(STRATEGY_GUIDES.map((g) => g.id)).toEqual(STRATEGY_GUIDE_META.map((m) => m.id));
    STRATEGY_GUIDE_META.forEach((meta, i) => {
      const guide = STRATEGY_GUIDES[i];
      expect(guide.title).toEqual(meta.title);
      expect(guide.hasDetailModal).toBe(meta.hasDetailModal);
      expect(guide.aliases).toEqual("aliases" in meta ? meta.aliases : undefined);
      expect(guide.tagline.en.length).toBeGreaterThan(0);
    });
  });

  it("resolves canonical ids and aliases the same way as the full guides", () => {
    for (const id of ["autopilot", "spot_perp_paper", "mm_as_sleeve", "metamodel_paper", "promoted_alpha_pool"]) {
      const meta = getStrategyGuideMeta(id);
      expect(meta?.id).toBe(getStrategyGuide(id)?.id);
      expect(meta?.title).toEqual(getStrategyGuide(id)?.title);
    }
    expect(getStrategyGuideMeta("unknown_engine")).toBeUndefined();
    expect(getStrategyGuideMeta(null)).toBeUndefined();
  });
});
