import { describe, expect, it } from "vitest";
import {
  DEFAULT_CATALOG_GROUP,
  DEFAULT_LEVIR_SUBGROUP,
  isLevirGroup,
  resolveGroupForTopMode,
  resolvePredictionReveal,
  topModeForGroup,
} from "./studioState";

describe("studio state rules (reveal and catalog groups)", () => {
  it("opens a new prediction in centered swipe mode once and ignores repeats for the same result", () => {
    const first = resolvePredictionReveal("res_1", null);
    expect(first).toEqual({
      viewMode: "swipe",
      activeLayer: "prediction",
      shouldCenterDivider: true,
      centeredSplit: 0.5,
    });

    // Same result_id on opacity/theme/panel/view changes must NOT re-center or force swipe.
    expect(resolvePredictionReveal("res_1", "res_1")).toBeNull();
    expect(resolvePredictionReveal(null, "res_1")).toBeNull();

    // A brand-new prediction result centers once again.
    const second = resolvePredictionReveal("res_2", "res_1");
    expect(second?.viewMode).toBe("swipe");
    expect(second?.centeredSplit).toBe(0.5);
  });

  it("defaults to external_all, defaults LEVIR-CD to levir_val, and remembers last LEVIR split", () => {
    expect(DEFAULT_CATALOG_GROUP).toBe("external_all");
    expect(DEFAULT_LEVIR_SUBGROUP).toBe("levir_val");
    expect(topModeForGroup("external_all")).toBe("external");
    expect(topModeForGroup("levir_val")).toBe("levir");
    expect(isLevirGroup("levir_test")).toBe(true);
    expect(isLevirGroup("external_all")).toBe(false);

    // First LEVIR visit defaults to levir_val (never levir_test automatically).
    expect(resolveGroupForTopMode("levir", DEFAULT_LEVIR_SUBGROUP)).toBe("levir_val");
    // Session memory returns to last selected LEVIR split (e.g. levir_train or levir_test).
    expect(resolveGroupForTopMode("external", "levir_train")).toBe("external_all");
    expect(resolveGroupForTopMode("levir", "levir_train")).toBe("levir_train");
    expect(resolveGroupForTopMode("levir", "levir_test")).toBe("levir_test");
  });
});
