import { describe, expect, it } from "vitest";
import {
  DEFAULT_THEME,
  OFFICIAL_LEVIR_TEST_BENCHMARK,
  SEMANTIC_COLORS,
  shouldOpenInspectorByDefault,
} from "./designSystem";

describe("studio design system invariants", () => {
  it("locks default dark theme and responsive inspector breakpoint", () => {
    expect(DEFAULT_THEME).toBe("dark");
    expect(shouldOpenInspectorByDefault(1440)).toBe(true);
    expect(shouldOpenInspectorByDefault(1366)).toBe(false);
    expect(shouldOpenInspectorByDefault(1280)).toBe(false);
  });

  it("preserves semantic change colors and official LEVIR-CD test scores", () => {
    expect(SEMANTIC_COLORS).toEqual({
      prediction: "#38BDF8",
      tp: "#22C55E",
      fn: "#A855F7",
      fp: "#F97316",
    });
    expect(OFFICIAL_LEVIR_TEST_BENCHMARK.map((item) => item.f1Percent)).toEqual([
      10.22, 77.64, 90.42,
    ]);
  });
});
