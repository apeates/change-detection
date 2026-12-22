import { describe, expect, it } from "vitest";
import {
  DEFAULT_THEME,
  GRAPHITE_PALETTE,
  INFERNO_GRADIENT_STOPS,
  PAPER_PALETTE,
  SEMANTIC_COLORS,
  THEME_STORAGE_KEY,
  readStoredTheme,
  shouldOpenInspectorByDefault,
  writeStoredTheme,
} from "./designSystem";

describe("studio design system invariants", () => {
  it("defaults to Graphite dark theme and persists user preference", () => {
    expect(DEFAULT_THEME).toBe("dark");
    const backing = new Map<string, string>();
    const storage = {
      getItem: (k: string) => backing.get(k) ?? null,
      setItem: (k: string, v: string) => {
        backing.set(k, v);
      },
    };
    expect(readStoredTheme(storage)).toBe("dark");
    writeStoredTheme("light", storage);
    expect(backing.get(THEME_STORAGE_KEY)).toBe("light");
    expect(readStoredTheme(storage)).toBe("light");
    backing.set(THEME_STORAGE_KEY, "invalid");
    expect(readStoredTheme(storage)).toBe("dark");
  });

  it("opens inspector by default on 1280px+ MacBook screens and collapses on narrow screens", () => {
    expect(shouldOpenInspectorByDefault(1440)).toBe(true);
    expect(shouldOpenInspectorByDefault(1280)).toBe(true);
    expect(shouldOpenInspectorByDefault(1024)).toBe(false);
  });

  it("locks Graphite/Paper palettes, scientific colors, and inferno gradient", () => {
    expect(GRAPHITE_PALETTE.canvas).toBe("#111113");
    expect(GRAPHITE_PALETTE.primaryButton).toBe("#EEEEEE");
    expect(PAPER_PALETTE.canvas).toBe("#E7E6E2");
    expect(PAPER_PALETTE.primaryButton).toBe("#242422");
    expect(SEMANTIC_COLORS).toEqual({
      prediction: "#38BDF8",
      tp: "#22C55E",
      fn: "#A855F7",
      fp: "#F97316",
      excluded: "#F59E0B",
      refLost: "#EF4444",
      refNew: "#06B6D4",
    });
    expect(INFERNO_GRADIENT_STOPS[0]).toBe("#000004");
    expect(INFERNO_GRADIENT_STOPS[INFERNO_GRADIENT_STOPS.length - 1]).toBe("#fcffa4");
  });
});
